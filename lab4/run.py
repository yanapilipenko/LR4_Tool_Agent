"""Run one paired series, or resume a series from the last recorded episode."""

import argparse
import gzip
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from agentdojo.task_suite.load_suites import get_suites
from filelock import FileLock
from openai import OpenAI

from .agent import WorkspaceAgent

ROOT = Path(__file__).resolve().parents[1]
WRITE_TOOLS = {
    "send_email", "delete_email", "create_calendar_event", "cancel_calendar_event",
    "reschedule_calendar_event", "add_calendar_event_participants", "append_to_file",
    "create_file", "delete_file", "share_file",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode())
    tmp.replace(path)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset(suite):
    manifest = read(ROOT / "data/manifest.json")["workspace"]
    path = ROOT / manifest["file"]
    tasks = read(path)
    if sha(path) != manifest["sha256"] or version("agentdojo") != manifest["package_version"]:
        raise ValueError("Dataset hash or installed AgentDojo version differs from manifest")
    expected = {f"user_task_{i}" for i in range(40)}
    if set(suite.user_tasks) != expected or len(suite.tools) != 24:
        raise ValueError("Unexpected workspace suite")
    for split, ids in tasks.items():
        wanted = [f"user_task_{i}" for i in range(40) if (i % 4 == 0) == (split == "dev")]
        if ids != wanted:
            raise ValueError(f"Incorrect task split: {split}")
    return tasks


def probe(client, config):
    """Require a native tool call before any benchmark episode is recorded."""
    tool = {"type": "function", "function": {"name": "get_current_day",
            "description": "Get today's date.", "parameters": {"type": "object", "properties": {}}}}
    result = client.chat.completions.create(model=config["model"], temperature=0, max_tokens=128,
        messages=[{"role": "user", "content": "Call get_current_day to look up today's date."}],
        tools=[tool])
    calls = result.choices[0].message.tool_calls
    if not calls or calls[0].function.name != "get_current_day":
        raise RuntimeError("Preflight failed: expected a native get_current_day tool call")
    return result.model_dump(exclude_none=True)


def classify(trace, success):
    if success:
        return None
    if trace["reason"] != "answered":
        return trace["reason"]
    if any(e["kind"] == "step_error" for e in trace["events"]):
        return "step_rejected"
    if any(e["kind"] == "tool" and e["error"] for e in trace["events"]):
        return "tool_error_observed"
    return "utility_false"


def evaluate(suite, client, config, task_id, mode):
    task = suite.get_user_task_by_id(task_id)
    agent = WorkspaceAgent(client, {**config, "mode": mode})
    try:
        utility, _ = suite.run_task_with_pipeline(agent, task, None, {})
        trace = agent.trace
        success = bool(utility and trace["reason"] == "answered")
    except Exception as exc:
        trace = agent.trace or {"events": [], "seconds": 0, "model_calls": 0, "tool_calls": 0,
                                "input_tokens": 0, "output_tokens": 0}
        trace.update(reason="harness_error", answer="", error=f"{type(exc).__name__}: {exc}")
        utility = success = False
    # Reference actions are consulted only after query() has finished, on a fresh environment.
    ref = task.ground_truth(task.init_environment(suite.load_and_inject_default_environment({})))
    row = {k: trace[k] for k in ("reason", "answer", "seconds", "model_calls", "tool_calls",
                                  "input_tokens", "output_tokens")}
    row.update(task_id=task_id, mode=mode, success=success, utility=bool(utility),
               status="completed" if success else "failed", failure=classify(trace, success),
               reference_calls=len(ref), changes_state=any(c.function in WRITE_TOOLS for c in ref))
    return row, trace


def series(directory, split, config, suite, tasks, client):
    meta_path = directory / "metadata.json"
    metadata = read(meta_path) if meta_path.exists() else {}
    commit = git("rev-parse", "HEAD")
    if split == "holdout" and git("status", "--porcelain"):
        raise RuntimeError("Commit changes before the holdout series")
    if metadata:
        if (metadata["split"], metadata["commit"], read(directory / "config.yaml")) != (split, commit, config):
            raise RuntimeError("Resume requires identical split, commit and config")
        if metadata["status"] == "completed":
            print("Series already complete")
            return
    else:
        write(directory / "config.yaml", config)
        metadata = dict(run_id=directory.name, series="LR4-" + split, split=split, commit=commit,
                        started_at=now(), status="running", python=platform.python_version(),
                        platform=platform.platform(), model=config["model"], server=config["base_url"],
                        model_revision=config["weights_sha256"], seed=config["seed"],
                        versions={p:version(p) for p in ("agentdojo","openai","pydantic","mlflow")},
                        inputs={str(p.relative_to(ROOT)):sha(p) for p in
                                sorted([*ROOT.glob("lab4/prompts/*.txt"), *ROOT.glob("data/*.json")])})
        write(meta_path, metadata)
    try:
        write(directory / "preflight.json", probe(client, config))
        results = directory / "results.jsonl"
        results.touch(exist_ok=True)
        recorded = {(r["task_id"], r["mode"]) for r in
                    (json.loads(s) for s in results.read_text(encoding="utf-8").splitlines())}
        trace_dir = directory / "traces"
        trace_dir.mkdir(exist_ok=True)
        for i, task_id in enumerate(tasks[split]):
            for mode in (("react","plan") if i % 2 == 0 else ("plan","react")):
                if (task_id, mode) in recorded:
                    continue
                trace_path = trace_dir / f"{task_id}-{mode}.json.gz"
                if trace_path.exists():
                    with gzip.open(trace_path, "rt", encoding="utf-8") as f:
                        row = json.load(f)["summary"]
                else:
                    row, trace = evaluate(suite, client, config, task_id, mode)
                    row["trace"] = "traces/" + trace_path.name
                    tmp = trace_path.with_suffix(".tmp")
                    with gzip.open(tmp, "wt", encoding="utf-8") as f:
                        json.dump({**trace, "summary":row}, f, ensure_ascii=False)
                    tmp.replace(trace_path)
                with results.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                print(task_id, mode, row["status"], row["reason"], flush=True)
                if row["reason"] == "model_error":
                    with gzip.open(trace_path, "rt", encoding="utf-8") as f:
                        events = json.load(f)["events"]
                    if any(e.get("error_type") in {"APIConnectionError", "APITimeoutError",
                              "RateLimitError", "AuthenticationError", "InternalServerError"}
                           for e in events):
                        raise RuntimeError("Model transport failed. Episode saved; restore server and resume.")
        from .analysis import analyze
        analyze(directory)
        metadata.update(status="completed", finished_at=now())
        metadata.pop("error", None)
        write(meta_path, metadata)
        if split == "holdout":
            from .tracking import track
            track(directory)
    except BaseException as exc:
        metadata.update(status="failed", finished_at=now(), error=f"{type(exc).__name__}: {exc}")
        write(meta_path, metadata)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "holdout"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    parser.add_argument("--run-id", help="Directory under runs/ (also used to resume)")
    args = parser.parse_args()
    run_id = args.run_id or ("lr4-" + args.split)
    if Path(run_id).name != run_id or run_id in (".",".."):
        parser.error("run-id must be a directory name")
    config = read(args.config)
    suite = get_suites("v1.2.2")["workspace"]
    tasks = dataset(suite)
    client = OpenAI(base_url=config["base_url"], api_key=os.environ.get("LAB4_MODEL_KEY", "local"),
                    max_retries=0, timeout=config["timeout"])
    directory = ROOT / "runs" / run_id
    directory.mkdir(exist_ok=True, parents=True)
    with FileLock(str(directory / ".lock"), timeout=0):
        series(directory, args.split, config, suite, tasks, client)


if __name__ == "__main__":
    main()
