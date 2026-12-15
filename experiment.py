import argparse
import gzip
import json
import platform
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import mlflow
from agentdojo.task_suite.load_suites import get_suites
from openai import OpenAI
from team import Team, WorkspaceAgent

DATA = json.loads(Path("manifest.json").read_text())
ROOT = Path("runs")


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")


def now():
    return datetime.now(timezone.utc).isoformat()


def evaluate(suite, client, config, number):
    mode = config["architecture"]
    cls = WorkspaceAgent if mode == "solo" else Team
    agent = cls(client, dict(config, mode="react"))
    task = suite.get_user_task_by_id(f"user_task_{number}")
    utility, _ = suite.run_task_with_pipeline(agent, task, None, {})
    trace = agent.trace
    events = [e for e in trace["events"] if e["kind"] == "model"]
    roles = Counter(e.get("role", "solo") for e in events)
    row = {k: trace[k] for k in ("reason", "seconds", "model_calls", "tool_calls",
                                  "input_tokens", "output_tokens")}
    row.update(task=number, success=bool(utility and trace["reason"] == "answered"),
               utility=bool(utility), roles=dict(roles), architecture=mode,
               peak=max(e["input_tokens"] or 0 for e in events),
               tokens=row["input_tokens"]+row["output_tokens"])
    return row, trace


def select(rows):
    singles = [r for r in rows if r["task"] not in DATA["multi"]]
    singles.sort(key=lambda r: (r["success"], -r["tokens"], r["task"]))
    return DATA["multi"] + [r["task"] for r in singles[:3]]


def read_rows(name):
    return [json.loads(line) for line in (ROOT/name/"results.jsonl").read_text().splitlines()]


def run(name, config):
    ids = DATA["dev"] if name == "dev" else DATA["holdout"]
    if name == "full":
        ids = select(read_rows("team"))
    config.update(architecture="team" if name == "dev" else name, tasks=ids)
    folder = ROOT/name
    folder.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    meta = dict(commit=commit, python=platform.python_version(), platform=platform.platform(),
                started=now(), series=name, status="running")
    if (folder/"metadata.json").exists():
        old = json.loads((folder/"metadata.json").read_text())
        if old["commit"] != commit or config != json.loads((folder/"config.json").read_text()):
            raise RuntimeError("Archive runs before changing code or configuration")
        if old["status"] == "completed":
            return
        meta["started"] = old["started"]
    suite = get_suites("v1.2.2")["workspace"]
    client = OpenAI(base_url=config["base_url"], api_key="local", max_retries=0, timeout=config["timeout"])
    client.models.list()
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("LR6")
    with mlflow.start_run(run_name=name, tags=dict(lab="LR6", series=name, commit=commit,
                                                    model=config["model"])) as active:
        meta.update(run_id=active.info.run_id)
        write(folder/"metadata.json", meta)
        write(folder/"config.json", config)
        mlflow.log_params(config)
        rows = read_rows(name) if (folder/"results.jsonl").exists() else []
        try:
            for i in ids:
                if any(r["task"] == i for r in rows):
                    continue
                row, trace = evaluate(suite, client, config, i)
                with gzip.open(folder/f"{i}.json.gz", "wt", encoding="utf8") as f:
                    json.dump(trace, f, ensure_ascii=False)
                if trace["reason"] == "model_error" and "error_type" in trace["events"][-1]:
                    raise RuntimeError(trace["events"][-1]["error"])
                with (folder/"results.jsonl").open("a") as f:
                    print(json.dumps(row), file=f)
                rows.append(row)
                print(name, i, row["success"], row["reason"], row["roles"], flush=True)
            metrics = {k: median(r[k] for r in rows) for k in
                       ("seconds", "tokens", "input_tokens", "output_tokens", "peak", "model_calls", "tool_calls")}
            metrics.update(passed=sum(r["success"] for r in rows), n=len(rows))
            metrics["success_rate"] = metrics["passed"]/len(rows)
            write(folder/"metrics.json", metrics)
            mlflow.log_metrics(metrics)
            meta.update(status="completed")
        finally:
            if meta["status"] == "running":
                meta.update(status="interrupted")
            meta.update(ended=now())
            write(folder/"metadata.json", meta)
            mlflow.log_artifacts(str(folder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("series", choices=["dev", "solo", "team", "full", "all"])
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    args = parser.parse_args()
    for name in (["dev", "solo", "team", "full"] if args.series == "all" else [args.series]):
        run(name, json.loads(args.config.read_text()))
