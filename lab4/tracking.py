"""Зарегистрировать сохранённую серию и её график в локальном MLflow.

База использует абсолютные URI артефактов. При переносе проекта сохраните старый
tracking отдельно и повторно импортируйте каталоги запусков в чистый tracking
командой python -m lab4.tracking <каталог запуска>.
"""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from matplotlib.figure import Figure
from mlflow import MlflowClient
from mlflow.entities import Metric, Param

from .analysis import GROUPS, MODES, analyze, load_json

ROOT = Path(__file__).resolve().parent.parent


def plot_success(metrics, path):
    groups = ["all", "one", "multiple", "read", "write"]
    colors = {"react": "#26618A", "plan": "#AB4C24"}
    fig = Figure(figsize=(9, 4.7), layout="constrained")
    axis = fig.subplots()
    for i, (mode, label) in enumerate(MODES.items()):
        for j, group in enumerate(groups):
            row = metrics["success"][mode][group]
            if not row["planned"]:
                continue
            y = j + (i - 0.5) * 0.36
            bar = axis.barh(y, row["pct"], height=0.28, color=colors[mode],
                            label=label if j == 0 else None)
            axis.bar_label(bar, labels=[f'{row["success"]}/{row["planned"]}'],
                           padding=4, fontsize=9)
    axis.set_yticks(range(len(groups)), [GROUPS[group] for group in groups])
    axis.invert_yaxis()
    axis.set_xlim(0, 115)
    axis.set_xticks(range(0, 101, 20))
    axis.set_xlabel("Успешные эпизоды, % от запланированных")
    axis.set_title(f'Серия {metrics["run_id"]} · записано {metrics["episodes_recorded"]} '
                   f'из {metrics["episodes_planned"]} эпизодов', loc="left")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="x", alpha=0.2)
    fig.legend(*axis.get_legend_handles_labels(), loc="outside lower center", ncol=2,
               frameon=False)
    fig.savefig(path, dpi=150)


def track(run_dir):
    """Update one run in tracking/mlflow.db. Returns its MLflow run ID."""
    run_dir = Path(run_dir).resolve()
    meta = load_json(run_dir / "metadata.json")
    config = load_json(run_dir / "config.yaml")
    metrics = analyze(run_dir)
    plot_success(metrics, run_dir / "success.png")

    store = ROOT / "tracking"
    artifacts = store / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    artifact_uri = artifacts.as_uri()
    client = MlflowClient(tracking_uri="sqlite:///" + (store / "mlflow.db").as_posix())
    experiment_name = "LR4-workspace"
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        exp_id = client.create_experiment(experiment_name, artifact_location=artifact_uri)
    else:
        if exp.artifact_location.rstrip("/") != artifact_uri:
            raise RuntimeError("После переноса проекта сохраните прежний tracking отдельно "
                               "и повторите импорт в пустой каталог tracking.")
        exp_id = exp.experiment_id
    key = hashlib.sha256(meta["run_id"].encode("utf-8")).hexdigest()
    found = client.search_runs([exp_id], filter_string=f"tags.series_key = '{key}'", max_results=2)
    if len(found) > 1:
        raise ValueError(f"Ambiguous MLflow run identity for {meta['run_id']}")
    start = int(datetime.fromisoformat(meta["started_at"]).timestamp() * 1000)
    end = int(datetime.fromisoformat(meta.get("finished_at") or meta["started_at"]).timestamp() * 1000)
    tags = {"lab": "LR4", "series": meta["series"], "series_key": key, "commit": meta["commit"],
            "model": config["model"], "split": meta["split"], "mlflow.runName": meta["run_id"]}
    if found:
        if found[0].data.tags.get("commit") != meta["commit"]:
            raise ValueError("This MLflow series name already belongs to a different commit")
        run_id = found[0].info.run_id
    else:
        run_id = client.create_run(exp_id, tags=tags, start_time=start).info.run_id

    params = [Param(k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
              for k, v in config.items()]
    values = {"planned": metrics["episodes_planned"], "recorded": metrics["episodes_recorded"],
              "missing": len(metrics["missing"])}
    for mode in MODES:
        for group, score in metrics["success"][mode].items():
            if score["pct"] is not None:
                values[f"{mode}.{group}.success_pct"] = score["pct"]
        for field in ("model_calls", "tool_calls", "input_tokens", "output_tokens", "seconds"):
            distribution = metrics["costs"][mode]["all"][field]
            if distribution:
                values[f"{mode}.median.{field}"] = distribution["median"]
    for label, tasks in metrics["paired"].items():
        values[f"paired.{label}"] = len(tasks)
    if metrics["delta_pp"] is not None:
        values["paired.delta_pp"] = metrics["delta_pp"]
    step = metrics["episodes_recorded"]
    client.log_batch(run_id, params=params,
                     metrics=[Metric(k, float(v), end, step) for k, v in values.items()])
    for item in sorted(run_dir.iterdir()):
        if item.name.startswith(".") or item.suffix == ".tmp":
            continue
        if item.is_dir():
            client.log_artifacts(run_id, str(item), artifact_path=item.name)
        else:
            client.log_artifact(run_id, str(item))
    if meta["status"] in ("completed", "failed"):
        status = "FINISHED" if meta["status"] == "completed" else "FAILED"
        client.set_terminated(run_id, status=status, end_time=end)
    return run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    print(track(parser.parse_args().run_dir))
