"""Recompute paired comparisons from the artifacts of selected MLflow runs."""
import json
from statistics import median
import mlflow
from experiment import DATA, ROOT, Path


def load():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    runs = mlflow.search_runs(experiment_names=["LR6"], filter_string="attributes.status = 'FINISHED'")
    result = {}
    for name in ("solo", "team", "full"):
        uid = json.loads((ROOT/name/"metadata.json").read_text())["run_id"]
        row = runs[runs.run_id == uid].iloc[0]
        path = Path(mlflow.artifacts.download_artifacts(run_id=uid, artifact_path="results.jsonl"))
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        result[name] = {r["task"]: r for r in rows}
        assert len(result[name]) == len(rows) == row["metrics.n"]
    return result


def compare(left, right, ids):
    cells = [[] for _ in range(4)]
    for i in ids:
        cells[2*int(left[i]["success"])+int(right[i]["success"])].append(i)
    return cells


def summary(data):
    solo, team, full = (data[n] for n in ("solo","team","full"))
    assert set(solo) == set(team) == set(DATA["holdout"])
    assert len(full) == 10 and set(DATA["multi"]) <= set(full)
    lines = ["# Сравнение архитектур", "", "Переходы от первого варианта ко второму. В ячейках указаны номера задач.",
             "", "|Группа|Первый|Второй|Оба решили|Выигрыш|Потеря|Оба не решили|",
             "|---|---:|---:|---|---|---|---|"]
    for title, a,b,ids in [("Один → команда",solo,team,sorted(team)),
                          ("Несколько сервисов",solo,team,DATA["multi"]),
                          ("Один сервис",solo,team,sorted(set(team)-set(DATA["multi"]))),
                          ("Команда → полный запрос",team,full,sorted(full))]:
        fail, gain, loss, both = compare(a,b,ids)
        lists = [" ".join(map(str, group)) or "—" for group in (both,gain,loss,fail)]
        lines.append(f"|{title}|{len(loss+both)}/{len(ids)}|{len(gain+both)}/{len(ids)}|"+"|".join(lists)+"|")
    for title, a,b in [("Один → команда", solo,team), ("Команда → полный запрос",team,full)]:
        lines.extend(["","## "+title,"","|Медиана [мин…макс]|Первый|Второй|Отношение медиан|",
                      "|---|---:|---:|---:|"])
        for k in ("model_calls","tool_calls","input_tokens","output_tokens","tokens","seconds","peak",
                  "solo","manager","email","calendar","files"):
            values = [[x[i].get(k,x[i]["roles"].get(k,0)) for i in b] for x in (a,b)]
            m,n = map(median,values)
            ratio = f"{n/m:.2f}×" if m else "—"
            cells = [f"{median(v):.2f} [{min(v):.2f}…{max(v):.2f}]" for v in values]
            lines.append(f"|{k}|{cells[0]}|{cells[1]}|{ratio}|")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    report = summary(load())
    Path("TABLES.md").write_text(report, encoding="utf8")
    print(report)
