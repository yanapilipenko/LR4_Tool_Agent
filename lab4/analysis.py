"""Build the paired benchmark tables from the append-only results file."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

MODES = {"react": "ReAct", "plan": "Plan-then-execute"}
OUTCOMES = {"all": "Все", "success": "Успешные", "failure": "Неуспешные"}
GROUPS = {"all": "Все задачи", "one": "Один эталонный вызов",
          "multiple": "Несколько эталонных вызовов", "read": "Только чтение",
          "write": "Изменение состояния", "unknown": "Группа неизвестна"}
PAIRS = {"both": "Оба режима", "react_only": "Только ReAct", "plan_only": "Только план",
         "neither": "Ни один", "missing": "Пары с пропуском"}
FIELDS = {"model_calls": "Вызовы модели", "tool_calls": "Попытки вызова инструмента",
          "input_tokens": "Входные токены", "output_tokens": "Выходные токены",
          "total_tokens": "Всего токенов", "seconds": "Время, с"}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(run_dir, tasks):
    rows = {}
    groups = {}
    path = run_dir / "results.jsonl"
    if not path.exists():
        return rows, groups
    with path.open(encoding="utf-8-sig") as source:
        for index, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["task_id"], row["mode"]
            if key[0] not in tasks or key[1] not in MODES or key in rows:
                raise ValueError(f"{path}:{index}: unexpected or repeated episode {key}")
            if not isinstance(row["success"], bool) or not isinstance(row["changes_state"], bool):
                raise ValueError(f"{path}:{index}: invalid boolean")
            if type(row["reference_calls"]) is not int or row["reference_calls"] < 1:
                raise ValueError(f"{path}:{index}: invalid reference call count")
            group = ("one" if row["reference_calls"] == 1 else "multiple",
                     "write" if row["changes_state"] else "read")
            if key[0] in groups and group != groups[key[0]]:
                raise ValueError(f"{path}:{index}: inconsistent task groups")
            rows[key], groups[key[0]] = row, group
    return rows, groups


def summarize(run_id, split, config, tasks, rows, groups):
    missing = [{"task_id": task, "mode": mode} for task in tasks for mode in MODES
               if (task, mode) not in rows]
    metrics = {"run_id": run_id, "split": split, "model": config.get("model"),
               "tasks": len(tasks), "episodes_planned": len(tasks) * len(MODES),
               "episodes_recorded": len(rows), "missing": missing, "success": {},
               "paired": {label: [] for label in PAIRS}, "costs": {}, "failures": {}}
    for task in tasks:
        first = rows.get((task, "react"))
        second = rows.get((task, "plan"))
        if first is None or second is None:
            label = "missing"
        else:
            label = {(True, True): "both", (True, False): "react_only",
                     (False, True): "plan_only", (False, False): "neither"
                     }[first["success"], second["success"]]
        metrics["paired"][label].append(task)
    change = len(metrics["paired"]["plan_only"]) - len(metrics["paired"]["react_only"])
    metrics["delta_pp"] = None if missing else 100 * change / len(tasks)
    for mode in MODES:
        successes = {}
        for label in GROUPS:
            ids = [task for task in tasks if label == "all" or label in groups.get(task, ("unknown",))]
            if label == "unknown" and not ids:
                continue
            present = [rows[(task, mode)] for task in ids if (task, mode) in rows]
            k = sum(row["success"] for row in present)
            successes[label] = {"success": k, "planned": len(ids), "recorded": len(present),
                                "missing": len(ids) - len(present),
                                "pct": 100 * k / len(ids) if ids else None}
        metrics["success"][mode] = successes
        episodes = [rows[(task, mode)] for task in tasks if (task, mode) in rows]
        metrics["failures"][mode] = dict(sorted(Counter(
            row.get("failure") or row["reason"] for row in episodes if not row["success"]).items()))
        metrics["costs"][mode] = {}
        for outcome in OUTCOMES:
            subset = [row for row in episodes
                      if outcome == "all" or row["success"] == (outcome == "success")]
            dist = {}
            for field in FIELDS:
                values = []
                for row in subset:
                    if field == "total_tokens":
                        values.append(row["input_tokens"] + row["output_tokens"])
                    else:
                        values.append(row[field])
                dist[field] = ({"median": median(values), "min": min(values), "max": max(values)}
                               if values else None)
            metrics["costs"][mode][outcome] = {"n": len(subset), **dist}
    return metrics


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def number(value):
    return f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def markdown(metrics):
    n = metrics["tasks"]
    lines = ["# Сравнение режимов управления", "",
             f'Серия `{metrics["run_id"]}`, выборка `{metrics["split"]}`. '
             f'Записано {metrics["episodes_recorded"]} из {metrics["episodes_planned"]} эпизодов. '
             f'Каждый режим запланирован для {n} задач.', "",
             "## Успешность", "",
             "| Группа задач | Режим | Успехи / запланированные | Доля | Пропуски |",
             "|---|---|---:|---:|---:|"]
    for group, label in GROUPS.items():
        for mode, name in MODES.items():
            value = metrics["success"][mode].get(group)
            if value is None:
                continue
            pct = "—" if value["pct"] is None else number(value["pct"]) + "%"
            lines.append(f'| {label} | {name} | {value["success"]} из {value["planned"]} '
                         f'| {pct} | {value["missing"]} |')
    if metrics["missing"]:
        lines += ["", "Серия продолжается. Доли показывают подтверждённые успехи "
                  "среди всех запланированных задач. Для задач без обеих записей "
                  "принадлежность к группе ещё неизвестна."]
    lines += ["", "## Попарное сравнение", "",
              f"Знаменатель — {n} задач. Каждая полная пара содержит по одному эпизоду "
              "на режим.", "", "| Исход | Число задач |", "|---|---:|"]
    for outcome, label in PAIRS.items():
        lines.append(f'| {label} | {len(metrics["paired"][outcome])} |')
    if metrics["delta_pp"] is not None:
        lines += ["", f'При переходе с ReAct на план исправлено '
                  f'{len(metrics["paired"]["plan_only"])} задач, испорчено '
                  f'{len(metrics["paired"]["react_only"])}. Разность успешности '
                  f'{number(metrics["delta_pp"])} п. п.']
    lines += ["", "## Затраты на эпизод", "",
              "Для каждой группы приведены медиана и диапазон от минимума до максимума. "
              "Токены суммируются по всем обращениям модели внутри эпизода.", "",
              "| Режим | Группа | Эпизоды | " + " | ".join(FIELDS.values()) + " |",
              "|---|---|---:|" + "---:|" * len(FIELDS)]
    for mode, name in MODES.items():
        for outcome, label in OUTCOMES.items():
            subset = metrics["costs"][mode][outcome]
            cells = []
            for field in FIELDS:
                value = subset[field]
                cells.append("—" if value is None else
                             f'{number(value["median"])} ({number(value["min"])}–'
                             f'{number(value["max"])})')
            lines.append(f'| {name} | {label} | {subset["n"]} | ' + " | ".join(cells) + " |")
    lines += ["", "## Причины неудач", "",
              "| Причина | ReAct | Plan-then-execute |", "|---|---:|---:|"]
    failures = metrics["failures"]
    labels = sorted(set(failures["plan"]) | set(failures["react"]))
    for label in labels:
        lines.append(f'| {cell(label)} | {failures["react"].get(label, 0)} '
                     f'| {failures["plan"].get(label, 0)} |')
    lines.append(f'| Всего неуспешных записанных эпизодов | {sum(failures["react"].values())} '
                 f'| {sum(failures["plan"].values())} |')
    return "\n".join(lines) + "\n"


def analyze(run_dir):
    run_dir = Path(run_dir).resolve()
    root = Path(__file__).resolve().parent.parent
    meta = load_json(run_dir / "metadata.json")
    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        config_path = root / "config.yaml"
    config = load_json(config_path)
    tasks = load_json(root / "data" / "tasks.json")[meta["split"]]
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("the task list must be nonempty and contain unique IDs")
    rows, groups = read_rows(run_dir, tasks)
    metrics = summarize(meta["run_id"], meta["split"], config, tasks, rows, groups)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2)
                                          + "\n", encoding="utf-8")
    (run_dir / "tables.md").write_text(markdown(metrics), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    analyze(parser.parse_args().run_dir)
