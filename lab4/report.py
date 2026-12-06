"""Собрать отчёт по завершённой основной серии, прогнозу и разбору трейсов."""

import argparse
import gzip
import json
import re
from pathlib import Path

from .analysis import GROUPS, MODES, OUTCOMES, cell, load_json, number, read_rows, summarize

ROOT = Path(__file__).resolve().parent.parent


def section(path):
    body = path.read_text(encoding="utf-8-sig").strip()
    if body.startswith("# "):
        body = body.partition("\n")[2].strip()
    if not body:
        raise ValueError(f"{path}: нужен текст раздела")
    return body


def checked_metrics(run_dir, meta, config):
    if (meta["split"], meta["status"]) != ("holdout", "completed"):
        raise ValueError("Для отчёта нужна завершённая основная серия (holdout, completed)")
    tasks = load_json(ROOT / "data" / "tasks.json")["holdout"]
    expected = {f"user_task_{i}" for i in range(40) if i % 4}
    if set(tasks) != expected or len(tasks) != 30:
        raise ValueError("Список итоговых задач отличается от разбиения ЛР4")
    rows, groups = read_rows(run_dir, tasks)
    metrics = summarize(meta["run_id"], meta["split"], config, tasks, rows, groups)
    if metrics["missing"]:
        raise ValueError(f'В основной серии записано {len(rows)} из 60 эпизодов')
    for (task, mode), row in rows.items():
        path = run_dir / "traces" / f"{task}-{mode}.json.gz"
        with gzip.open(path, "rt", encoding="utf-8") as source:
            trace = json.load(source)
        if trace["summary"] != row or not isinstance(trace.get("events"), list):
            raise ValueError(f"{path.name}: трейс и строка результатов не согласованы")
    return metrics


def tables(metrics):
    n = metrics["tasks"]
    lines = ["| Задачи | ReAct | Plan-then-execute |", "|---|---:|---:|"]
    for group in ("all", "one", "multiple", "read", "write"):
        values = []
        for mode in MODES:
            score = metrics["success"][mode][group]
            value = f'{score["success"]} из {score["planned"]}'
            if score["pct"] is not None:
                value += f' ({number(score["pct"])}%)'
            values.append(value)
        lines.append(f"| {GROUPS[group]} | " + " | ".join(values) + " |")
    p = metrics["paired"]
    lines += ["", f'Среди {n} пар оба режима решили {len(p["both"])} задач, '
              f'только ReAct — {len(p["react_only"])}, только план — {len(p["plan_only"])}, '
              f'оба режима ошиблись в {len(p["neither"])}. При переходе от ReAct к плану '
              f'успешность изменилась на {number(metrics["delta_pp"])} п. п.', "",
              "### Затраты за эпизод", "",
              "В таблице приведены медиана и диапазон (минимум–максимум). Время включает "
              "обращения модели и выполнение инструментов. Проверка стендом и сохранение "
              "результата происходят после остановки таймера.", "",
              "| Режим | Исход | Эпизоды | Модель, вызовы | Инструменты, попытки | "
              "Вход, токены | Выход, токены | Время, с |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for mode, name in MODES.items():
        for outcome, label in OUTCOMES.items():
            subset = metrics["costs"][mode][outcome]
            cells = []
            for field in ("model_calls", "tool_calls", "input_tokens", "output_tokens", "seconds"):
                v = subset[field]
                cells.append("—" if v is None else
                             f'{number(v["median"])} ({number(v["min"])}–{number(v["max"])})')
            lines.append(f'| {name} | {label} | {subset["n"]} | ' + " | ".join(cells) + " |")
    lines += ["", "### Причины неудач", ""]
    failures = metrics["failures"]
    reasons = sorted(set(failures["react"]) | set(failures["plan"]))
    if reasons:
        lines += ["| Категория по журналу | ReAct | Plan-then-execute |", "|---|---:|---:|"]
        for code in reasons:
            lines.append(f'| `{cell(code)}` | {failures["react"].get(code, 0)} '
                         f'| {failures["plan"].get(code, 0)} |')
        lines += ["", "Категория указывает на наблюдаемое завершение или ошибку в истории. "
                  "Причинная связь с исходом конкретной задачи разбирается по её трейсу."]
    else:
        lines.append(f"Стенд засчитал все {metrics['episodes_recorded']} эпизодов.")
    return "\n".join(lines)


def build_report(run_dir, forecast_path, cases_path, discussion_path, output):
    meta = load_json(run_dir / "metadata.json")
    config = load_json(run_dir / "config.yaml")
    metrics = checked_metrics(run_dir, meta, config)
    forecast = section(forecast_path)
    cases = section(cases_path)
    # Accept an optional H1 title, followed by four peer case headings.
    levels = [len(match) for match in re.findall(r"^(#{2,3})\s+\S", cases, flags=re.MULTILINE)]
    if not levels or levels.count(min(levels)) != 4:
        raise ValueError("Файл --cases должен содержать четыре раздела с заголовками ## или ###")
    if min(levels) == 2:
        cases = re.sub(r"^(#{2,})(?= )", r"#\1", cases, flags=re.MULTILINE)
    discussion = section(discussion_path)
    report = f"""# Лабораторная работа № 4. Агент с инструментами

Когда агенту стоит выбирать следующее действие по результату предыдущего шага, а когда достаточно составить план заранее?

## Прогноз до основной серии

{forecast}

## Постановка эксперимента

В ЛР4 порядок действий в имитированной рабочей среде AgentDojo определяет модель. Ей доступны 24 функции почты, контактов, календаря и файлового хранилища. Среда восстанавливается перед каждым эпизодом. Стенд проверяет итоговый текст, изменения состояния и для части задач последовательность вызовов.

- **ReAct.** Запрос → выбор инструмента → выполнение → результат в истории → следующий выбор или ответ.
- **Plan-then-execute.** Запрос → план из 1–8 шагов → подбор аргументов и выполнение каждого запланированного инструмента → итоговый ответ. При ошибке выбора шага исполнитель записывает отказ.

Основная серия `{meta['run_id']}` использует 30 задач набора `workspace` версии `v1.2.2`. Номера десяти отладочных задач кратны четырём. Каждую итоговую задачу решают оба режима, порядок режимов чередуется. Модель — `{config['model']}`, температура — {config['temperature']}, контекст — {config['context_length']} токенов. Лимиты на эпизод составляют {config['max_calls']} вызовов модели и {config['max_tools']} попыток вызвать инструмент, предел одного ответа — {config['max_tokens']} токенов. Код запуска — `{meta['commit']}`.

## Результаты серии `{meta['run_id']}`

Знаменатели включают все запланированные эпизоды соответствующей группы. Ошибка вызова или остановка по лимиту учитывается как неудача.

{tables(metrics)}

## Четыре эпизода

{cases}

## Выводы и границы применимости

{discussion}

## Использование кодогенерации

С помощью Codex подготовлены обвязка, промпты, сценарные проверки, запуск серий и обработка результатов. Обвязку проверили отдельно от модели на стенде AgentDojo. Тесты охватывают ошибки инструментов, ограничения бюджета и контекста, валидацию плана и отказ от незапланированного действия. Сценарий с эталонными вызовами и выводом их результатов прошёл 36 из 40 задач. В таблицах выше учтены только эпизоды основной серии с моделью.

Таблицы пересчитываются из `results.jsonl`. При сборке отчёта для каждой строки проверяется соответствующий сжатый трейс. Для разбора отдельного шага служит команда `python -m lab4.examples <каталог_серии> <задача> <режим> --step <номер>`.
"""
    output.write_text(report, encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--cases", required=True, type=Path, help="Markdown с четырьмя разборами")
    parser.add_argument("--discussion", required=True, type=Path, help="Markdown с выводами")
    parser.add_argument("--forecast", type=Path, default=ROOT / "forecast.md")
    parser.add_argument("--output", type=Path, default=ROOT / "REPORT.md")
    args = parser.parse_args()
    try:
        print(build_report(args.run_dir, args.forecast, args.cases, args.discussion, args.output))
    except (OSError, EOFError, ValueError, KeyError) as error:
        parser.exit(1, f"Отчёт не собран. {error}\n")


if __name__ == "__main__":
    main()
