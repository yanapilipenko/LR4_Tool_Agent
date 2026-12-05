"""Read saved episodes for trace analysis and the lab demonstration."""

import argparse
import gzip
import json
import re
from pathlib import Path


def excerpt(value, limit):
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False)
    # Keep one printable terminal line per excerpt.
    value = " ".join(value.split())
    value = "".join(char for char in value if char.isprintable())
    if len(value) > limit:
        return value[:limit] + f" … [скрыто {len(value) - limit} симв.]"
    return value


def overview(run_dir):
    records = {}
    with (run_dir / "results.jsonl").open(encoding="utf-8-sig") as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                records.setdefault(row["task_id"], {})[row["mode"]] = row
    print("Задача           ReAct                                  Plan-then-execute")
    for task in sorted(records, key=lambda identifier: int(identifier.rsplit("_", 1)[1])):
        cells = []
        for mode in ("react", "plan"):
            row = records[task].get(mode)
            if row is None:
                cells.append("ожидается")
            else:
                status = "успех" if row["success"] else row.get("failure") or row["reason"]
                cells.append(f'{status} · {row["model_calls"]} мод. / {row["tool_calls"]} инстр.')
        print(f"{task:<16} {cells[0]:<38} {cells[1]}")
    if not records:
        print("Записанных эпизодов пока нет.")


def tool_request(call, limit):
    function = call.get("function", {})
    return f'{function.get("name", "?")}({excerpt(function.get("arguments", ""), limit)})'


def show_model(event, limit, detailed):
    messages = event["messages"]
    print(f'  Вход: {len(messages)} сообщений, {event.get("input_tokens")} токенов. '
          f'Выход: {event.get("output_tokens")} токенов.')
    tools = event["tools"]
    print("  Доступные инструменты:", (", ".join(tools) or "нет") if detailed or len(tools) <= 1
          else f'{len(tools)} (имена видны при --step)')
    selected = messages if detailed else messages[-1:]
    print("  История:" if detailed else "  Последнее входное сообщение:")
    for message in selected:
        role = message["role"]
        if message.get("content") is not None:
            print(f'    {role}: {excerpt(message["content"], limit)}')
        for call in message.get("tool_calls") or []:
            print(f"    {role}: {tool_request(call, limit)}")
    if event.get("error"):
        print("  Ошибка модели:", excerpt(event["error"], limit))
    response = event.get("response") or {}
    if response.get("content"):
        print("  Модель:", excerpt(response["content"], limit))
    for call in response.get("tool_calls") or []:
        print("  Модель запросила:", tool_request(call, limit))


def show_trace(run_dir, task, mode, limit, step=None):
    if not re.fullmatch(r"user_task_[0-9]+", task):
        raise ValueError("ожидается идентификатор вида user_task_4")
    path = run_dir / "traces" / f"{task}-{mode}.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as source:
        trace = json.load(source)
    row = trace["summary"]
    if (row["task_id"], row["mode"]) != (task, mode):
        raise ValueError("идентификатор или режим в файле отличаются от запрошенных")
    print(f'{task} · {mode} · {"успех" if row["success"] else "неудача"} · {row["reason"]}')
    print(f"Файл: {path}\nЛимит одной выдержки: {limit} символов после свёртки пробелов.")
    print("Запрос:", excerpt(trace.get("query", ""), limit))
    if trace.get("plan"):
        print("План:")
        for i, item in enumerate(trace["plan"], start=1):
            print(f'  {i}. {item["tool"]}: {excerpt(item["purpose"], limit)}')
    current = 0
    for event in trace["events"]:
        kind = event["kind"]
        if kind == "model":
            current += 1
        if step is not None and current != step:
            continue
        if kind == "model":
            print(f'\nВызов модели {current} · {event["stage"]}')
            show_model(event, limit, step is not None)
        elif kind == "tool":
            print(f'  {event["name"]} [{event["id"]}]:',
                  "ошибка" if event.get("error") else "результат",
                  excerpt(event["result"], limit))
        elif kind == "step_error":
            print("  Ошибка шага:", excerpt(event["error"], limit))
    if step is not None and step > current:
        raise ValueError(f"в эпизоде только {current} вызовов модели")
    if trace.get("error"):
        print("Ошибка обвязки:", excerpt(trace["error"], limit))
    print("\nИтоговый ответ:", excerpt(trace.get("answer", ""), limit))
    print(f'Всего: модель — {row["model_calls"]}, инструменты — {row["tool_calls"]}, '
          f'токены — {row["input_tokens"]} входных и {row["output_tokens"]} выходных, '
          f'время — {row["seconds"]:.2f} с.')


def main():
    parser = argparse.ArgumentParser(description="Сравнить сохранённые эпизоды или разобрать трейс.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("task_id", nargs="?")
    parser.add_argument("mode", choices=["react", "plan"], nargs="?")
    parser.add_argument("--chars", type=int, default=240, help="Символов на выдержку (по умолчанию 240)")
    parser.add_argument("--step", type=int, help="Показать всю историю для одного вызова модели, начиная с 1")
    args = parser.parse_args()
    if args.chars < 1 or (args.step is not None and args.step < 1):
        parser.error("--chars и --step должны быть положительными")
    if bool(args.task_id) != bool(args.mode) or (args.step is not None and not args.task_id):
        parser.error("для одного эпизода укажите task_id и mode")
    try:
        if args.task_id:
            show_trace(args.run_dir, args.task_id, args.mode, args.chars, args.step)
        else:
            overview(args.run_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Не удалось прочитать результаты: {exc}\n")


if __name__ == "__main__":
    main()

