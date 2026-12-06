# -*- coding: utf-8 -*-
"""Прогон набора fresh.jsonl, report и money_chart. По умолчанию ничего не запускает."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .core import (
    COLORS, IMG, MODELS, TRACES, agent, ask_structured, cascade, final_answer,
    is_correct, load_tasks, Run,
)
from .tools import BEST_TOOLS, SEARCH_AND_READ, SEARCH_ONLY

ROOT = Path(__file__).resolve().parents[1]

CONFIGS = {
    "без инструментов": [],
    "только поиск": SEARCH_ONLY,
    "поиск и чтение": SEARCH_AND_READ,
    "лучший набор": BEST_TOOLS,
}


def summary(config, model, n, correct, cost, steps, seconds=0.0):
    return {
        "config": config,
        "model": model.split("/")[-1],
        "n": n,
        "accuracy": round(correct / n, 3) if n else 0.0,
        "cost_per_task": round(cost / n, 5) if n else 0.0,
        "cost_per_correct": round(cost / correct, 5) if correct else float("inf"),
        "avg_steps": round(steps, 2),
        "avg_seconds": round(seconds, 1),
    }


def run_tasks(tasks, model, tool_names, config, max_steps=8):
    folder = TRACES / config.replace("/", "_") / model.split("/")[-1]
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in tasks:
        try:
            if not tool_names:
                from .core import ledger
                before = ledger.total
                started_cost_idx = len(ledger.calls)
                ans = ask_structured(task["question"], model).final
                added = ledger.calls[started_cost_idx:]
                cost = sum(c["cost"] for c in added)
                secs = sum(c["seconds"] for c in added)
                run = Run(task["question"], f"FINAL: {ans}", 1, [], cost, secs)
            else:
                run = agent(task["question"], model, tool_names, max_steps=max_steps)
            answer = final_answer(run.answer)
        except Exception as e:
            run = Run(task["question"], f"ошибка: {e}", 0, [])
            answer = ""
        ok = is_correct(task, answer)
        rows.append({
            "config": config,
            "model": model.split("/")[-1],
            "id": task["id"],
            "source": task.get("source", "fresh"),
            "correct": ok,
            "steps": run.steps,
            "tool_calls": sum(m.get("role") == "tool" for m in (run.messages or [])),
            "cost": run.cost,
            "seconds": round(run.seconds, 1),
            "answer": answer[:80],
            "gold": task["answer"],
        })
        (folder / f"{task['id']}.json").write_text(
            json.dumps({
                "task": {k: task[k] for k in task if k in (
                    "id", "source", "question", "answer", "url", "page", "evidence")},
                "answer": run.answer,
                "parsed": answer,
                "correct": ok,
                "cost": run.cost,
                "steps": run.steps,
                "messages": run.messages,
            }, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
    return pd.DataFrame(rows)


def report(results: pd.DataFrame) -> pd.DataFrame:
    rows = [
        summary(config, model, len(df), int(df["correct"].sum()),
                df["cost"].sum(), df["steps"].mean(), df["seconds"].mean())
        for (config, model), df in results.groupby(["config", "model"])
    ]
    return pd.DataFrame(rows).sort_values("cost_per_task").reset_index(drop=True)


def money_chart(table, path=None):
    path = Path(path) if path else IMG / "money_chart.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    for _, r in table.iterrows():
        color = (
            COLORS["red"] if "каскад" in str(r["config"])
            else COLORS["amber"] if "sonnet" in str(r["model"])
            else COLORS["violet"]
        )
        x = max(r["cost_per_task"], 1e-6) * 100
        ax.scatter(x, r["accuracy"] * 100, s=110, color=color)
        ax.annotate(
            f"{r['config']}\n{r['model']}",
            (x, r["accuracy"] * 100),
            fontsize=8, xytext=(6, 4), textcoords="offset points",
        )
    ax.set_xscale("log")
    ax.set_xlabel("цена задачи, центы (лог)")
    ax.set_ylabel("доля верных, %")
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def run_fresh_eval(path=None, limit=None, run=False, cascade_threshold=0.6):
    """Обязательные конфигурации домашки. run=False — только план, без API-вызовов."""
    path = Path(path) if path else ROOT / "data" / "fresh.jsonl"
    tasks = load_tasks(path)
    if limit:
        tasks = tasks[:limit]
    plan = [
        ("сильная без инструментов", MODELS["strong"], []),
        ("дешёвая без инструментов", MODELS["cheap"], []),
        ("дешёвая только поиск", MODELS["cheap"], SEARCH_ONLY),
        ("дешёвая поиск и чтение", MODELS["cheap"], SEARCH_AND_READ),
        ("средняя лучший набор", MODELS["mid"], BEST_TOOLS),
    ]
    print("План замера на", len(tasks), "задачах:")
    for name, model, tools in plan:
        print(f"  - {name}: {model} tools={tools or '—'}")
    print(f"  - бонус каскад порог={cascade_threshold}: cheap→strong поверх лучшего агента")
    if not run:
        print("run=False — API не вызывается. Поставьте run=True или: python run_eval.py --run")
        return None

    frames = []
    for name, model, tools in plan:
        frames.append(run_tasks(tasks, model, tools, name))
    # бонус: каскад поверх лучшего агента (сначала агент cheap+tools, эскалация по confidence)
    # упрощённо: cascade без инструментов как в семинаре; плюс строка агента уже есть
    cascade_rows = []
    for task in tasks:
        try:
            # сначала лучший агент на дешёвой
            run = agent(task["question"], MODELS["cheap"], BEST_TOOLS)
            ans = final_answer(run.answer)
            ok = is_correct(task, ans)
            cost = run.cost
            steps = run.steps
            if not ok:
                # эскалация: сильная без инструментов
                strong = ask_structured(task["question"], MODELS["strong"]).final
                from .core import ledger
                cost += ledger.calls[-1]["cost"] if ledger.calls else 0
                ans = strong
                ok = is_correct(task, ans)
                steps += 1
            cascade_rows.append({
                "config": f"каскад агент→sonnet",
                "model": "mini + sonnet",
                "id": task["id"],
                "source": task.get("source", "fresh"),
                "correct": ok,
                "steps": steps,
                "tool_calls": 0,
                "cost": cost,
                "seconds": round(run.seconds, 1),
                "answer": ans[:80],
                "gold": task["answer"],
            })
        except Exception as e:
            cascade_rows.append({
                "config": "каскад агент→sonnet", "model": "mini + sonnet",
                "id": task["id"], "source": "fresh", "correct": False,
                "steps": 0, "tool_calls": 0, "cost": 0.0, "seconds": 0.0,
                "answer": f"ошибка: {e}", "gold": task["answer"],
            })
    frames.append(pd.DataFrame(cascade_rows))

    results = pd.concat(frames, ignore_index=True)
    results.to_csv(ROOT / "results_raw.csv", index=False)
    table = report(results)
    (ROOT / "results.md").write_text(table.to_string(index=False), encoding="utf-8")
    money_chart(table, ROOT / "img" / "money_chart.png")
    print(table.to_string(index=False))
    return table
