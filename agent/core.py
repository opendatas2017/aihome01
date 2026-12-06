# -*- coding: utf-8 -*-
"""Ядро ReAct-агента: леджер, chat, цикл, проверка ответа (дырки семинара заполнены)."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import requests
from pydantic import BaseModel, Field, ValidationError

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

def _api_key() -> str:
    return (
        os.environ.get("LLM_API_KEY")
        or os.environ.get("VSELLM_API_KEY")
        or os.environ.get("OPENROUTER_API_KEY")
        or ""
    )


def _chat_url() -> str:
    # VseLLM: https://api.vsellm.ru/v1  →  .../v1/chat/completions
    base = (os.environ.get("LLM_BASE_URL") or "https://api.vsellm.ru/v1").rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


CHAT_URL = _chat_url()
HEADERS = {
    "Authorization": f"Bearer {_api_key()}",
    "Content-Type": "application/json",
    "HTTP-Referer": "https://postypashki.ru",
    "X-Title": "agents-course-homework01",
}
MODELS = {
    "cheap": os.environ.get("LLM_MODEL_CHEAP", "openai/gpt-4o-mini"),
    "mid": os.environ.get("LLM_MODEL_MID", "anthropic/claude-haiku-4.5"),
    "strong": os.environ.get("LLM_MODEL_STRONG", "anthropic/claude-sonnet-4.6"),
}
COLORS = {"violet": "#5436A3", "amber": "#F09000", "teal": "#00838F", "red": "#C43C3C", "grey": "#787882"}
TRACES = Path(__file__).resolve().parents[1] / "traces"
IMG = Path(__file__).resolve().parents[1] / "img"
TRACES.mkdir(exist_ok=True)
IMG.mkdir(exist_ok=True)

SYSTEM = (
    "Ты решаешь задачи. Если нужно посчитать или найти факт, вызывай инструменты, а не угадывай. "
    "Сначала найди статью через web_search или ddg_search, затем при необходимости читай тело "
    "статьи через page_find(title, keywords). "
    "Когда ответ готов, напиши его последней строкой в формате FINAL: <ответ>. "
    "Для числовых задач в FINAL только число, для фактов — короткая фраза дословно как в источнике."
)


@dataclass
class Ledger:
    calls: list = field(default_factory=list)

    def add(self, tag, model, usage, seconds=0.0):
        p, c = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        cost = usage.get("cost") or 0.0
        self.calls.append({
            "tag": tag, "model": model.split("/")[-1], "prompt": p, "completion": c,
            "cost": cost, "seconds": round(seconds, 2),
        })
        return cost

    @property
    def total(self):
        return sum(c["cost"] for c in self.calls)

    def table(self):
        df = pd.DataFrame(self.calls)
        if df.empty:
            return df
        return df.groupby(["tag", "model"]).agg(
            calls=("cost", "size"), prompt=("prompt", "sum"),
            completion=("completion", "sum"), cost=("cost", "sum"),
            seconds=("seconds", "sum"),
        ).round(5)


ledger = Ledger()


def post_with_retry(body, attempts=3):
    key = _api_key()
    if not key:
        raise RuntimeError("нет LLM_API_KEY / VSELLM_API_KEY / OPENROUTER_API_KEY: скопируйте .env.example в .env")
    url = _chat_url()
    HEADERS["Authorization"] = f"Bearer {key}"
    for attempt in range(attempts):
        r = requests.post(url, json=body, headers=HEADERS, timeout=120)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503) and attempt < attempts - 1:
            time.sleep(1.5 * (attempt + 1))
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")


def chat(messages, model, tools=None, tag="chat", temperature=None):
    body = {"model": model, "messages": messages}
    # OpenRouter: usage.include=true отдаёт cost в USD. У VseLLM обычно только токены.
    if os.environ.get("LLM_USAGE_INCLUDE", "").lower() in {"1", "true", "yes"}:
        body["usage"] = {"include": True}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    if temperature is not None:
        body["temperature"] = temperature
    started = time.perf_counter()
    data = post_with_retry(body)
    ledger.add(tag, model, data.get("usage") or {}, time.perf_counter() - started)
    return data["choices"][0]["message"]


def normalize(text):
    text = re.sub(r"[^\w\s]", " ", str(text).lower().replace(",", ""))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


# Месяцы EN/RU → число, чтобы FINAL "15 March" и "March 15" / "15 марта" совпадали с эталоном.
_MONTHS = {
    "january": "01", "jan": "01", "января": "01", "январь": "01",
    "february": "02", "feb": "02", "февраля": "02", "февраль": "02",
    "march": "03", "mar": "03", "марта": "03", "март": "03",
    "april": "04", "apr": "04", "апреля": "04", "апрель": "04",
    "may": "05", "мая": "05", "май": "05",
    "june": "06", "jun": "06", "июня": "06", "июнь": "06",
    "july": "07", "jul": "07", "июля": "07", "июль": "07",
    "august": "08", "aug": "08", "августа": "08", "август": "08",
    "september": "09", "sep": "09", "сентября": "09", "сентябрь": "09",
    "october": "10", "oct": "10", "октября": "10", "октябрь": "10",
    "november": "11", "nov": "11", "ноября": "11", "ноябрь": "11",
    "december": "12", "dec": "12", "декабря": "12", "декабрь": "12",
}


def _date_tokens(text: str) -> set[str]:
    """Набор нормализованных дат вида YYYY-MM-DD / MM-DD / day-month из текста."""
    t = str(text).lower().replace(",", " ")
    out = set()
    # 15 March / March 15 / 15 марта
    for m in re.finditer(
        r"\b(\d{1,2})\s+(" + "|".join(_MONTHS) + r")(?:\s+(\d{4}))?\b", t
    ):
        day, mon, year = m.group(1), _MONTHS[m.group(2)], m.group(3)
        out.add(f"{int(day):02d}-{mon}")
        if year:
            out.add(f"{year}-{mon}-{int(day):02d}")
    for m in re.finditer(
        r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2})(?:\s+(\d{4}))?\b", t
    ):
        mon, day, year = _MONTHS[m.group(1)], m.group(2), m.group(3)
        out.add(f"{int(day):02d}-{mon}")
        if year:
            out.add(f"{year}-{mon}-{int(day):02d}")
    # ISO / dotted
    for m in re.finditer(r"\b(\d{4})[-./](\d{1,2})[-./](\d{1,2})\b", t):
        y, mo, d = m.group(1), int(m.group(2)), int(m.group(3))
        out.add(f"{y}-{mo:02d}-{d:02d}")
        out.add(f"{d:02d}-{mo:02d}")
    return out


def is_correct(task, answer):
    """Эталон содержится в ответе после normalize; для дат — доп. сопоставление форматов.

    Изменение относительно семинара: если normalize-подстрока не сработала, и эталон
    похож на дату, сравниваем нормализованные day-month / YYYY-MM-DD токены.
    Числа без единиц (78 vs 78 человек) по-прежнему ловятся через normalize-подстроку.
    """
    gold, pred = str(task["answer"]), str(answer)
    if normalize(gold) and normalize(gold) in normalize(pred):
        return True
    g_dates, p_dates = _date_tokens(gold), _date_tokens(pred)
    if g_dates and p_dates and (g_dates & p_dates):
        return True
    return False


def load_tasks(path):
    path = Path(path)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


@dataclass
class Run:
    question: str
    answer: str
    steps: int
    messages: list
    cost: float = 0.0
    seconds: float = 0.0


def looped(seen, calls):
    keys = [(c["function"]["name"], c["function"]["arguments"]) for c in calls]
    repeated = any(k in seen for k in keys)
    seen.update(keys)
    return repeated


def finish(model, messages, step):
    del messages[-1]
    messages.append({
        "role": "user",
        "content": "Инструменты больше недоступны. Ответь по тому, что уже известно, последней строкой FINAL: <ответ>.",
    })
    msg = chat(messages, model, tag="agent")
    messages.append(msg)
    return msg.get("content") or "", step + 1


def run_tool(call, tools):
    name = call["function"]["name"]
    try:
        spec = tools[name]
        args = spec["args"].model_validate_json(call["function"]["arguments"])
        result = spec["fn"](**args.model_dump())
    except Exception as e:
        result = f"НЕ удалось вызвать инструмент {name}: {e}"
    return {"role": "tool", "tool_call_id": call["id"], "content": str(result)[:4000]}


def agent_loop(messages, model, tool_names, max_steps, tools):
    seen = set()
    schemas = [tools[n]["schema"] for n in tool_names] if tool_names else None
    for step in range(1, max_steps + 1):
        msg = chat(messages, model, tools=schemas, tag="agent")
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            return msg.get("content") or "", step
        if looped(seen, calls) or step == max_steps:
            return finish(model, messages, step)
        messages += [run_tool(c, tools) for c in calls]
    return "", max_steps


def agent(question, model, tool_names, max_steps=8, tools=None):
    from . import tools as tools_mod
    registry = tools if tools is not None else tools_mod.TOOLS
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    before, started = ledger.total, time.perf_counter()
    answer, steps = agent_loop(messages, model, tool_names, max_steps, registry)
    return Run(question, answer, steps, messages, ledger.total - before, time.perf_counter() - started)


def final_answer(text):
    m = re.search(r"FINAL:\s*(.+)", text or "", re.I)
    return m.group(1).strip() if m else (text or "").strip()


class Answer(BaseModel):
    reasoning: str = Field(description="ход решения в два-три предложения")
    final: str = Field(description="только итоговый ответ: число или короткая фраза")


class Confident(BaseModel):
    reasoning: str = Field(description="ход решения в два-три предложения")
    final: str = Field(description="только итоговый ответ")
    confidence: float = Field(description="честная уверенность в ответе от 0 до 1")


SCHEMA_PROMPT = (
    "Отвечай строго одним JSON-объектом по этой схеме, без текста вокруг, "
    "строки в одну линию:\n{schema}"
)


def json_from(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("в ответе нет JSON")
    return json.loads(m.group(0), strict=False)


def ask_structured(question, model, schema=Answer, attempts=3):
    messages = [
        {"role": "system", "content": SCHEMA_PROMPT.format(
            schema=json.dumps(schema.model_json_schema(), ensure_ascii=False))},
        {"role": "user", "content": question},
    ]
    for _ in range(attempts):
        msg = chat(messages, model, tag="struct")
        try:
            return schema.model_validate(json_from(msg.get("content") or ""))
        except (ValidationError, ValueError, TypeError) as e:
            messages += [msg, {"role": "user", "content": f"Ответ не прошёл проверку: {e}. Верни строгий JSON."}]
    raise ValueError("Модель не справилась")


MEMO = {}


def confident_answer(task, model):
    key = (task["id"], model)
    if key not in MEMO:
        before = ledger.total
        try:
            ans = ask_structured(task["question"], model, Confident)
            MEMO[key] = {
                "final": ans.final,
                "confidence": ans.confidence,
                "correct": is_correct(task, ans.final),
            }
        except Exception:
            MEMO[key] = {"final": "", "confidence": 0.0, "correct": False}
        MEMO[key]["cost"] = ledger.total - before
    return dict(MEMO[key])


def cascade(task, threshold):
    cheap = confident_answer(task, MODELS["cheap"])
    if cheap["confidence"] >= threshold:
        return {**cheap, "escalated": False}
    strong = confident_answer(task, MODELS["strong"])
    return {**strong, "cost": cheap["cost"] + strong["cost"], "escalated": True}
