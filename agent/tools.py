# -*- coding: utf-8 -*-
"""Оптимизированные инструменты: calculator, python_exec, web_search, page_find, ddg_search."""
from __future__ import annotations

import ast
import operator
import os
import re
import subprocess
import sys
import time

import requests
from pydantic import BaseModel, Field

TOOLS = {}

WIKI_EN = "https://en.wikipedia.org/w/api.php"
WIKI_RU = "https://ru.wikipedia.org/w/api.php"
WIKI_HEADERS = {"User-Agent": "agents-course-homework01/1.0 (educational; contact: local)"}

# Простое кеширование для запросов к Википедии
_wiki_cache = {}


def register(fn, args_model, description):
    TOOLS[fn.__name__] = {
        "fn": fn,
        "args": args_model,
        "schema": {
            "type": "function",
            "function": {
                "name": fn.__name__,
                "description": description,
                "parameters": args_model.model_json_schema(),
            },
        },
    }


OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def evaluate(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](evaluate(node.left), evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](evaluate(node.operand))
    raise ValueError("допустимы только числа и арифметика")


class CalcArgs(BaseModel):
    expr: str = Field(description="арифметическое выражение, например 17*23+5")


def calculator(expr: str) -> str:
    try:
        val = evaluate(ast.parse(expr.replace(",", "."), mode="eval").body)
        return str(int(val)) if float(val).is_integer() else f"{val:.4f}".rstrip("0")
    except Exception as e:
        return f"ошибка вычисления: {e}"


class ExecArgs(BaseModel):
    code: str = Field(description="код на Python; результат надо напечатать через print")


def python_exec(code: str) -> str:
    try:
        r = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True, text=True, timeout=5,
        )
    except subprocess.TimeoutExpired:
        return "Код превысил 5 сек"
    out = (r.stdout + r.stderr).strip()
    return out[:5000] if out else "Код исполнился но результат пустой"


def wiki(params, endpoint=WIKI_EN, attempts=2):
    """Кешируемый запрос к Википедии с уменьшенными задержками."""
    cache_key = (endpoint, frozenset(params.items()))
    if cache_key in _wiki_cache:
        return _wiki_cache[cache_key]
    
    for attempt in range(attempts):
        try:
            # Таймаут уменьшен до 10 секунд для быстрого выявления проблем с сетью
            r = requests.get(
                endpoint, 
                params={**params, "format": "json"}, 
                headers=WIKI_HEADERS, 
                timeout=10
            )
            if r.status_code == 200 and "json" in r.headers.get("content-type", ""):
                result = r.json().get("query", {})
                _wiki_cache[cache_key] = result
                return result
        except requests.exceptions.RequestException:
            pass
        # Задержка между попытками сокращена до 0.5 сек
        time.sleep(0.5)
        
    raise RuntimeError(f"Википедия не ответила корректно после {attempts} попыток")


def _cyrillic_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if "а" <= c.lower() <= "я" or c.lower() == "ё") / len(letters)


def _pick_wiki(query: str, lang: str | None = None) -> str:
    if lang == "ru":
        return WIKI_RU
    if lang == "en":
        return WIKI_EN
    return WIKI_RU if _cyrillic_ratio(query) >= 0.3 else WIKI_EN


class SearchArgs(BaseModel):
    query: str = Field(description="короткий поисковый запрос: имя, название, событие, год")
    lang: str = Field(default="auto", description="язык вики: auto | en | ru")


def web_search(query: str, lang: str = "auto") -> str:
    """Поиск статьи в Википедии и возврат вступления (exintro)."""
    endpoint = _pick_wiki(query, None if lang == "auto" else lang)
    hits = wiki({"action": "query", "list": "search", "srsearch": query, "srlimit": 1}, endpoint).get("search", [])
    if not hits:
        other = WIKI_EN if endpoint == WIKI_RU else WIKI_RU
        hits = wiki({"action": "query", "list": "search", "srsearch": query, "srlimit": 1}, other).get("search", [])
        endpoint = other
        if not hits:
            return "No data"
            
    title = hits[0]["title"]
    pages = wiki({
        "action": "query", "prop": "extracts", "explaintext": 1, "exintro": 1, "titles": title,
    }, endpoint).get("pages", {})
    
    page_data = next(iter(pages.values())) if pages else {}
    text = " ".join(page_data.get("extract", "").split())
    host = "ru.wikipedia.org" if endpoint == WIKI_RU else "en.wikipedia.org"
    return f"[{title}] ({host}) {text[:5000]}"


class PageFindArgs(BaseModel):
    title: str = Field(description="точное название статьи Википедии, как вернул web_search")
    keywords: str = Field(description="ключевые слова через пробел или запятую; строки с любым из них вернутся")
    lang: str = Field(default="auto", description="язык вики: auto | en | ru")


def page_find(title: str, keywords: str, lang: str = "auto") -> str:
    """Читает полный текст статьи Википедии и возвращает только строки с keywords."""
    endpoint = _pick_wiki(title + " " + keywords, None if lang == "auto" else lang)
    pages = wiki({
        "action": "query", "prop": "extracts", "explaintext": 1, "titles": title,
    }, endpoint).get("pages", {})
    
    page = next(iter(pages.values())) if pages else {}
    if page.get("missing") is not None or not page.get("extract"):
        other = WIKI_EN if endpoint == WIKI_RU else WIKI_RU
        pages = wiki({
            "action": "query", "prop": "extracts", "explaintext": 1, "titles": title,
        }, other).get("pages", {})
        page = next(iter(pages.values())) if pages else {}
        endpoint = other
        
    extract = page.get("extract") or ""
    if not extract:
        return "No data"
        
    keys = [k.strip().lower() for k in re.split(r"[,;\s]+", keywords) if k.strip()]
    if not keys:
        return "No data"
        
    lines = []
    for raw in extract.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if any(k in low for k in keys):
            lines.append(line)
            
    if not lines:
        for sent in re.split(r"(?<=[.!?])\s+", extract):
            low = sent.lower()
            if any(k in low for k in keys):
                lines.append(sent.strip())
                
    if not lines:
        return "No data"
        
    host = "ru.wikipedia.org" if endpoint == WIKI_RU else "en.wikipedia.org"
    body = "\n".join(lines)[:6000]
    return f"[{title}] ({host})\n{body}"


class DdgArgs(BaseModel):
    query: str = Field(description="поисковый запрос для DuckDuckGo / новостей")


def ddg_search(query: str) -> str:
    """Быстрый поиск через DuckDuckGo (библиотека duckduckgo-search) + Tavily."""
    parts = []
    
    # 1. Предпочтительный быстрый метод (требует pip install duckduckgo-search)
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
            for r in results:
                parts.append(f"{r.get('title')}: {r.get('body')}")
            if parts:
                return "\n".join(parts)[:5000]
    except ImportError:
        pass  # Библиотека не установлена, используем фоллбэк
    except Exception as e:
        parts.append(f"ddgs library error: {e}")

    # 2. Фоллбэк на старый Instant Answer API (с уменьшенным таймаутом)
    try:
        r = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            headers={"User-Agent": WIKI_HEADERS["User-Agent"]},
            timeout=8,  # Уменьшено с 15 до 8 секунд
        )
        if r.status_code == 200:
            data = r.json()
            if data.get("AbstractText"):
                parts.append(f"Abstract: {data['AbstractText']}")
            if data.get("Answer"):
                parts.append(f"Answer: {data['Answer']}")
            for topic in (data.get("RelatedTopics") or [])[:3]:
                if isinstance(topic, dict) and topic.get("Text"):
                    parts.append(topic["Text"])
    except Exception as e:
        parts.append(f"ddg api error: {e}")

    # 3. Tavily (если задан ключ и предыдущие методы дали мало результатов)
    tavily_key = os.environ.get("TAVILY_API_KEY")
    if tavily_key and len(parts) < 2:
        try:
            tr = requests.post(
                "https://api.tavily.com/search",
                json={"api_key": tavily_key, "query": query, "max_results": 3, "search_depth": "basic"},
                timeout=10,  # Уменьшено с 20 до 10 секунд
            )
            if tr.status_code == 200:
                for hit in (tr.json().get("results") or [])[:3]:
                    parts.append(f"{hit.get('title')}: {hit.get('content')}")
        except Exception as e:
            parts.append(f"tavily error: {e}")

    if not parts:
        return "No data"
    return "\n".join(parts)[:5000]


register(calculator, CalcArgs, "Считает арифметическое выражение: числа, скобки, + - * / ** %")
register(python_exec, ExecArgs, "Выполняет код на Python в отдельном процессе и возвращает то, что он напечатал")
register(
    web_search, SearchArgs,
    "Ищет статью в Википедии (английская или русская) и возвращает вступление. "
    "Для фактов 2025–2026 после поиска почти всегда нужен page_find по найденному title.",
)
register(
    page_find, PageFindArgs,
    "Читает полный текст статьи Википедии по точному title и возвращает только строки с keywords.",
)
register(
    ddg_search, DdgArgs,
    "Дополнительный веб-поиск через DuckDuckGo (библиотека duckduckgo-search) и Tavily (если задан TAVILY_API_KEY).",
)

BEST_TOOLS = ["web_search", "page_find", "ddg_search", "calculator", "python_exec"]
SEARCH_ONLY = ["web_search"]
SEARCH_AND_READ = ["web_search", "page_find", "ddg_search"]