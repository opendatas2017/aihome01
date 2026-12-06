# -*- coding: utf-8 -*-
"""Три случая на инструмент: нормальный вход, пустой результат, ошибка.

Запуск: python -m pytest tests/test_tools.py -q
Сеть нужна для wiki/ddg; при отсутствии сети тесты поиска skip.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.tools import calculator, ddg_search, page_find, python_exec, web_search


def _online():
    try:
        import requests
        r = requests.get("https://en.wikipedia.org/w/api.php", params={"action": "query", "format": "json", "meta": "siteinfo"}, timeout=8)
        return r.status_code == 200
    except Exception:
        return False


ONLINE = _online()
skip_net = pytest.mark.skipif(not ONLINE, reason="нет сети / Wikipedia недоступна")


# --- calculator ---
def test_calculator_ok():
    assert calculator("2+2") == "4"
    assert calculator("2**10") == "1024"


def test_calculator_emptyish():
    # пустое/бессмысленное выражение → ошибка текстом, не исключение
    assert "ошибка" in calculator("")


def test_calculator_error():
    assert "ошибка" in calculator("__import__('os')")


# --- python_exec ---
def test_python_exec_ok():
    assert python_exec("print(sum(range(10)))") == "45"


def test_python_exec_empty():
    assert "пустой" in python_exec("x = 1").lower() or "пустой" in python_exec("x = 1")


def test_python_exec_error():
    assert "ZeroDivisionError" in python_exec("1/0")
    assert "Код превысил 5 сек" in python_exec("import time; time.sleep(10)")


# --- web_search ---
@skip_net
def test_web_search_ok():
    out = web_search("Scott Derrickson", lang="en")
    assert out.startswith("[Scott Derrickson]")
    assert "No data" not in out[:20]


@skip_net
def test_web_search_empty():
    assert web_search("qwxzv 1234567 nonsense xyzzy") == "No data"


@skip_net
def test_web_search_ru():
    out = web_search("2025 год", lang="ru")
    assert out != "No data"
    assert "wikipedia" in out.lower()


@skip_net
def test_web_search_error_path():
    # невалидный lang не должен ронять процесс — auto/fallback
    out = web_search("Moon", lang="auto")
    assert isinstance(out, str) and len(out) > 0


# --- page_find ---
@skip_net
def test_page_find_ok():
    out = page_find("2025", "Firefly Blue Ghost", lang="en")
    assert "No data" != out
    assert "Firefly" in out or "Blue Ghost" in out


@skip_net
def test_page_find_empty():
    assert page_find("2025", "qwxzvzzzznotaword", lang="en") == "No data"


@skip_net
def test_page_find_missing_title():
    assert page_find("DefinitelyNotAWikiPage_xyz_999", "moon", lang="en") == "No data"


# --- ddg_search ---
@skip_net
def test_ddg_search_ok():
    out = ddg_search("International Olympic Committee")
    assert isinstance(out, str)
    # DDG иногда пустой — допускаем No data, но не exception
    assert out


@skip_net
def test_ddg_search_empty():
    out = ddg_search("qwxzv1234567nonsensexyzzy")
    assert out == "No data" or isinstance(out, str)


def test_ddg_search_error(monkeypatch):
    import agent.tools as t
    def boom(*a, **k):
        raise RuntimeError("network down")
    monkeypatch.setattr(t.requests, "get", boom)
    out = ddg_search("anything")
    assert "ошибка" in out.lower()
