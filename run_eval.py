#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Замер агента на data/fresh.jsonl. По умолчанию НЕ вызывает API."""
import argparse
from agent.evaluate import run_fresh_eval

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="реально вызвать модели (иначе только план)")
    ap.add_argument("--limit", type=int, default=None, help="ограничить число задач (для отладки)")
    ap.add_argument("--path", default="data/fresh.jsonl")
    args = ap.parse_args()
    run_fresh_eval(path=args.path, limit=args.limit, run=args.run)
