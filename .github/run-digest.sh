#!/usr/bin/env bash
set -eu
if [[ -n "${START_DATE:-}${END_DATE:-}" ]]; then
  exec uv run --frozen main.py --resume
fi
if [[ -n "${STATE_KEY:-}${AUTO_START_DATE:-}" ]]; then
  exec uv run --frozen main.py --daily
fi
# Existing forks with no replay configuration keep their original RSS schedule.
unset DELIVERY_TOKEN STATE_KEY
exec uv run main.py
