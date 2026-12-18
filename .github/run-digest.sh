#!/usr/bin/env bash
set -eu
if [[ "${REQUIRE_LEDGER:-}" == 1 && -z "${STATE_KEY:-}" ]]; then
  echo "Tracked job cannot fall back to untracked RSS" >&2
  exit 1
fi
if [[ -z "${START_DATE:-}${END_DATE:-}${STATE_KEY:-}${AUTO_START_DATE:-}" ]]; then
  unset DELIVERY_TOKEN STATE_KEY
  # A legacy source override may still use the root entry point.
  if [[ ! -f src/zotero_arxiv_daily/main.py && -f main.py ]]; then
    exec uv run main.py
  fi
elif [[ -z "${STATE_KEY:-}" ]]; then
  echo "Tracked delivery requires STATE_KEY" >&2
  exit 1
fi
if [[ -n "${CUSTOM_CONFIG:-}" ]]; then
  printf '%s\n' "$CUSTOM_CONFIG" > config/custom.yaml
fi
export DELIVERY_WORKFLOW=1
exec uv run --frozen src/zotero_arxiv_daily/main.py
