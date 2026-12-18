#!/usr/bin/env bash
set -eu
# Only legacy (untracked) RSS may execute an alternate checkout. Comparing
# selected files cannot establish trust in imports, dependencies or .env.
if [[ "${MODE:-}" == rss && -n "${REPOSITORY:-}${REF:-}" ]]; then
  echo configured
else
  echo .
fi
