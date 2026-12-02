#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
python_bin="${PABP_PYTHON:-python3.11}"
if [[ ! -x .venv/bin/python ]]; then
  "$python_bin" -m venv .venv
fi

.venv/bin/python -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else "PABP setup expects Python 3.11")'
.venv/bin/python -m pip install -e .
.venv/bin/python -m pip install -r research/05_comparison/requirements.txt
