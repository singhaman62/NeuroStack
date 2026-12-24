#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python build_native.py --test
python -m unittest discover -s tests -v
echo "Setup complete. Activate .venv and run python -m neurostack"
