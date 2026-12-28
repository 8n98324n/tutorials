#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "[Tutorial 2] Importing Psych-SSL V4 project into PsychAI RA..."
python3 import_into_psychai.py "$@"
