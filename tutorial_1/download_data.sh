#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "============================================================"
echo "  PsychAI Studio — Multimodal Example 1 One-Click Downloader"
echo "============================================================"
python3 "${SCRIPT_DIR}/download_data.py" "$@"
