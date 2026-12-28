#!/usr/bin/env python3
"""One-Click Importer: Install Tutorial 2 (Psych-SSL V4) as a ready-to-open project in PsychAI RA.

Usage:
    python import_into_psychai.py
    python import_into_psychai.py --psychai-dir /path/to/PsychAI_Scientist
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Optional

PROJ_ID = "tutorial_2_psych_ssl"
TUTORIAL_DIR = Path(__file__).resolve().parent
SRC_JSON = TUTORIAL_DIR / "project_state_tutorial2_complete.json"
SRC_FIGS = TUTORIAL_DIR / "psychai_outputs" / "figures"
SRC_DATA = TUTORIAL_DIR / "data"


def _is_psychai_root(p: Path) -> bool:
    return p.is_dir() and (
        (p / "run_psychai_ra.py").exists()
        or (p / "profile.json").exists()
        or (p / "backend" / "server.py").exists()
        or ((p / "projects").is_dir() and (p / "ui_prototype").is_dir())
    )


def detect_psychai_dir(explicit: Optional[str] = None) -> Optional[Path]:
    candidates = []
    if explicit:
        ep = Path(explicit).expanduser().resolve()
        candidates.extend([ep, ep / "01_PsychAI_Tool"])
    env_p = os.environ.get("PSYCHAI_RA_HOME") or os.environ.get("PSYCHAI_HOME") or os.environ.get("PSYCHAI_DIR")
    if env_p:
        ep = Path(env_p).expanduser().resolve()
        candidates.extend([ep, ep / "01_PsychAI_Tool"])

    # Prioritize PsychAI Research Assistant (PsychAI_RA / psychai_ra) first
    for base in (
        TUTORIAL_DIR.parent,
        TUTORIAL_DIR.parent.parent,
        Path.home(),
        Path.home() / "Desktop",
        Path.home() / "Documents",
    ):
        for name in ("PsychAI_RA", "psychai_ra", "PsychAI_Research_Assistant", "01_PsychAI_Tool"):
            candidates.append(base / name)

    for c in candidates:
        try:
            if _is_psychai_root(c):
                return c.resolve()
        except Exception:
            continue
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Import Tutorial 2 into PsychAI RA as a standalone project.")
    parser.add_argument("--psychai-dir", type=str, default=None, help="Path to PsychAI RA / PsychAI Scientist root folder")
    args = parser.parse_args()

    if not SRC_JSON.exists():
        print(f"[ERROR] Missing {SRC_JSON}")
        return 1

    psychai_dir = detect_psychai_dir(args.psychai_dir)
    if psychai_dir is None:
        print("Could not auto-detect PsychAI RA folder.")
        user_in = input("Please enter your PsychAI RA folder path (containing backend/server.py): ").strip().strip('"').strip("'")
        if not user_in:
            print("Aborted.")
            return 1
        psychai_dir = detect_psychai_dir(user_in)
        if psychai_dir is None:
            print(f"[ERROR] '{user_in}' does not look like a PsychAI RA directory (missing backend/server.py).")
            return 1

    proj_dir = psychai_dir / "projects" / PROJ_ID
    dest_figs = proj_dir / "psychai_outputs" / "figures"
    dest_figs.mkdir(parents=True, exist_ok=True)

    # Copy all publication figures into the PsychAI project folder so /api/fs/image resolves out-of-the-box
    fig_count = 0
    if SRC_FIGS.exists():
        for f in sorted(SRC_FIGS.glob("*.png")):
            shutil.copy2(f, dest_figs / f.name)
            fig_count += 1

    # Load project JSON and bind localFolderPath + data paths to the user's actual local tutorial_2 directory
    state = json.loads(SRC_JSON.read_text(encoding="utf-8"))
    state["localFolderPath"] = str(TUTORIAL_DIR)
    for item in state.get("stage3", {}).get("uploadedItems", []):
        p_raw = str(item.get("path", ""))
        if p_raw.startswith("./data/"):
            item["path"] = str(SRC_DATA / p_raw[len("./data/"):])

    for spec_key in ("statsVariableSpec", "mlSpec", "llmSpec"):
        spec = state.get("stage4", {}).get(spec_key)
        if isinstance(spec, dict):
            tp = str(spec.get("tablePath", ""))
            if tp.startswith("./data/"):
                spec["tablePath"] = str(SRC_DATA / tp[len("./data/"):])

    dest_json = proj_dir / "project_state.json"
    dest_json.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 64)
    print("  [OK] Tutorial 2 imported into PsychAI Research Assistant!")
    print(f"  Project ID  : {PROJ_ID}")
    print(f"  Project Dir : {proj_dir}")
    print(f"  Data Folder : {SRC_DATA}")
    print(f"  Figures     : {fig_count} PNGs copied to {dest_figs}")
    print("  Next Step   : Launch PsychAI Research Assistant (PsychAI_RA.exe / python run_psychai_ra.py)")
    print("                Open http://127.0.0.1:8769/?profile=psychai_ra and select")
    print(f"                '{state.get('projectName')}' in the top project switcher!")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
