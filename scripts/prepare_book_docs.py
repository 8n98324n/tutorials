#!/usr/bin/env python3
"""Prepare clean MkDocs Material i18n source tree (book_src/) from tutorial_1/ without duplicating tracked files."""
import os
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T1 = os.path.join(ROOT, "tutorial_1")
BOOK_SRC = os.path.join(ROOT, "book_src")

if os.path.exists(BOOK_SRC):
    shutil.rmtree(BOOK_SRC)
os.makedirs(BOOK_SRC, exist_ok=True)

# 1. Copy shared figures and assets into book_src/
for folder in ("psychai_outputs", "assets"):
    src = os.path.join(T1, folder)
    if os.path.isdir(src):
        shutil.copytree(src, os.path.join(BOOK_SRC, folder))

# 2. Prepare trilingual homepage (index.md, index.zh-TW.md, index.zh-CN.md)
HOME_MAP = [
    ("README.md", "index.md", "en"),
    ("README.zh-TW.md", "index.zh-TW.md", "zh-TW"),
    ("README.zh-CN.md", "index.zh-CN.md", "zh-CN"),
]

for src_fn, dst_fn, lang in HOME_MAP:
    txt = open(os.path.join(T1, src_fn), encoding="utf-8").read()
    # Strip GitHub-specific language switcher div (MkDocs Material has native top-right switcher)
    txt = re.sub(r'<div align="right">.*?</div>\s*\n+', "", txt)
    txt = re.sub(r'<div align="center">[\s\S]*?</div>\s*\n+---\s*\n+', "", txt)
    # Rewrite relative links to point to book chapters or GitHub raw scripts
    txt = txt.replace("./assets/", "assets/")
    txt = txt.replace("./psychai_outputs/", "psychai_outputs/")
    # Add clean H1 title at top for MkDocs
    h1 = {
        "en": "# PsychAI Scientist: Complete User Manual & Multimodal Worked Example\n\n",
        "zh-TW": "# PsychAI Scientist 完整使用手冊與多模態實戰範例\n\n",
        "zh-CN": "# PsychAI Scientist 完整使用手册与多模态实战范例\n\n",
    }[lang]
    # Add quick-start chapter links
    start_btn = {
        "en": "\n\n[Start Reading: Chapter 1 →](ch01.md){ .md-button .md-button--primary }  [Jump to Case Study: Chapter 11 →](ch11.md){ .md-button }\n",
        "zh-TW": "\n\n[開始閱讀：第 1 章 →](ch01.md){ .md-button .md-button--primary }  [直達實戰案例：第 11 章 →](ch11.md){ .md-button }\n",
        "zh-CN": "\n\n[开始阅读：第 1 章 →](ch01.md){ .md-button .md-button--primary }  [直达实战案例：第 11 章 →](ch11.md){ .md-button }\n",
    }[lang]
    open(os.path.join(BOOK_SRC, dst_fn), "w", encoding="utf-8").write(h1 + start_btn + "\n" + txt.strip() + "\n")

# 3. Copy & normalize all 15 chapters for en, zh-TW, zh-CN into uniform ch01..ch15 filenames
LANG_SUFFIX = {
    "en": "",
    "zh-TW": ".zh-TW",
    "zh-CN": ".zh-CN",
}

for lang, suffix in LANG_SUFFIX.items():
    ch_dir = os.path.join(T1, "docs", lang, "manual_chapters")
    files = sorted(f for f in os.listdir(ch_dir) if f.endswith(".md") and not f.startswith("00_"))
    assert len(files) == 15, f"Expected 15 chapters for {lang}, found {len(files)}"
    for fn in files:
        num = int(fn[:2])
        raw = open(os.path.join(ch_dir, fn), encoding="utf-8").read()
        # Strip GitHub Markdown breadcrumb & footer nav (MkDocs Material renders native prev/next & sidebar)
        raw = re.sub(r"^> \*\*(?:所属篇目|所屬篇目|Part [I|V]+).*?\n+", "", raw).strip()
        raw = re.sub(r"\n+---\n+\[←[^\n]*\s*$", "", raw).strip()
        raw = re.sub(r"\n+---\n+\[(?:返回总目录|返回總目錄|Table of Contents)\][^\n]*\s*$", "", raw).strip()
        # Normalize image paths to book_src root: psychai_outputs/...
        raw = re.sub(r"\((?:\.\./)*psychai_outputs/", "(psychai_outputs/", raw)
        out_fn = f"ch{num:02d}{suffix}.md"
        open(os.path.join(BOOK_SRC, out_fn), "w", encoding="utf-8").write(raw + "\n")

print(f"[OK] Prepared book_src/ with 3 homepages + 45 chapter files (15 x 3 languages) + shared figures")
