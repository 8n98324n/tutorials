@echo off
chcp 65001 >nul
echo ============================================================
echo   PsychAI Studio — Multimodal Example 1 One-Click Downloader
echo ============================================================
python "%~dp0download_data.py" %*
pause
