@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [Tutorial 2] Importing Psych-SSL V4 project into PsychAI RA...
python import_into_psychai.py %*
if errorlevel 1 (
    py -3 import_into_psychai.py %*
)
pause
