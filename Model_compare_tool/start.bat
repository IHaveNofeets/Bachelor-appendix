@echo off
cd /d "%~dp0"
echo Loading runs (about 20 s), the browser opens when ready...
python server.py
pause
