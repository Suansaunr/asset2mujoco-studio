@echo off
cd /d "%~dp0"
echo Starting Asset2MuJoCo Studio at http://127.0.0.1:8765 ...
start "" /b cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8765"
"%~dp0.venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8765
pause
