@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_CMD=python"

where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found on PATH.
  echo Install Python 3.10 or newer, reopen this window, and try again.
  pause
  exit /b 1
)

"%PYTHON_CMD%" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 (
  echo Python 3.10 or newer is required.
  pause
  exit /b 1
)

where node >nul 2>nul
if errorlevel 1 (
  echo Node.js was not found on PATH.
  echo Install Node.js, reopen this window, and try again.
  pause
  exit /b 1
)

where npm >nul 2>nul
if errorlevel 1 (
  echo Node.js and npm were not found on PATH.
  echo Install Node.js, reopen this window, and try again.
  pause
  exit /b 1
)

echo Installing backend dependencies...
"%PYTHON_CMD%" -m pip install -r "backend\requirements.txt"
if errorlevel 1 goto python_setup_failed

echo Installing frontend dependencies...
call npm.cmd --prefix frontend install
if errorlevel 1 goto frontend_setup_failed

start "Cyber Attack Reconstruction API" cmd /k ""%PYTHON_CMD%" -m uvicorn backend.api:app --host 127.0.0.1 --port 8000"
start "Cyber Attack Reconstruction Frontend" cmd /k "npm.cmd --prefix frontend run dev"
timeout /t 3 /nobreak >nul
if /i not "%~1"=="/no-browser" start "" "http://127.0.0.1:5173"

echo Robust Cyber Attack Sequence Reconstruction is starting. Keep both server windows open while using the app.
echo If Windows blocks the PyTorch DLL, V4 methods are unavailable; statistical methods can still run.
exit /b 0

:python_setup_failed
echo Backend dependency installation failed.
echo Check Python, network access, and the installation error above.
pause
exit /b 1

:frontend_setup_failed
echo Frontend dependency installation failed.
echo Check Node.js, npm, network access, and the installation error above.
pause
exit /b 1
