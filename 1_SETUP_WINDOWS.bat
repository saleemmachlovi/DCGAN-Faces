@echo off
title DCGAN Faces - setup
cd /d "%~dp0"
echo.
echo  Setting up the project. You only do this once per laptop.
echo  It needs the internet and downloads about 300 MB.
echo.

set "PY="
py -3.12 --version >nul 2>&1 && set "PY=py -3.12"
if not defined PY py -3 --version >nul 2>&1 && set "PY=py -3"
if not defined PY python --version >nul 2>&1 && set "PY=python"
if not defined PY (
    echo  Python was not found on this laptop.
    echo  Install Python 3.12 from python.org, tick "Add python.exe to PATH",
    echo  then open this file again.
    pause
    exit /b 1
)
echo  Using:
%PY% --version

if not exist ".venv-win\Scripts\python.exe" %PY% -m venv .venv-win
if errorlevel 1 goto failed
".venv-win\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv-win\Scripts\python.exe" model.py
if errorlevel 1 goto failed

echo.
echo  READY. Now open 2_RUN_WINDOWS.bat
pause
exit /b 0

:failed
echo.
echo  Something went wrong. Read the last lines above,
echo  then look at the "If something goes wrong" page in the guide.
pause
exit /b 1
