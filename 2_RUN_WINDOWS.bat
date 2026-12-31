@echo off
title DCGAN Faces
cd /d "%~dp0"
set "PY=.venv-win\Scripts\python.exe"
if not exist "%PY%" (
    echo  Open 1_SETUP_WINDOWS.bat first.
    pause
    exit /b 1
)

:menu
cls
echo.
echo   DCGAN FACES
echo.
echo   1  Make 64 new faces
echo   2  Turn one face slowly into another
echo   3  Show how training works (a few minutes)
echo   4  Open the finished notebook
echo   5  Real or fake? Test the discriminator
echo   6  Close
echo.
set "CHOICE="
set /p "CHOICE=  Type a number and press Enter: "
if "%CHOICE%"=="1" "%PY%" generate.py --open
if "%CHOICE%"=="2" "%PY%" generate.py --morph --open
if "%CHOICE%"=="3" "%PY%" train.py --demo
if "%CHOICE%"=="3" start "" "results\demo\samples"
if "%CHOICE%"=="4" start "" "DCGAN_Faces.html"
if "%CHOICE%"=="5" start "Real or fake" "%PY%" app.py
if "%CHOICE%"=="6" exit /b 0
echo.
pause
goto menu
