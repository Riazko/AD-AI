@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Missing .venv\Scripts\python.exe. See README.md in the project folder.
    goto failed
)
".venv\Scripts\python.exe" -B -X utf8 -u "src\control_run.py" %*
if errorlevel 1 goto failed
popd
exit /b 0

:failed
echo No verified result. Read the message above.
if /i not "%~1"=="--no-open" pause
popd
exit /b 1
