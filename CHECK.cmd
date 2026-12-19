@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Missing .venv\Scripts\python.exe. See README.md in the project folder.
    goto failed
)
".venv\Scripts\python.exe" -X utf8 -u "src\self_check.py"
if errorlevel 1 goto failed
if /i not "%~1"=="--no-open" start "" "check\report.html"
popd
exit /b 0

:failed
echo CHECK FAILED. See the message above.
if /i not "%~1"=="--no-open" pause
popd
exit /b 1
