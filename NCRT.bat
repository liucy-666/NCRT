@echo off
setlocal
pushd "%~dp0"

set "PYTHON_EXE="
if exist ".jailbreak\Scripts\python.exe" set "PYTHON_EXE=.jailbreak\Scripts\python.exe"
if not defined PYTHON_EXE if exist ".venv\Scripts\python.exe" set "PYTHON_EXE=.venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "venv\Scripts\python.exe" set "PYTHON_EXE=venv\Scripts\python.exe"
if not defined PYTHON_EXE set "PYTHON_EXE=python"

%PYTHON_EXE% -m ncrt %*
set "NCRT_EXIT=%ERRORLEVEL%"
popd
endlocal & exit /b %NCRT_EXIT%
