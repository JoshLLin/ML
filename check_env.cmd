@echo off
setlocal
pushd "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -X utf8 check_env.py %*
    goto finish
)
python -c "import sys; sys.exit(sys.version_info[:2] not in ((3, 11), (3, 12)))" >nul 2>&1
if not errorlevel 1 (
    python -X utf8 check_env.py %*
    goto finish
)
for %%V in (3.12 3.11) do (
    py -%%V -V >nul 2>&1
    if not errorlevel 1 (
        py -%%V -X utf8 check_env.py %*
        goto finish
    )
)
echo Python 3.12 or 3.11 is required. Install Python and try again.
set "result=1"
goto done
:finish
set "result=%errorlevel%"
:done
popd
if not defined ML_NO_PAUSE pause
exit /b %result%
