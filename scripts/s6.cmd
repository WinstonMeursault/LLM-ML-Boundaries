@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
call env.cmd || exit /b 1
set HF_HUB_DISABLE_PROGRESS_BARS=1
if not exist outputs\s6\pilot.csv exit /b 1
if not exist outputs\s6\cpu.csv exit /b 1
mkdir outputs\s6\gpu.lock 2>nul || exit /b 1
python -u -m src.s6 gpu >>outputs\s6\gpu.log 2>&1
set code=%errorlevel%
echo %code% >outputs\s6\gpu.exit
rmdir outputs\s6\gpu.lock
exit /b %code%
