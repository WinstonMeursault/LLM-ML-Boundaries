@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set HF_HUB_DISABLE_PROGRESS_BARS=1
python -u -m src.extensions prepare || exit /b 1
python -u -c "import subprocess,sys; jobs=[subprocess.Popen([sys.executable,'-u','-m','src.extensions',m],stdout=open('results/extensions/'+m+'.log','a'),stderr=subprocess.STDOUT) for m in ['cpu','gpu']]; sys.exit(max(j.wait() for j in jobs))"
