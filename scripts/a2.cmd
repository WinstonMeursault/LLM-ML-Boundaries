@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set HF_HUB_DISABLE_PROGRESS_BARS=1
python -u -m src.a2 prepare || exit /b 1
python -u -c "import subprocess,sys; jobs=[subprocess.Popen([sys.executable,'-u','-m','src.a2',m],stdout=open('outputs/a2/'+m+'.log','a'),stderr=subprocess.STDOUT) for m in ['cpu','gpu']]; sys.exit(int(any([j.wait() for j in jobs])))"
