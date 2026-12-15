@echo off
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set HF_HUB_DISABLE_PROGRESS_BARS=1
python -u a2.py prepare || exit /b 1
python -u -c "import subprocess,sys; jobs=[subprocess.Popen([sys.executable,'-u','a2.py',m],stdout=open('results/a2/'+m+'.log','a'),stderr=subprocess.STDOUT) for m in ['cpu','gpu']]; sys.exit(int(any([j.wait() for j in jobs])))"
