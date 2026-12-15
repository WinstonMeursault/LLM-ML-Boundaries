@echo off
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set HF_HUB_DISABLE_PROGRESS_BARS=1
python -u -c "import data; data.prepare()" || exit /b 1
python -u -c "import subprocess,sys; jobs=[subprocess.Popen([sys.executable,'-u','-c','import '+m+'; '+m+'.formal()'],stdout=open('results/stages123/'+m+'.log','a'),stderr=subprocess.STDOUT) for m in ['ml','llm']]; sys.exit(max(j.wait() for j in jobs))"
