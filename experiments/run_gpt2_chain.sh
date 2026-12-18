#!/bin/bash
cd ~/resume-projects/add-vs-clamp
export PYTHONPATH=. NTHREADS=4
PY=~/resume-projects/.venv/bin/python
$PY -u experiments/02_run_model.py --model gpt2m --concepts sentiment --n-other 200 --max-new 32 > results/run_gpt2m_sent.log 2>&1
$PY -u experiments/02_run_model.py --model gpt2s --concepts sentiment --n-other 200 --max-new 32 --sae > results/run_gpt2s_sae.log 2>&1
$PY -u experiments/02_run_model.py --model gpt2m --concepts formality sports --n-other 100 --max-new 24 > results/run_gpt2m_other.log 2>&1
echo DONE > results/run_gpt2_chain.done
