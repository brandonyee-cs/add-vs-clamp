#!/bin/bash
cd ~/resume-projects/add-vs-clamp
export PYTHONPATH=. NTHREADS=6
PY=~/resume-projects/.venv/bin/python
$PY -u experiments/02_run_model.py --model qwen --concepts sentiment --n 200 --max-new 32 > results/run_qwen_sent.log 2>&1
$PY -u experiments/02_run_model.py --model qwen --concepts formality sports --n-other 100 --max-new 24 > results/run_qwen_other.log 2>&1
echo CHAIN_DONE > results/run_qwen_chain.done
