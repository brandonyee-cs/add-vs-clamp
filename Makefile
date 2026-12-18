PY ?= python
export PYTHONPATH := .

test:
	$(PY) tests/test_hooks.py

killtest:
	$(PY) experiments/01_killtest.py 200

cells:
	NTHREADS=6 $(PY) experiments/02_run_model.py --model qwen --concepts sentiment --n 200 --max-new 32
	NTHREADS=6 $(PY) experiments/02_run_model.py --model qwen --concepts formality sports --n-other 100 --max-new 24
	NTHREADS=4 $(PY) experiments/02_run_model.py --model gpt2m --concepts sentiment --n-other 200 --max-new 32
	NTHREADS=4 $(PY) experiments/02_run_model.py --model gpt2s --concepts sentiment --n-other 200 --max-new 32 --sae
	NTHREADS=4 $(PY) experiments/02_run_model.py --model gpt2m --concepts formality sports --n-other 100 --max-new 24

extra:
	$(PY) experiments/03_extra.py
	$(PY) experiments/05_sampling.py

paper:
	$(PY) -m analysis.cells
	$(PY) -m analysis.build_paper
	cd paper && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
