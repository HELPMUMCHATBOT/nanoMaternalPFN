.PHONY: install test prior train edge lint format results figures
install:
	python -m pip install -e '.[dev,edge]'
test:
	pytest -q
prior:
	python experiments/runners/02_generate_prior_and_pretrain.py --tables 100 --steps 0
train:
	python -m nanomaternalpfn.train --steps 100
edge:
	python experiments/runners/04_run_edgebench_profiler.py
lint:
	ruff check .
	ruff format --check .
format:
	ruff format .
results:
	python results/scripts/build_results.py
figures:
	python results/scripts/publication_figures.py
