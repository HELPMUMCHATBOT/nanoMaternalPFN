.PHONY: install test prior train edge
install:
	python -m pip install -e '.[dev,edge]'
test:
	pytest -q
prior:
	python scripts/02_generate_prior_and_pretrain.py --tables 100 --steps 0
train:
	python -m nanomaternalpfn.train --steps 100
edge:
	python scripts/04_run_edgebench_profiler.py

.PHONY: lint format paper figures
lint:
	ruff check .
	ruff format --check .
format:
	ruff format .
figures:
	python paper/scripts/build_results.py --figures
paper:
	python paper/scripts/build_results.py
	cd paper && for f in neurips icml neurips_review; do latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build/$$f $$f.tex || exit 1; done
