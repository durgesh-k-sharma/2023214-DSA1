CSE558 assignment: Johnson-Lindenstrauss projections
Roll number: 2023214 (individual submission)

Files

report.pdf contains the report, tables, and figures.
common.py contains shared data and sketching functions.
q1.py runs the k-means experiments.
q2.py runs the linear regression experiments.
verify_checks.py checks the numerical building blocks.
make_macros.py writes results/numbers.tex from the experiment results.
seed_cache.py optionally fills scikit-learn's cache from the supplied data file.
q1.ipynb and q2.ipynb run the experiments and display their outputs.
results/ contains JSON results, figures, and LaTeX tables.

Setup

Install Python 3.10 or newer and uv. From the repository directory, install the project dependencies with:

    uv sync

Data

The scripts first try to load KDD Cup 1999 through scikit-learn. This needs an internet connection the first time. If that fails, place kddcup_data_10_percent.gz in the repository directory and the scripts will use it instead.

Run

Run each experiment and its checks with:

    uv run python q1.py
    uv run python q2.py
    uv run python verify_checks.py

The experiments write JSON results, figures, and LaTeX tables under results/. After both experiments finish, update the report macros with:

    uv run python make_macros.py

Compile report.tex with latexmk so that cross-references resolve:

    latexmk -pdf report.tex

To open the notebooks, install their optional dependencies and start Jupyter:

    uv sync --extra notebooks
    uv run --extra notebooks jupyter notebook
