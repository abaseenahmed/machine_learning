# Handwritten Digits: PCA and t-SNE

A small, reproducible visualization project comparing linear PCA with
non-linear t-SNE on scikit-learn's built-in handwritten digit dataset. One
command generates a labeled, side-by-side plot and reports useful summary
metrics.

> **Dataset note:** This exercise uses scikit-learn's bundled `load_digits`
> dataset (1,797 grayscale images at 8×8 pixels). It is a convenient,
> MNIST-like dataset available offline; it is **not** the 28×28 MNIST dataset.

## What you'll see

- **PCA:** the first two principal components, with their combined explained
  variance shown in the chart.
- **t-SNE:** a 2D embedding fitted to features first reduced to at most 50
  principal components, with a fixed seed for repeatability.
- **Output:** a high-resolution comparison image at
  `reports/digit_embeddings.png`, plus the variance and t-SNE KL-divergence
  summary in the terminal.

## Run

From this project directory in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python visualize.py
```

Add `--show` to open the saved chart in a window, `--output PATH` to choose a
different image destination, `--perplexity 20` to tune t-SNE's neighborhood
size, or `--random-state 7` to choose a reproducible seed. Perplexity must be
positive and smaller than the number of samples.

## Tests

```powershell
python -m unittest discover -s tests -v
```

## Interpretation

PCA preserves directions of greatest global variance, so overlap between
digits is expected in two dimensions. t-SNE emphasizes local neighborhoods;
distances between separated groups and apparent group sizes should not be read
as measurements of global similarity or class separability. Both plots are
exploratory visualizations, not predictive models.
