# Positional bias analysis

This module analyzes word-level layer conductance scores to investigate how language models rely on different input positions, how these preferences evolve across layers, and how they vary across texts and linguistic categories.

The analysis operates on saved attribution scores and can run on CPU without loading a language model.

## Getting started

Run the following commands from the repository root:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The spaCy language model is required only for linguistic analyses. Saved score files should follow the [extraction guide](../docs/extraction.md). Load only trusted score files, since the NumPy arrays contain serialized word labels.

## Running the analyses

Run the main short-context analysis:

```bash
python -m analysis.run --preset source-main --run-name main-narratives
```

Run the 50-word linguistic analysis:

```bash
python -m analysis.run --preset source-linguistic-50 --run-name linguistic-50
```

Explore multiple context lengths and available datasets:

```bash
python -m analysis.run --datasets all --window-words 10 50 100 200 --condition both --missing available --scope both --run-name expanded
```

Add `--dry-run` to preview the selected configurations before running an analysis. Use `python -m analysis.run --help` to see the available options.

## Analysis overview

| Analysis | Description |
| --- | --- |
| Positional profiles | Mean attribution and standard deviation across words at each input position and layer. |
| Context invariance | Similarity of positional profiles across texts and conditions, measured using Pearson correlation and a descriptive between-text variance ratio. |
| Primacy and recency | The fraction of attribution mass assigned to the earliest and latest 20% of context positions. |
| Linguistic categories | Differences in primacy and recency between content and function words across model depth, evaluated using permutation tests. |

The framework supports seven model checkpoints, multiple text datasets, and context windows of 10, 50, 100, and 200 words. Analyses use the score files available for the selected configurations; context lengths are analyzed separately.

## Analysis settings

| Option | Purpose |
| --- | --- |
| `--models` | Select model checkpoints. |
| `--datasets` | Select text datasets; `all` discovers available standardized score files. |
| `--window-words` | Select context lengths in words. |
| `--analysis` | Select specific analyses. |
| `--condition` | Select text conditions. |
| `--scope` | Select pooled and/or per-text analysis. |
| `--trim` | Select word-boundary handling. |
| `--missing` | Control how missing model/text combinations are handled. |
| `--scores-dir` | Specify the input score directory. |
| `--output-dir` | Specify the output directory. |

By default, `--missing error` requires the requested score files. With `--missing available`, analyses use available combinations. Pooled comparisons use shared text conditions across the included models, while per-text comparisons use the models available for each text. Missing combinations are not imputed. Context invariance requires at least two shared text conditions.

### Metric definitions

- **Positional profiles:** The mean and population standard deviation of word-level scores are calculated for each layer and position. Figures display positions in chronological order.
- **Context invariance:** Pairwise Pearson correlations are averaged across distinct text conditions. The descriptive variance ratio divides between-text sample variance by the sum of between-text variance and mean within-text sample variance (with a small numerical stabilizer), then averages across positions. Text profiles receive equal weight.
- **Primacy and recency:** The earliest and latest 20% of positions (rounded down, with at least one position) are each expressed as a fraction of the total profile mass. Text profiles receive equal weight.
- **Linguistic categories:** POS tags are obtained from individual transcript words using spaCy (first non-punctuation token). Original text conditions are used for this analysis. Content and function word observations are pooled across selected texts, and primacy/recency differences are calculated from group-average profiles. Two-sided permutation tests shuffle word-category labels while preserving group sizes (1,000 permutations by default, seed 42, minimum p-value 1/N for N permutations). Benjamini–Hochberg FDR correction is applied across layers separately for primacy and recency within each model. These are pooled word-level tests, not story-level or clustered tests. Cross-model consensus uses the expected direction and FDR significance at the nearest layer in each included checkpoint; interpolation is used for visualization only.

### Boundary handling and visualization

The `--trim` option provides two boundary-selection strategies:

- `legacy-nine`: selects word rows using `[9:-9]`, the setting used by both source presets.
- `full-context`: selects rows from index `W-1` through `N-W-1` inclusive, where `W` is the context length and `N` is the number of word rows. This is the default for expanded analyses.

Layer depth is normalized as `(layer - 1) / (L - 1)` to align the first and last layers across models with different numbers of layers. Figures include per-model profiles and cross-model comparisons. The `--legacy-axes` option provides axis settings closer to those of the original figures.

## Outputs

Each run creates a separate output directory containing PDF figures, CSV metrics, category counts, layer summaries, and JSON metadata describing the analysis settings and data coverage. Existing run directories are not overwritten.

## Tests and additional analyses

Run the offline tests with:

```bash
python -m pytest -q
```

The tests use synthetic scores and mocked POS tags to exercise the analysis workflow. To generate empirical figures, run the analyses on saved experimental scores.

For additional context-length and model comparisons, see [Supplementary analyses](supplementary/README.md).
