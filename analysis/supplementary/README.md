# Supplementary analyses

How does positional bias change as the context grows? How similar are positional importance profiles across language models?

This module extends the main analysis framework to investigate the effects of context length, linguistic categories, and model architecture on positional bias.

The analyses operate on saved word-level conductance scores and require no additional language-model inference. Context lengths and positional distances are measured in words rather than model tokens.

## Getting started

Run the following commands from the repository root. Install the dependencies and, for linguistic analyses, the spaCy English language model:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Input scores are stored in `results/conductance/` as standardized NumPy arrays. Only load trusted score files, as object arrays require pickle deserialization.

## Example experiments

### Context length

Compare positional importance across 10-, 50-, 100-, and 200-word contexts:

```bash
python -m analysis.supplementary.run --analysis context-length --preset rebuttal --run-name context-length
```

This preset selects GPT-2 and three text conditions: Pieman, ShapesSocial, and scrambled Pieman.

### Model similarity

Compare positional importance profiles across six model checkpoints:

```bash
python -m analysis.supplementary.run --analysis model-similarity --preset rebuttal --run-name model-similarity
```

This preset selects GPT-2, GPT-Neo 2.7B, Phi-2, Llama 3 8B, Qwen3 0.6B Base, and Gemma 3 270M at a context length of 10 words.

## Customize the experiments

The framework supports additional models, datasets, and context lengths through configurable command-line options.

```bash
python -m analysis.supplementary.run --analysis context-length --datasets all --condition both --window-words 10 50 100 200 --missing available --run-name expanded-context --figures

python -m analysis.supplementary.run --analysis model-similarity --datasets all --condition both --window-words 10 50 100 200 --missing available --run-name expanded-models
```

| Option | Description |
| --- | --- |
| `--models` | Select model checkpoints. |
| `--datasets` | Select datasets; `all` discovers datasets from available score files. |
| `--window-words` | Select context lengths in words. |
| `--condition` | Select text conditions. |
| `--missing` | Require all selected files (`error`, default) or analyze available combinations (`available`). |
| `--skip-pos` | Use all eligible words for descriptive context-length analyses and skip linguistic tests. |
| `--figures` | Generate optional context-length and linguistic summary figures. |
| `--dry-run` | Preview the requested experiment configuration. |
| `--run-name` | Name the output directory for the experiment. |

Context-length comparisons require scores at every selected length for a given model and text. Model comparisons use available per-text cohorts and common-text cohorts for pooled summaries. Use a fixed cohort for controlled comparisons across conditions.

## Available analyses

| Analysis | Measurements |
| --- | --- |
| Context-length effects | Relative importance across five positional bands, middle suppression, primacy and recency ratios, and profile geometry. |
| Cross-text consistency | Pearson correlations between positional profiles, on raw and log-transformed scores. |
| Linguistic categories | Content/function word differences across lengths and layers, permutation tests, effect sizes, and cross-model trajectory agreement. |
| Model similarity | Profile correlations, total variation (TV) distances, and similarity across relative model depth. |

### Analysis conventions

- **Word alignment:** Context-length comparisons use matched word occurrences. Expanded comparisons select complete boundaries and jointly finite rows; model comparisons use joint finite-row selection. The `rebuttal` presets use their designated boundary selections (maximum-window leading trim and nine-row trailing trim for context length; nine rows at both ends for model similarity). Exact alignment is required for matched comparisons.
- **Positional bands:** The five-band statistics use floor/ceiling position boundaries, which may overlap for short contexts. Linguistic analyses include relative 20% bands, fixed two-word bands, and data-dependent bands. Included position indices are exported. Band statistics describe attribution profiles, rather than task performance on lost-in-the-middle benchmarks.
- **Linguistic analysis:** POS tags are obtained from isolated words using spaCy. Context-length analyses use recognized POS categories by default. Pooled label-permutation tests (1,000 permutations by default) assume exchangeability; FDR correction is applied within the specified model/metric groups, not globally across all expanded analyses. Data-dependent bands and heuristic profile diagnostics are descriptive.
- **Model comparison:** Profiles are normalized and interpolated to 101 relative-depth points. Summary metrics include full-profile and non-recent TV distances, depth-specific similarities, and reference-group comparisons. Llama 3 8B and Llama 3.2 1B are treated as distinct checkpoints.
- **Coverage:** Missing combinations are not imputed. Inspect `coverage.json` and the cohort columns to identify the model, text, and length combinations included in each comparison.

## Outputs

Each run writes its results to `results/supplementary/<run-name>/`, including:

- CSV tables of positional, linguistic, and model-similarity measurements.
- `coverage.json` describing the analyzed combinations.
- Optional summary figures for context-length analyses.

Layer indices are one-based, with `layer=0` representing the layer-averaged profile in context band and geometry tables. Relative depth ranges from 0 (first layer) to 1 (last layer). Per-text and pooled summaries are reported separately. Existing run directories are not overwritten.

For attribution extraction and the main analyses, see the [project README](../../README.md) and [analysis guide](../README.md).
