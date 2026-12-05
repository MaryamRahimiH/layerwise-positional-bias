# Main-paper analysis — working documentation

Run from the repository root. The main extraction script is retained unchanged from the standardized version. All file paths are relative and configurable. Input score arrays use the extraction naming convention in the root README. Existing historical files must be copied/renamed only after confirming their provenance. No private directory names or migration tables are included in this package.

## Installation

`pip install -r requirements.txt` and `python -m spacy download en_core_web_sm` (required only for linguistic analyses). Record the spaCy and language model versions; historical versions were not supplied. Analysis can run on CPU from trusted saved arrays; no language-model inference or GPU is required. Arrays contain word labels, so they use NumPy pickle serialization: only load trusted artifacts.

## Source configurations and expanded analyses

```bash
# Check the main 10-word narrative configuration (original four models).
python -m analysis.run --preset source-main --dry-run
python -m analysis.run --preset source-main --run-name main-narratives

# Active linguistic notebook configuration: 50 words, 3 models, 2 original narratives.
python -m analysis.run --preset source-linguistic-50 --run-name linguistic-50-source

# Extended analyses across all saved text datasets and lengths, both conditions.
python -m analysis.run --datasets all --window-words 10 50 100 200 --condition both --missing available --scope both --dry-run
python -m analysis.run --datasets all --window-words 10 50 100 200 --condition both --missing available --scope both --run-name expanded
```

These presets reflect supplied source cells, not a verified final-paper figure inventory. Llama 3 8B is the historical 10-word model; Llama 3.2 1B is a separate checkpoint for the newer experiments (also scheduled at 10 words in a supplied extraction script). The 8B loading protocol remains inferred. Both checkpoints are separate identities; they are never merged. All seven checkpoints can be selected at any window length. Availability is determined by actual standardized score files, not assumed from code. The `all` dataset selector discovers saved standardized files, including additional text datasets. The predefined nine dataset IDs can also be selected individually. `--models` and `--analysis` select subsets. `--scores-dir` and `--output-dir` allow portable path overrides.

Default `--missing error` prevents silent omissions. Explicit `--missing available` drops models with no files for that requested length and uses only text conditions shared by remaining models for pooled analysis. Per-text analysis uses models available for each text. If there is no common set, pooled analysis is skipped and recorded. For invariance, at least two shared text conditions are needed. Use selected subsets if sparse coverage prevents a pooled comparison. Linguistic tests exclude scrambled conditions (explicit design decision); they retain original texts only. Comparisons across context lengths are separate panels/files, not pooled across lengths. `coverage.json` lists requested and actual model/text/length selections; `run-metadata.json` records each group's settings and missing score fractions. Missing combinations are never imputed.

## Metrics

- Positional profiles: mean and population standard deviation across words per layer and position. The figure reverses the stored recent-first order to chronological context order. A CSV retains both position conventions.
- Context invariance: pairwise Pearson correlation averaged across all distinct story/condition pairs; between-story sample variance divided by between plus mean within-story sample variance (epsilon 1e-8), averaged across positions. Texts are weighted equally in story-template aggregation; the variance measure is the supplied descriptive ratio, not a fitted variance-components model.
- Primacy and recency: earliest/latest 20% of word positions (floor, minimum 1), divided by total profile mass, epsilon 1e-10. Ratio, early/middle/late layer groups and peak layers are exported. Equal weighting across text profiles.
- Linguistic categories: POS of isolated transcript words from spaCy, first non-punctuation token; categories exactly as supplied. Pool word rows across texts (not equal text weighting). Compute differences between group-average positional profiles, not average per-word fractions. Randomly permute labels while preserving pooled group sizes; 1,000 permutations by default, two-sided absolute differences, original p-value floor 1/N, BH FDR separately for primacy and recency within each model. A fixed seed (42) is new, so exact historical random p-values cannot be reproduced without the original random state. Tests do not account for word dependence or story-level confounds; additional tests across expanded windows/datasets are exploratory and not globally FDR-corrected. Isolated-word POS can be ambiguous. These are inherited methodological limitations. Consensus means nearest-layer FDR significance and expected sign in every included checkpoint; interpolation is only for visualization. The mean and SD weight each included checkpoint equally, not each family.

## Boundary and plotting decisions

Source notebooks used `[9:-9]` even for 50 words. `--trim legacy-nine` reproduces that slice; both source presets default to it. Extended analyses default to `--trim full-context`: rows W-1 through N-W-1 inclusive, excluding boundary rows not observed at every position when extraction reserves a following word. This is a deliberate change, not numerical equivalence to the paper; interior skipped windows may still produce NaN, handled as in the source. For a 10-word run, the original slice includes one additional incomplete right-edge row. For 50 words, many boundary rows are incomplete under the old slice. Compare both policies on real scores before changing manuscript results.

All plots use relative depth `(layer-1)/(L-1)` to align first and last layers. The original cross-story and primacy/recency plots used `layer/L`; the linguistic plots already used the new convention. Original model colors are retained approximately; the new models have distinct colors. Figures are reorganized for expanded selections, with adaptive axes; `--legacy-axes` restores the original clipping/limits approximately, not the exact pixel layout. Additional variance and ratio plots expose metrics previously computed but not shown. For 100/200-word contexts, lines replace individual markers in the positional profiles.

## Validation and outputs

`python -m pytest -q` runs offline tests. Synthetic arrays and mocked POS tags exercise the full plotting workflow; these are not empirical results. Actual score arrays and the historical spaCy model/version were not supplied. No scientific output or significance has been verified with real data. The separate lost-in-the-middle and additional-model rebuttal quantifications have not yet been incorporated.

Outputs: per-run directories with window-length/analysis/group subdirectories; PDF figures, per-layer CSV metrics, category counts, layer-group summaries, peak layers and JSON coverage/metadata. Runs never overwrite existing directories. Keep only relevant figures and permitted data for release. The root README is intentionally provisional.
