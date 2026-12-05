# Supplementary analyses

Rebuttal-era quantifications, separated from the main paper figures. The package contains code, not newly computed empirical results. All inputs are standardized full-layer, word-position `.npy` arrays in `results/conductance/`. Use only trusted local arrays: historical object arrays require pickle loading. All lengths and distances are measured in words, not model tokens.

## Original settings

```bash
python -m analysis.supplementary.run --analysis context-length --preset rebuttal --dry-run
python -m analysis.supplementary.run --analysis context-length --preset rebuttal --run-name rebuttal-context
python -m analysis.supplementary.run --analysis model-similarity --preset rebuttal --run-name rebuttal-models
```

The first preset uses GPT-2, 10/50/100/200 words, Pieman, ShapesSocial, and scrambled Pieman. The second uses the original four models (including Llama 3 8B), Qwen and Gemma, at 10 words on the same three conditions. Presets require all requested files; they do not assert that every file exists. The 1B and 8B Llama checkpoints are distinct. The context preset retains the historical matched-row leading max-window/trailing nine trim (which can leave incomplete trailing rows); it rejects unaligned word sequences rather than falling back to unmatched shuffled controls. The model preset retains nine-row trim and joint finite-row selection but restores the original commented-out exact word-alignment check. Final-layer concentration is a diagnostic rather than a mandatory model assumption.

## Expand to additional texts and models

```bash
python -m analysis.supplementary.run --analysis context-length --datasets all --condition both --window-words 10 50 100 200 --missing available --dry-run
python -m analysis.supplementary.run --analysis context-length --datasets all --condition both --window-words 10 50 100 200 --missing available --run-name expanded-context --figures
python -m analysis.supplementary.run --analysis model-similarity --datasets all --condition both --window-words 10 50 100 200 --missing available --run-name expanded-models
```

Specify `--models` to restrict a run; choose `--datasets` explicitly to include planned texts in the missing-file report (the value `all` discovers dataset IDs from existing saved results). `--missing error` is the default. A context-length comparison requires each selected length for the same model and text; select a shorter list of lengths to examine incomplete coverage. Expanded context analyses use shared word occurrences, complete boundaries and jointly finite rows at every length. Exact contiguous matches are required when word lists differ in length; unmatched order is not treated as matched data. Model comparisons use per-text available cohorts and a pooled common-text cohort per length. Cohorts may differ between texts/lengths; inspect `coverage.json` and cohort columns before comparing summary values. For a controlled all-text/all-model comparison explicitly select a complete cohort and use strict missing-file handling.

## Quantifications retained

- Fixed five-band relative importance, middle suppression, end/middle and start/middle ratios (per layer and averaged profile); original floor/ceil discretization retained, so adjacent bands can overlap for short windows. The actual included position indices are exported. These are attribution-profile statistics, not behavioral lost-in-the-middle performance.
- Descriptive trough, recency ramp, boundary and mass allocation; boundary-excluded depth trends and correlations with the shortest length. Heuristic thresholds are inherited (1.25 and 5), not confirmatory tests.
- Raw/log Pearson cross-text correlations, full and boundary-excluded, with valid-layer counts and minimum/median/mean. Undefined correlations remain missing.
- Content/function effect sizes across lengths, with 20% bands, fixed two-word bands and data-dependent bands, pooled label permutations (default 1000, seed 0), FDR within model/metric, null z scores, direction/significance consensus and pairwise Pearson/Spearman trajectory correlations. The original ad hoc trajectory permutation p-value is omitted: its null draws individual pair correlations rather than the same mean-pair statistic. No inference from that p-value is claimed. The commented-out region-specific POS test is not activated.
- Model similarity: normalize each layer profile, interpolate to 101 relative depths, Pearson and TV distances, early/middle/late TV, renormalized non-recent TV (undefined for negligible remaining mass), original-model variability, new-vs-original means, closest original model at each depth, and rebuttal replication scalar/layer summaries. The old/new baseline groups remain the original four and Qwen/Gemma. Llama 1B participates in general pairwise comparisons but does not replace the historical baseline.

The original context control filters to recognized POS categories even for descriptive profiles. This behavior is retained by default; `--skip-pos` changes the descriptive sample to all eligible words and skips linguistic tests. It is not an exact rebuttal reproduction. The spaCy model is required unless this flag is used. POS tagging is isolated-word tagging as in the source. Original pooled permutations assume exchangeability; the source context uses a p-value floor while model replication uses plus-one correction. Sampling implementation and tighter missingness handling can change numerical results; validate against historical tables. Statistical significance is exploratory for expanded analyses and not corrected across all texts/models/window choices. The data-dependent band definition is descriptive/sensitivity analysis, not a separately preregistered confirmatory test.

## Outputs

Each run writes new CSV files and `coverage.json` in `results/supplementary/<run-name>/`. `layer=0` in context band/geometry tables means the layer-averaged profile; other layer indices are one-based. All relative-depth axes align first/last layers to 0/1. Per-text and pooled scopes are distinguished. Optional `--figures` writes unique context-length summary and word-type-by-length plots; the earlier Qwen/Gemma replications of main paper figures are deliberately not duplicated. Existing run directories are not overwritten. No extraction or empirical score generation is performed by this module.
