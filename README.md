# Layer-wise positional bias: research code (working draft)

Research-code draft for seven checkpoints across six model families. Six configurations are derived from the supplied scripts; Llama 3 8B support is provisional. This package contains extraction, main analysis, visualization and supplementary rebuttal analysis modules. The project documentation is preliminary; empirical results and the project webpage are not included. Real-model numerical equivalence remains to be verified.

## Installation

Use Python 3.10+ in an isolated environment. Install PyTorch appropriate for your CUDA environment, then run:

```bash
pip install -r requirements.txt
```

Transformers 4.56.1 was specified in the original Gemma script; other historical dependency versions are unknown. Record the actual environment and checkpoint revision when validating. Gated models may require accepted terms and Hugging Face authentication. Never commit access tokens.

## Model identifiers

| Identifier | Hugging Face checkpoint |
| --- | --- |
| `gpt-2` | `gpt2` |
| `gpt-neo-2.7b` | `EleutherAI/gpt-neo-2.7B` |
| `phi-2` | `microsoft/phi-2` |
| `llama-3.2-1b` | `meta-llama/Llama-3.2-1B` |
| `llama-3-8b` | `meta-llama/Meta-Llama-3-8B` (provisional) |
| `qwen-3-0.6b-base` | `Qwen/Qwen3-0.6B-Base` |
| `gemma-3-270m` | `google/gemma-3-270m` |

## Input datasets

Place word-level CSVs in `data/stimuli/`. The first column must contain one transcript word per row; do not change its values or ordering during renaming. CSVs are not included. Verify redistribution rights before publication.

| Dataset identifier | Input file |
| --- | --- |
| `pieman` | `pieman.csv` |
| `shapes-social` | `shapes-social.csv` |
| `slumlord-reach` | `slumlord-reach.csv` |
| `scidocs-01` | `scidocs-01.csv` |
| `scidocs-02` | `scidocs-02.csv` |
| `scidocs-03` | `scidocs-03.csv` |
| `wikipedia-anarchism` | `wikipedia-anarchism.csv` |
| `wikipedia-albedo` | `wikipedia-albedo.csv` |
| `wikipedia-alabama` | `wikipedia-alabama.csv` |

Custom identifiers may contain lowercase letters, numbers, hyphens and dots. SlumlordReach appeared only in a commented Qwen experiment. The dataset list is not a claim that every combination was evaluated.

## Usage

```bash
# Inspect a source-derived experiment schedule without loading a model.
python extract_conductance.py --model llama-3.2-1b --rebuttal --dry-run

# Small validation run: one layer, three context windows.
python extract_conductance.py --model gpt-2 --datasets pieman --window-words 10 --layers 0 --max-windows 3

# Full extraction, all layers.
python extract_conductance.py --model gemma-3-270m --datasets pieman shapes-social --window-words 10

# Compare lengths and context conditions.
python extract_conductance.py --model llama-3.2-1b --datasets pieman --window-words 10 50 100 200 --condition both

# Inspect provisional 8B settings.
python extract_conductance.py --model llama-3-8b --datasets wikipedia-albedo --window-words 10 50 100 --layers 0 --max-windows 3 --dry-run
```

`--rebuttal` schedules the 31 uncommented configurations across the six provided scripts (not proof of completed runs). There is no historical 8B preset. The 50-word Llama and ShapesSocial/SlumlordReach Qwen calls were commented out; they remain manually selectable. Specify `--layout context-window` for chronological window matrices; the default is `word-position`. Other options include `--data-dir`, `--output-dir`, `--device`, `--revision`, `--strict-alignment` and `--overwrite`. Run `python extract_conductance.py --help` for details.

## Output naming and format

The default output directory is `results/conductance/`. Names follow:

```text
conductance__<model-id>__<dataset-id>__<condition>__<N>-words__<layout>__<layer-selection>.npy
```

For example:

```text
conductance__gpt-neo-2.7b__scidocs-01__original__10-words__word-position__all-layers.npy
conductance__llama-3.2-1b__pieman__scrambled__200-words__word-position__all-layers.npy
conductance__gpt-2__pieman__original__10-words__word-position__layers-0__preview-3-windows.npy
```

A subset of layers is identified by its zero-based indices; preview runs append the requested window limit. A same-stem JSON sidecar records the checkpoint, revision, dataset, window length, condition, scrambling seed, layout, layer order, array shape, dependency versions and alignment statistics. Existing files are protected unless `--overwrite` is specified. Use different output directories for different revisions/environments or diagnostic runs.

The `.npy` object array layout remains `(layers, transcript_words, W+1)`: first column contains words, remaining W columns contain scores. In `word-position` layout, numerical column 0 is most recent and W-1 oldest; in `context-window` layout, columns run chronologically and a window is stored at the row of its last context word. Missing values at edges and skipped windows remain unchanged. Only load trusted object arrays with `allow_pickle=True`.

## Methodology retained

- Sliding windows of W CSV words, reserving one subsequent transcript word, hence N-W windows. The target is the model's own argmax next-token logit, not the following transcript word.
- Captum LayerConductance on the full MLP module output of each block.
- Reference token ID 0, not an all-zero embedding. Gemma special tokens retain their original reference IDs.
- Per-token hidden-dimension L2 norm divided by the sum across eligible tokens, followed by word aggregation; preserve model-specific zero-denominator behavior.
- GPT-2, GPT-Neo, Phi-2 and Llama retain one-hot embeddings, original tokenizer defaults and Captum defaults. Qwen and Gemma retain direct embedding lookup, float32/eager attention, 50 steps and batch size 8. Qwen disables special-token insertion; Gemma excludes special tokens from normalization and freezes model parameters.
- Prefix-based word mapping for GPT-2, GPT-Neo, Phi-2, Llama and Qwen; fractional character-offset alignment for Gemma. The word-position layout retains skipped-window behavior with warnings; `--strict-alignment` raises instead and is diagnostic.
- GPT-Neo retains float32 and low-CPU-memory loading; Phi-2 does not assign EOS as pad token. GPT-Neo, Phi-2 and Llama retain per-window CUDA-cache clearing. The 8B configuration inherits the 1B settings provisionally and may require substantial GPU memory.
- Scrambling uses pandas `sample(frac=1, random_state=42)`.

## Validation

Run `python -m pytest -q`. Offline tests cover model configurations, scheduling, naming, normalization, token grouping, score placement, and scrambling. They do not execute real model checkpoints. Prior to release, compare original and refactored runs on matched inputs, environment, model revision and layers. Compare IDs, target tokens, NaN masks, per-window scores and positional profiles. Investigate alignment skips and zero norms. The exact historical 8B checkpoint, precision and settings remain unconfirmed.

See [Analysis usage](analysis/README.md) for main-paper metrics and expanded comparisons.

## Supplementary analyses (rebuttal)

See [supplementary analysis instructions](analysis/supplementary/README.md) for context-length controls, word-type effects across lengths, and additional-model similarity metrics. These analyses are separate from the main-paper figures; expanded coverage is conditional on available score files.
