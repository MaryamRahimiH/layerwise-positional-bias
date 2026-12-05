# Layer-wise Positional Bias in Short-Context Language Modeling

**Maryam Rahimi, Mahdi Nouri, and Yadollah Yaghoobzadeh**

[![Paper](https://img.shields.io/badge/arXiv-2601.04098-b31b1b)](https://arxiv.org/abs/2601.04098) · [Method and implementation](docs/extraction.md) · [Analysis](analysis/README.md)

**How does a language model's reliance on input positions change across its layers, and how does it depend on the linguistic role of a word?**

We investigate these questions using layer conductance and a sliding-window design that separates positional effects from word identity. The repository contains a reusable implementation for extracting, analyzing, and visualizing layer-wise positional importance profiles.

## Key findings

- **Stable positional structure:** Across the four models in the preprint, positional importance profiles remain highly consistent across diverse texts and a word-shuffled control (reported Pearson r > 0.99).
- **Depth-dependent bias:** Recency becomes stronger in deeper layers, while primacy is most apparent in earlier layers and varies across architectures.
- **Linguistic modulation:** Function words tend to show stronger recency bias, whereas content words show stronger primacy bias.

<!-- Add the original Figure 3 after copying its PNG into assets/primacy-recency.png:
![Primacy and recency across relative layer depth in four language models](assets/primacy-recency.png)
*Figure 3 of the preprint: evolution of recency and primacy across model depth.*
-->

## Approach

A sliding window moves over a text, allowing each word to occupy different relative positions. For each window, we compute conductance-based importance for each layer and aggregate word-level scores into a layer × word × position tensor. Averaging across words yields a positional importance profile for each layer.

<!-- Optional original Figure 1:
![Sliding-window layer conductance framework](assets/conductance-framework.png)
*Figure 1 of the preprint: from sliding windows to positional importance profiles.*
-->

## Models and analyses

| Scope | Model checkpoints |
| --- | --- |
| Preprint | GPT-2, GPT-Neo 2.7B, Phi-2, Llama 3 8B |
| Additional configurations | Llama 3.2 1B, Qwen 3 0.6B Base, Gemma 3 270M |

The framework supports configurable word-window lengths, including 10, 50, 100 and 200 words, and narrative, encyclopedic and scientific texts. Supported configurations do not imply that all combinations have been evaluated.

The analysis modules cover positional profiles, cross-text consistency, primacy and recency, linguistic-category comparisons, context-length effects, and inter-model similarity.

## Quick start

Run these commands from the repository root using Python 3.10+ in an isolated environment. Install PyTorch appropriate for your hardware if needed.

```bash
pip install -r requirements.txt
```

For linguistic-category analyses, also install the spaCy English model:

```bash
python -m spacy download en_core_web_sm
```

### 1. Extract conductance scores

Place a CSV containing one word per row in its first column (with a header) at `data/stimuli/pieman.csv`. See the [input and model specifications](docs/extraction.md) for details. Input texts and precomputed scores are not bundled in this release.

```bash
python extract_conductance.py --model gpt-2 --datasets pieman --window-words 10
```

Scores and run metadata are saved to `results/conductance/`. To check a small extraction first, append `--layers 0 --max-windows 3`; preview outputs are kept separate from full-layer results. Extraction can be computationally expensive and larger checkpoints may require GPU memory and Hugging Face access.

### 2. Analyze and visualize scores

Once full-layer scores are available, generate profiles and primacy/recency figures:

```bash
python -m analysis.run --models gpt-2 --datasets pieman --window-words 10 --analysis profiles primacy-recency
```

The analysis reads saved arrays and does not require model inference. It writes figures, CSV tables and experiment coverage to `results/analysis/`.

For multi-model, multi-text and linguistic analyses, see the [analysis guide](analysis/README.md). For context-length and model-similarity quantifications, see the [supplementary guide](analysis/supplementary/README.md).

### 3. Run offline tests

```bash
python -m pytest -q
```

## Repository structure

```text
extract_conductance.py    # Conductance extraction
analysis/                 # Scientific metrics and visualization
  supplementary/          # Context-length and model-similarity analyses
docs/extraction.md        # Detailed extraction reference
test_*.py                 # Offline tests
requirements.txt          # Python dependencies
```

## Release and reproducibility

This release reorganizes the experimental implementation into a common research pipeline. Offline tests cover core utilities and synthetic analysis cases; numerical equivalence against the original model runs and empirical arrays has not yet been fully established. The exact historical Llama 3 8B extraction settings remain unverified. See the technical guides for model-specific conventions, preprocessing choices and statistical assumptions. Only load trusted conductance object arrays.

**AI assistance.** OpenAI ChatGPT was used to assist with code refactoring, implementation of reusable analysis and visualization modules, offline tests, and repository documentation. The research methods and historical experiments are distinct from this refactored release.

## Citation

```bibtex
@misc{rahimi2026layerwise,
  title         = {Layer-wise Positional Bias in Short-Context Language Modeling},
  author        = {Rahimi, Maryam and Nouri, Mahdi and Yaghoobzadeh, Yadollah},
  year          = {2026},
  eprint        = {2601.04098},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2601.04098}
}
```
