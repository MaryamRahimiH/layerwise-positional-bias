# Layer-wise Positional Bias in Short-Context Language Modeling

**Maryam Rahimi, Mahdi Nouri, and Yadollah Yaghoobzadeh**

[![arXiv](https://img.shields.io/badge/arXiv-2601.04098-b31b1b)](https://arxiv.org/abs/2601.04098)

## Do language models also overlook the middle of short contexts?

Language models often struggle to use information in the middle of long contexts — a phenomenon known as *lost in the middle*. But what happens when the context is short?

We explore positional bias from three perspectives:

- **Position:** Which word positions matter most to the model?
- **Layer:** How do these preferences evolve across model depth?
- **Word type:** Do different types of words exhibit different positional preferences?

Using an attribution-based framework, we track word-level importance across input positions and model layers during next-token prediction, without relying on task-specific performance measures.

Our findings reveal two complementary properties of positional bias: **robustness across different texts and sensitivity to linguistic categories.**

## Key findings

- **Robustness across texts.** Layer-wise positional importance profiles remain remarkably consistent across different texts, even when word order is shuffled.
- **Evolution across layers.** Recency bias becomes stronger in deeper layers, while primacy bias is more prominent in earlier layers and varies across architectures.
- **Linguistic modulation.** Content words tend to exhibit stronger primacy bias, whereas function words tend to exhibit stronger recency bias.

<p align="center">
  <img src="assets/word-type-positional-bias.png" width="850" alt="Primacy and recency bias for content and function words across model depth">
</p>

*Positional bias varies systematically between content and function words across model depth (Figure 4 of the [paper](https://arxiv.org/abs/2601.04098)).*

## How it works

We move a sliding context window over a text so that the same word appears at different relative positions. Using layer conductance, we estimate its contribution to next-token prediction at each layer.

The resulting **layer × word × position** representation allows us to track the same word across positions, characterize positional preferences throughout model depth, and compare these preferences across linguistic categories.

<p align="center">
  <img src="assets/conductance-framework.png" width="850" alt="Sliding-window framework for extracting layer-wise attribution scores across word positions">
</p>

*Overview of the attribution-based framework (Figure 1 of the paper).*

## Experimental scope

Our experiments span seven model checkpoints: **GPT-2, GPT-Neo 2.7B, Phi-2, Llama 3 8B, Llama 3.2 1B, Qwen3 0.6B Base, and Gemma 3 270M.**

The framework supports different context lengths, including 10, 50, 100 and 200 words, and comparisons across natural and word-shuffled inputs from narrative, encyclopedic and scientific texts.

The analysis tools enable researchers to explore:

- Positional importance profiles and their stability across texts
- Primacy and recency across model depth
- Differences between linguistic categories
- Context-length effects and similarities across models

This repository provides a consolidated research pipeline accompanying the public preprint, including experimental extensions.

## Quick start

Install the dependencies from the repository root, preferably in an isolated Python environment (Python 3.10+):

```bash
pip install -r requirements.txt
```

### 1. Prepare your text

Save a word-level CSV in `data/stimuli/`, with a header and one word per row in the first column. The examples below use `data/stimuli/pieman.csv`; you can also use your own text and dataset identifier. Input texts and precomputed attribution scores are not bundled with the code.

### 2. Extract layer conductance

```bash
python extract_conductance.py --model gpt-2 --datasets pieman --window-words 10
```

To try a small preview first, add `--layers 0 --max-windows 3`. Larger models may require a GPU and access to their Hugging Face checkpoints.

### 3. Analyze and visualize

After extracting the full-layer scores, generate positional profiles and primacy/recency figures without running model inference again:

```bash
python -m analysis.run --models gpt-2 --datasets pieman --window-words 10 --analysis profiles primacy-recency
```

For linguistic-category analyses, install the spaCy English model:

```bash
python -m spacy download en_core_web_sm
```

Attribution scores and analysis outputs are saved under `results/conductance/` and `results/analysis/`, respectively.

## Documentation

- Available experiment settings: `python extract_conductance.py --help`
- [Main analysis guide](analysis/README.md)
- [Supplementary analysis guide](analysis/supplementary/README.md)

Questions about experimental settings or the original research scripts are welcome through GitHub Issues.

## AI assistance

AI tools were used at various stages of this project. All AI-assisted contributions were carefully reviewed by the lead author.

## Citation

If you find this work useful, please cite:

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
