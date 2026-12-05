"""Layer-wise positional bias: unified narrative conductance extraction.

Preserves the model-specific protocols in the six supplied scripts; Llama 3 8B support is inferred.
Numerical equivalence on real checkpoints is not yet established.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from tqdm import tqdm


@dataclass(frozen=True)
class ModelSpec:
    checkpoint: str
    model_id: str
    architecture: Literal['gpt-style', 'decoder']
    embedding: Literal['one_hot_float32', 'one_hot_native', 'lookup']
    token_mapping: Literal['prefix', 'offsets'] = 'prefix'
    add_special_tokens: bool | None = None  # None = tokenizer default
    optimized_forward: bool = False
    freeze_parameters: bool = False
    clamp_normalization: bool = False
    n_steps: int | None = None  # None = original Captum default
    internal_batch_size: int | None = None
    set_pad_token: bool = True
    force_float32: bool = False
    low_cpu_mem_usage: bool = False
    clear_cuda_per_window: bool = False


MODELS = {
    'gpt-2': ModelSpec('gpt2', 'gpt-2', 'gpt-style', 'one_hot_float32'),
    'gpt-neo-2.7b': ModelSpec('EleutherAI/gpt-neo-2.7B', 'gpt-neo-2.7b', 'gpt-style', 'one_hot_native',
                        force_float32=True, low_cpu_mem_usage=True, clear_cuda_per_window=True),
    'phi-2': ModelSpec('microsoft/phi-2', 'phi-2', 'decoder', 'one_hot_float32',
                      set_pad_token=False, clear_cuda_per_window=True),
    'llama-3.2-1b': ModelSpec('meta-llama/Llama-3.2-1B', 'llama-3.2-1b', 'decoder', 'one_hot_native',
                       clear_cuda_per_window=True),
    'qwen-3-0.6b-base': ModelSpec('Qwen/Qwen3-0.6B-Base', 'qwen-3-0.6b-base', 'decoder', 'lookup',
                      add_special_tokens=False, optimized_forward=True, clamp_normalization=True,
                      n_steps=50, internal_batch_size=8),
    'gemma-3-270m': ModelSpec('google/gemma-3-270m', 'gemma-3-270m', 'decoder', 'lookup',
                       token_mapping='offsets', add_special_tokens=True, optimized_forward=True,
                       freeze_parameters=True, n_steps=50, internal_batch_size=8, set_pad_token=False),
}

# Provisional: the exact 8B historical checkpoint and settings were not supplied.
MODELS['llama-3-8b'] = replace(MODELS['llama-3.2-1b'], checkpoint='meta-llama/Meta-Llama-3-8B',
                            model_id='llama-3-8b')

DATASETS = ('pieman', 'shapes-social', 'scidocs-01', 'scidocs-02', 'scidocs-03',
            'wikipedia-anarchism', 'wikipedia-albedo', 'wikipedia-alabama', 'slumlord-reach')


@dataclass(frozen=True)
class Experiment:
    dataset: str
    window: int
    scramble: bool = False
    layout: Literal['context-window', 'word-position'] = 'word-position'
    layers: tuple[int, ...] | None = None


# Only uncommented calls in the supplied scripts. These are scheduled runs,
# not evidence that the runs completed successfully.
REBUTTAL_RUNS = {
    'gpt-2': [Experiment(d, 10, layers=tuple(range(12))) for d in DATASETS[2:8]],
    'gpt-neo-2.7b': [Experiment(d, 10, layers=tuple(range(32))) for d in DATASETS[2:8]],
    'phi-2': [Experiment(d, 10, layers=tuple(range(32))) for d in DATASETS[2:8]],
    'llama-3.2-1b': [Experiment(d, w, s, layers=tuple(range(16)))
              for d, s in [('pieman', False), ('shapes-social', False), ('pieman', True)]
              for w in (10, 100, 200)],
    'qwen-3-0.6b-base': [Experiment('pieman', 10, True, layers=tuple(range(28)))],
    'gemma-3-270m': [Experiment('pieman', 10), Experiment('pieman', 10, True), Experiment('shapes-social', 10)],
}


def load_stimulus(path: Path, spec: ModelSpec, scramble: bool) -> pd.DataFrame:
    """First CSV column contains one transcript word per row."""
    kwargs = {'keep_default_na': False} if spec.token_mapping == 'offsets' else {}
    stimulus = pd.read_csv(path, index_col=False, **kwargs)
    if scramble:
        stimulus = stimulus.sample(frac=1, random_state=42).reset_index(drop=True)
    if any(not isinstance(w, str) for w in stimulus.iloc[:, 0]):
        raise ValueError(f'{path}: first column must contain strings; check missing values')
    return stimulus


def prefix_word_scores(tokens: Sequence[str], scores: Sequence[float]) -> list[float]:
    """Legacy Ġ-prefix grouping, including the original handling of special tokens.

    Each Ġ-prefixed token starts a new group (except at index zero).
    This is intentionally not replaced with offset-based alignment.
    """
    if len(tokens) != len(scores):
        raise ValueError('Token and score counts differ')
    result, group = [], []
    for index, (token, score) in enumerate(zip(tokens, scores)):
        if index and token.startswith('Ġ'):
            result.append(sum(group) if len(group) > 1 else group[0])
            group = []
        group.append(score)
    if group:
        result.append(sum(group) if len(group) > 1 else group[0])
    return result


def offset_weights(words: Sequence[str], offsets: np.ndarray, special: np.ndarray) -> np.ndarray:
    """Gemma-specific fractional token-to-word alignment from character overlap."""
    special = np.asarray(special, dtype=bool)
    ends = np.cumsum([len(word) + 1 for word in words]) - 1
    starts = ends - np.array([len(word) for word in words])
    overlap = np.maximum(0, np.minimum(offsets[:, 1, None], ends)
                         - np.maximum(offsets[:, 0, None], starts)).astype(float)
    for index in np.flatnonzero(~special & (overlap.sum(axis=1) == 0)):
        word_index = min(np.searchsorted(ends, offsets[index, 0], side='right'), len(words) - 1)
        overlap[index, word_index] = 1
    overlap[special] = 0
    weights = overlap / np.maximum(overlap.sum(axis=1, keepdims=True), 1)
    if np.any(weights.sum(axis=0) == 0):
        raise ValueError('Tokenizer offsets failed to cover every transcript word')
    return weights


def normalize_scores(attributes: torch.Tensor, spec: ModelSpec,
                     weights: np.ndarray | None = None) -> list[float] | np.ndarray:
    """Preserve each script's normalization, including its zero-score policy."""
    if spec.token_mapping == 'offsets':
        if weights is None:
            raise ValueError('Gemma requires offset weights')
        norms = torch.linalg.vector_norm(attributes.squeeze(0), dim=-1)
        norms = norms * torch.as_tensor(weights.sum(axis=1) > 0, device=norms.device)
        if not torch.isfinite(norms).all():
            raise FloatingPointError('Nonfinite conductance scores')
        total = norms.sum()
        if total == 0:
            return np.zeros(weights.shape[1])
        return (norms / total).detach().cpu().numpy() @ weights
    norms = torch.norm(attributes.squeeze(0), dim=1)
    total = norms.sum()
    if spec.clamp_normalization:
        total = total.clamp_min(torch.finfo(norms.dtype).tiny)
    return (norms / total).detach().cpu().tolist()


def empty_score_frame(stimulus: pd.DataFrame, window: int, spec: ModelSpec) -> pd.DataFrame:
    if spec.token_mapping == 'offsets':
        scores = pd.DataFrame(np.nan, index=range(len(stimulus)), columns=range(window))
        scores.insert(0, 'word', stimulus.iloc[:, 0].tolist())
        return scores
    return pd.DataFrame(index=stimulus.iloc[:, 0], columns=range(window)).reset_index()


def store_window(frame: pd.DataFrame, scores: Sequence[float], start: int,
                 window: int, layout: str, strict: bool = False) -> bool:
    """word-position layout puts the oldest word at numeric column W-1, newest at 0.

    Returns False when the legacy word-position layout silently skips a misaligned window.
    The caller counts those skips. context-window layout and Gemma remain strict.
    """
    if len(scores) != window:
        if strict or layout == 'context-window':
            raise ValueError(f'Window {start}: expected {window} word scores, got {len(scores)}')
        return False
    if layout == 'context-window':
        frame.iloc[start + window - 1, 1:] = scores
    elif layout == 'word-position':
        for index, score in enumerate(scores):
            frame.iloc[start + index, window - index] = score
    else:
        raise ValueError(f'Unknown score layout: {layout}')
    return True


class ConductanceExtractor:
    """Owns one model/tokenizer and the common layer-conductance pipeline."""

    def __init__(self, spec: ModelSpec, device: str | torch.device | None = None,
                 revision: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from captum.attr import LayerConductance

        self.spec = spec
        self.device = torch.device(device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
        self.conductance_class = LayerConductance
        kwargs = {'revision': revision} if revision else {}
        model_kwargs = dict(kwargs)
        if spec.optimized_forward:
            model_kwargs.update(torch_dtype=torch.float32, attn_implementation='eager')
        if spec.force_float32:
            model_kwargs['torch_dtype'] = torch.float32
        if spec.low_cpu_mem_usage:
            model_kwargs['low_cpu_mem_usage'] = True
        self.model = AutoModelForCausalLM.from_pretrained(spec.checkpoint, **model_kwargs)
        if spec.force_float32:
            self.model.float()
        self.model.to(self.device)
        tokenizer_kwargs = dict(kwargs)
        if spec.optimized_forward:
            tokenizer_kwargs['use_fast'] = True
        self.tokenizer = AutoTokenizer.from_pretrained(spec.checkpoint, **tokenizer_kwargs)
        if spec.set_pad_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if spec.optimized_forward or spec.force_float32:
            self.model.eval()
        if spec.optimized_forward:
            self.model.config.use_cache = False
        if spec.freeze_parameters:
            self.model.requires_grad_(False)
        if spec.token_mapping == 'offsets' and self.model.config.model_type != 'gemma3_text':
            raise ValueError('Expected a text-only Gemma 3 checkpoint')

    @property
    def blocks(self):
        if self.spec.architecture == 'gpt-style':
            return self.model.transformer.h
        return self.model.model.layers

    def prepare_window(self, words: Sequence[str]):
        text = ' '.join(words)
        if self.spec.token_mapping == 'offsets':
            encoded = self.tokenizer(text, add_special_tokens=True, return_offsets_mapping=True,
                                     return_special_tokens_mask=True, return_tensors='pt')
            ids = encoded.input_ids.to(self.device)
            special = encoded.special_tokens_mask[0].bool()
            weights = offset_weights(words, encoded.offset_mapping[0].numpy(), special.numpy())
            reference = torch.zeros_like(ids)
            reference[:, special.to(self.device)] = ids[:, special.to(self.device)]
            return ids, reference, weights
        kwargs = {} if self.spec.add_special_tokens is None else {'add_special_tokens': self.spec.add_special_tokens}
        ids = self.tokenizer.encode(text, return_tensors='pt', **kwargs).to(self.device)
        return ids, torch.zeros_like(ids), None

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        if self.spec.embedding == 'lookup':
            return self.model.get_input_embeddings()(ids).detach().requires_grad_(True)
        matrix = (self.model.transformer.wte.weight if self.spec.architecture == 'gpt-style'
                  else self.model.model.embed_tokens.weight)
        dtype = torch.float32 if self.spec.embedding == 'one_hot_float32' else matrix.dtype
        one_hot = F.one_hot(ids, num_classes=matrix.shape[0]).to(dtype=dtype, device=self.device).requires_grad_(True)
        embeds = (one_hot @ matrix).requires_grad_(True)
        embeds.retain_grad()
        return embeds

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        kwargs = {'use_cache': False, 'logits_to_keep': 1} if self.spec.optimized_forward else {}
        # Qwen and the legacy scripts explicitly passed attention_mask=None.
        if self.spec.token_mapping != 'offsets':
            kwargs['attention_mask'] = None
        return self.model(inputs_embeds=inputs_embeds, **kwargs).logits[:, -1, :]

    def attribute_window(self, words: Sequence[str], conductance) -> list[float] | np.ndarray:
        ids, reference, weights = self.prepare_window(words)
        kwargs = {'use_cache': False, 'logits_to_keep': 1} if self.spec.optimized_forward else {}
        with torch.no_grad():
            target = self.model(ids, **kwargs).logits[:, -1, :].argmax(dim=-1)
        attr_kwargs = {}
        if self.spec.n_steps is not None:
            attr_kwargs['n_steps'] = self.spec.n_steps
        if self.spec.internal_batch_size is not None:
            attr_kwargs['internal_batch_size'] = self.spec.internal_batch_size
        attributes = conductance.attribute(self.embed(ids), self.embed(reference), target=target, **attr_kwargs)
        scores = normalize_scores(attributes, self.spec, weights)
        if weights is None:
            tokens = self.tokenizer.convert_ids_to_tokens(ids[0].detach().tolist())
            scores = prefix_word_scores(tokens, scores)
        return scores

    def extract_layer(self, stimulus: pd.DataFrame, experiment: Experiment, layer: int,
                      max_windows: int | None = None, strict_alignment: bool = False):
        words = stimulus.iloc[:, 0].tolist()
        window = experiment.window
        if window < 1 or len(words) <= window:
            raise ValueError('Need a positive window and at least one following transcript word')
        if self.spec.token_mapping == 'offsets' and any(not w.strip() for w in words):
            raise ValueError('Gemma requires nonempty transcript words')
        count = len(words) - window  # reserve next transcript word, never attribute it
        if max_windows is not None:
            count = min(count, max_windows)
        frame = empty_score_frame(stimulus, window, self.spec)
        conductance = self.conductance_class(self.forward, self.blocks[layer].mlp)
        skipped = 0
        for start in tqdm(range(count), desc=f'Layer {layer}'):
            scores = self.attribute_window(words[start:start + window], conductance)
            stored = store_window(frame, scores, start, window, experiment.layout,
                                  strict_alignment or self.spec.token_mapping == 'offsets')
            skipped += not stored
            if self.spec.clear_cuda_per_window and self.device.type == 'cuda':
                torch.cuda.empty_cache()
        return frame.to_numpy(), int(skipped), count


def validate_dataset_id(dataset: str) -> None:
    """Require a portable lowercase dataset identifier, not a path."""
    if not re.fullmatch(r'[a-z0-9]+(?:[.-][a-z0-9]+)*', dataset):
        raise ValueError('Dataset identifiers must be lowercase letters/numbers separated by hyphens or dots')


def output_name(spec: ModelSpec, experiment: Experiment,
                layers: Sequence[int] | None = None, total_layers: int | None = None,
                max_windows: int | None = None) -> str:
    """Encode the actual experimental settings without claims about missing values."""
    validate_dataset_id(experiment.dataset)
    condition = 'scrambled' if experiment.scramble else 'original'
    if layers is None or (total_layers is not None and list(layers) == list(range(total_layers))):
        layer_label = 'all-layers'
    else:
        layer_label = 'layers-' + '-'.join(map(str, layers))
    parts = ['conductance', spec.model_id, experiment.dataset, condition,
             f'{experiment.window}-words', experiment.layout, layer_label]
    if max_windows is not None:
        parts.append(f'preview-{max_windows}-windows')
    return '__'.join(parts) + '.npy'


def run_experiment(model_key: str, experiment: Experiment, data_dir: Path, output_dir: Path,
                   device: str | None = None, revision: str | None = None,
                   max_windows: int | None = None, strict_alignment: bool = False,
                   overwrite: bool = False) -> Path:
    spec = MODELS[model_key]
    validate_dataset_id(experiment.dataset)
    stimulus = load_stimulus(data_dir / f'{experiment.dataset}.csv', spec, experiment.scramble)
    if max_windows is not None and max_windows < 1:
        raise ValueError('max_windows must be positive')
    output_dir.mkdir(parents=True, exist_ok=True)
    extractor = ConductanceExtractor(spec, device, revision)
    layers = list(range(len(extractor.blocks))) if experiment.layers is None else list(experiment.layers)
    if not layers or len(set(layers)) != len(layers) or any(i < 0 or i >= len(extractor.blocks) for i in layers):
        raise ValueError('Layer indices must be unique and valid')
    if model_key in ('llama-3.2-1b', 'llama-3-8b', 'phi-2', 'gpt-neo-2.7b'):
        layers.sort()  # historical merge sorted by layer number
    output = output_dir / output_name(spec, experiment, layers, len(extractor.blocks), max_windows)
    metadata_path = output.with_suffix('.json')
    if not overwrite and (output.exists() or metadata_path.exists()):
        raise FileExistsError(f'{output}: use --overwrite to replace existing results')
    records = []
    print(f'{spec.checkpoint} | {experiment.dataset} | {experiment.window} words | scrambled={experiment.scramble}')
    with tempfile.TemporaryDirectory(prefix='conductance-') as temp:
        files = []
        for layer in layers:
            array, skipped, count = extractor.extract_layer(stimulus, experiment, layer, max_windows, strict_alignment)
            path = Path(temp) / f'layer-{layer}.npy'
            np.save(path, array)
            files.append(path)
            records.append({'layer': layer, 'windows': count, 'skipped_alignment': skipped})
            if skipped:
                print(f'WARNING: layer {layer}: skipped {skipped}/{count} windows due to word alignment')
            del array
        model_commit = getattr(extractor.model.config, '_commit_hash', None)
        del extractor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Only load temporary files created by this program. Object arrays contain word strings.
        combined = np.stack([np.load(p, allow_pickle=True) for p in files])
        np.save(output, combined)
    from importlib.metadata import version
    metadata = {'model': spec.checkpoint, 'requested_revision': revision, 'model_commit': model_commit,
                'model_id': model_key, 'protocol_status': 'inferred' if model_key == 'llama-3-8b' else 'source-derived',
                'dataset': experiment.dataset, 'window_words': experiment.window, 'scrambled': experiment.scramble,
                'scramble_seed': 42, 'layout': experiment.layout, 'layers': layers, 'shape': list(combined.shape),
                'preview_max_windows': max_windows, 'strict_alignment': strict_alignment, 'layer_statistics': records,
                'versions': {p: version(p) for p in ('torch', 'transformers', 'captum', 'numpy', 'pandas')}}
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(f'Saved {output} | shape {combined.shape}')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=MODELS)
    parser.add_argument('--datasets', nargs='+', help='CSV dataset identifiers; custom names also accepted')
    parser.add_argument('--window-words', nargs='+', type=int, default=[10], help='Context lengths in words')
    parser.add_argument('--condition', choices=['original', 'scrambled', 'both'], default='original')
    parser.add_argument('--layout', choices=['context-window', 'word-position'], default='word-position')
    parser.add_argument('--layers', nargs='+', type=int, help='Zero-based layer indices; default all')
    parser.add_argument('--rebuttal', action='store_true', help='Replay active calls in the supplied model script')
    parser.add_argument('--data-dir', type=Path, default=Path('data/stimuli'))
    parser.add_argument('--output-dir', type=Path, default=Path('results/conductance'))
    parser.add_argument('--device', help='Example: cuda:0 or cpu')
    parser.add_argument('--revision', help='Optional pinned Hugging Face model/tokenizer revision')
    parser.add_argument('--max-windows', type=int, help='Limit windows for preview tests only; separate filename')
    parser.add_argument('--strict-alignment', action='store_true', help='Raise instead of skipping legacy mismatches')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='List scheduled experiments without loading a model')
    args = parser.parse_args()
    if args.rebuttal:
        if args.model not in REBUTTAL_RUNS:
            parser.error('No historical schedule supplied for this model; specify --datasets and --window-words explicitly')
        if args.datasets is not None or args.layers is not None or args.window_words != [10] or args.condition != 'original' or args.layout != 'word-position':
            parser.error('--rebuttal uses the original schedule; do not combine with experiment overrides')
        experiments = REBUTTAL_RUNS[args.model]
    else:
        if not args.datasets:
            parser.error('Specify --datasets or --rebuttal')
        for dataset in args.datasets:
            try:
                validate_dataset_id(dataset)
            except ValueError as exc:
                parser.error(str(exc))
        if any(w < 1 for w in args.window_words):
            parser.error('Window lengths must be positive')
        conditions = [False, True] if args.condition == 'both' else [args.condition == 'scrambled']
        experiments = [Experiment(d, w, s, args.layout, tuple(args.layers) if args.layers else None)
                       for d in args.datasets for w in args.window_words for s in conditions]
    for experiment in experiments:
        if args.dry_run:
            print(experiment)
        else:
            run_experiment(args.model, experiment, args.data_dir, args.output_dir, args.device,
                           args.revision, args.max_windows, args.strict_alignment, args.overwrite)


if __name__ == '__main__':
    main()
