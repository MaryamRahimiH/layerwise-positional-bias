"""Portable loading and validation of full word-position conductance arrays."""
from dataclasses import dataclass
from pathlib import Path
import json
import re
import numpy as np

MODEL_LAYERS = {'gpt-2': 12, 'gpt-neo-2.7b': 32, 'phi-2': 32,
                'llama-3-8b': 32, 'llama-3.2-1b': 16,
                'qwen-3-0.6b-base': 28, 'gemma-3-270m': None}
MAIN_MODELS = ('gpt-2', 'gpt-neo-2.7b', 'phi-2', 'llama-3-8b')
DATASETS = ('pieman', 'shapes-social', 'slumlord-reach', 'scidocs-01',
            'scidocs-02', 'scidocs-03', 'wikipedia-anarchism',
            'wikipedia-albedo', 'wikipedia-alabama')

@dataclass(frozen=True, order=True)
class TextCondition:
    dataset: str
    condition: str = 'original'

    @property
    def label(self):
        return f'{self.dataset} ({self.condition})'

@dataclass
class ConductanceData:
    words: np.ndarray
    scores: np.ndarray


def result_path(root, model, text, window):
    return Path(root) / (f'conductance__{model}__{text.dataset}__{text.condition}'
                         f'__{window}-words__word-position__all-layers.npy')


def discover(root):
    pattern = re.compile(r'conductance__([a-z0-9.-]+)__([a-z0-9.-]+)__(original|scrambled)__(\d+)-words__word-position__all-layers\.npy')
    return {(m[1], TextCondition(m[2], m[3]), int(m[4]))
            for p in Path(root).glob('*.npy') if (m := pattern.fullmatch(p.name))}


def load_scores(path, model, window, trim='full-context'):
    """Legacy arrays contain strings; load only trusted local artifacts.

    Original scripts reserve a following transcript word, so complete rows
    range from W-1 through N-W-1 inclusive. Legacy-nine reproduces [9:-9].
    """
    path = Path(path)
    arr = np.load(path, allow_pickle=True)
    if arr.ndim != 3 or arr.shape[-1] != window + 1:
        raise ValueError(f'{path.name}: expected (layers, words, {window+1}), got {arr.shape}')
    expected = MODEL_LAYERS[model]
    if expected is not None and arr.shape[0] != expected:
        raise ValueError(f'{path.name}: expected {expected} layers, got {arr.shape[0]}')
    if arr.shape[0] == 0:
        raise ValueError(f'{path.name}: no layers')
    expected = arr.shape[0] if expected is None else expected
    if path.with_suffix('.json').exists():
        meta = json.loads(path.with_suffix('.json').read_text())
        if (meta.get('model_id') != model or meta.get('window_words') != window
                or meta.get('layout') != 'word-position' or meta.get('layers') != list(range(expected))
                or meta.get('preview_max_windows') is not None):
            raise ValueError(f'{path.name}: metadata inconsistent with a complete experiment')
        text = next((t for m,t,w in discover(path.parent) if m == model and w == window and result_path(path.parent,m,t,w) == path), None)
        if text is not None and (meta.get('dataset') != text.dataset or meta.get('scrambled') != (text.condition == 'scrambled')):
            raise ValueError(f'{path.name}: metadata condition/dataset mismatch')
    if trim == 'legacy-nine':
        rows = slice(9, -9)
    elif trim == 'full-context':
        rows = slice(window - 1, -window)
    else:
        raise ValueError(f'Unknown trim: {trim}')
    words = arr[0, rows, 0].astype(str)
    if len(words) == 0:
        raise ValueError(f'{path.name}: no words remain after boundary trimming')
    if not np.all(arr[:, rows, 0].astype(str) == words[None, :]):
        raise ValueError(f'{path.name}: word labels differ across layers')
    scores = arr[:, rows, 1:].astype(float)
    if np.isinf(scores).any() or np.any(scores < 0):
        raise ValueError(f'{path.name}: invalid conductance values')
    if np.any(np.all(np.isnan(scores), axis=1)):
        raise ValueError(f'{path.name}: at least one layer-position has no observations')
    return ConductanceData(words, scores)


def load_group(root, models, texts, window, trim):
    group = {}
    for model in models:
        group[model] = {text: load_scores(result_path(root, model, text, window), model, window, trim)
                        for text in texts}
    for text in texts:
        reference = group[models[0]][text].words
        for model in models[1:]:
            if not np.array_equal(reference, group[model][text].words):
                raise ValueError(f'{text.label}: word rows differ across models; check source data/order')
    return group
