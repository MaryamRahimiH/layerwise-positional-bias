"""Offline tests for the refactored preprocessing and score matrix logic."""
import numpy as np
import pandas as pd
import pytest
import torch

from extract_conductance import (MODELS, REBUTTAL_RUNS, Experiment, empty_score_frame,
                         load_stimulus, normalize_scores, offset_weights,
                         output_name, prefix_word_scores, store_window)


def test_prefix_grouping():
    assert prefix_word_scores(['Hel', 'lo', 'Ġworld', '!'], [1, 2, 3, 4]) == [3, 7]
    assert prefix_word_scores(['<bos>', 'ĠHello', 'Ġworld'], [1, 2, 3]) == [1, 2, 3]
    assert prefix_word_scores(['a'], [2]) == [2]


def test_word_position_orientation_and_nan_edges():
    frame = empty_score_frame(pd.DataFrame({'word': ['a', 'b', 'c', 'd']}), 3, MODELS['gpt-2'])
    assert store_window(frame, [.1, .2, .7], 0, 3, 'word-position')
    expected = [[np.nan, np.nan, .1], [np.nan, .2, np.nan], [.7, np.nan, np.nan], [np.nan]*3]
    np.testing.assert_allclose(frame.iloc[:, 1:].to_numpy(dtype=float), expected, equal_nan=True)
    assert not store_window(frame, [1.], 1, 3, 'word-position')
    with pytest.raises(ValueError):
        store_window(frame, [1.], 1, 3, 'word-position', strict=True)


def test_context_window_layout():
    frame = empty_score_frame(pd.DataFrame({'word': ['a', 'b', 'c']}), 2, MODELS['gemma-3-270m'])
    assert store_window(frame, [.2, .8], 0, 2, 'context-window')
    np.testing.assert_allclose(frame.iloc[1, 1:].astype(float), [.2, .8])


def test_gemma_offsets_and_special_tokens():
    weights = offset_weights(['ab', 'cd'], np.array([[0, 0], [0, 1], [1, 4], [4, 5]]),
                             np.array([True, False, False, False]))
    np.testing.assert_allclose(weights, [[0, 0], [1, 0], [.5, .5], [0, 1]])
    attributes = torch.tensor([[[99.], [1.], [2.], [1.]]])
    np.testing.assert_allclose(normalize_scores(attributes, MODELS['gemma-3-270m'], weights), [.5, .5])
    np.testing.assert_allclose(normalize_scores(torch.zeros_like(attributes), MODELS['gemma-3-270m'], weights), [0, 0])


def test_legacy_normalization():
    attributes = torch.tensor([[[3., 4.], [0., 5.]]])
    for key in ['gpt-2', 'gpt-neo-2.7b', 'phi-2', 'llama-3.2-1b', 'llama-3-8b', 'qwen-3-0.6b-base']:
        np.testing.assert_allclose(normalize_scores(attributes, MODELS[key]), [.5, .5])
    assert np.isnan(normalize_scores(torch.zeros_like(attributes), MODELS['gpt-2'])).all()
    np.testing.assert_allclose(normalize_scores(torch.zeros_like(attributes), MODELS['qwen-3-0.6b-base']), [0, 0])


def test_scrambling_and_naming(tmp_path):
    path = tmp_path / 'pieman.csv'
    df = pd.DataFrame({'word': list('abcdef')})
    df.to_csv(path, index=False)
    pd.testing.assert_frame_equal(load_stimulus(path, MODELS['gpt-2'], True),
                                  df.sample(frac=1, random_state=42).reset_index(drop=True))
    assert output_name(MODELS['gpt-2'], Experiment('pieman', 200, True, 'context-window')) == (
        'conductance__gpt-2__pieman__scrambled__200-words__context-window__all-layers.npy')
    assert output_name(MODELS['gpt-2'], Experiment('pieman', 10), [0], 12, 3).endswith('__layers-0__preview-3-windows.npy')


def test_rebuttal_presets():
    assert {k: len(v) for k, v in REBUTTAL_RUNS.items()} == {'gpt-2': 6, 'gpt-neo-2.7b': 6, 'phi-2': 6, 'llama-3.2-1b': 9, 'qwen-3-0.6b-base': 1, 'gemma-3-270m': 3}
    assert all(e.layout == 'word-position' for runs in REBUTTAL_RUNS.values() for e in runs)


def test_new_model_configs():
    neo, phi, llama, large = (MODELS[k] for k in ('gpt-neo-2.7b', 'phi-2', 'llama-3.2-1b', 'llama-3-8b'))
    assert len(MODELS) == 7
    assert neo.checkpoint == 'EleutherAI/gpt-neo-2.7B'
    assert neo.force_float32 and neo.low_cpu_mem_usage and neo.clear_cuda_per_window
    assert neo.embedding == 'one_hot_native' and neo.architecture == 'gpt-style'
    assert neo.model_id == 'gpt-neo-2.7b'
    assert phi.checkpoint == 'microsoft/phi-2' and not phi.set_pad_token
    assert phi.embedding == 'one_hot_float32' and phi.architecture == 'decoder'
    from dataclasses import replace
    assert large == replace(llama, checkpoint='meta-llama/Meta-Llama-3-8B', model_id='llama-3-8b')
    assert 'llama-3-8b' not in REBUTTAL_RUNS
    assert all(e.layers == tuple(range(32)) and e.window == 10 for k in ('gpt-neo-2.7b', 'phi-2') for e in REBUTTAL_RUNS[k])


def test_new_model_output_names():
    exp = Experiment('scidocs-01', 10)
    assert output_name(MODELS['gpt-neo-2.7b'], exp).startswith('conductance__gpt-neo-2.7b__')
    assert output_name(MODELS['phi-2'], exp).startswith('conductance__phi-2__')
    assert output_name(MODELS['llama-3-8b'], exp).startswith('conductance__llama-3-8b__')


def test_canonical_names_are_unique_and_layer_preview_is_explicit():
    from extract_conductance import validate_dataset_id
    names = [output_name(MODELS[k], e) for k, runs in REBUTTAL_RUNS.items() for e in runs]
    assert len(names) == len(set(names)) == 31
    assert all(name == name.lower() and 'without_nan' not in name for name in names)
    exp = Experiment('wikipedia-albedo', 50)
    spec = MODELS['llama-3-8b']
    assert output_name(spec, exp, list(range(32)), 32).endswith('__all-layers.npy')
    assert output_name(spec, exp, [0, 3], 32, 10).endswith('__layers-0-3__preview-10-windows.npy')
    for invalid in ('../pieman', 'ShapesSocial', 'scidocs_1', 'a__b'):
        with pytest.raises(ValueError):
            validate_dataset_id(invalid)
