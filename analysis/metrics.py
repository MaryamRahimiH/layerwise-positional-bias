"""Paper metrics; position zero in numeric arrays is the most recent word."""
import numpy as np
from scipy.stats import pearsonr
from statsmodels.stats.multitest import multipletests

CONTENT_POS = {'NOUN', 'PROPN', 'VERB', 'ADJ', 'ADV', 'INTJ', 'NUM'}
FUNCTION_POS = {'AUX', 'SCONJ', 'ADP', 'PRON', 'PART', 'DET', 'CCONJ'}


def relative_depth(n_layers):
    return np.linspace(0, 1, n_layers)


def positional_profile(scores):
    return np.nanmean(scores, axis=1), np.nanstd(scores, axis=1)


def context_invariance(scores_list):
    profiles = np.stack([positional_profile(s)[0] for s in scores_list])
    n, layers, _ = profiles.shape
    if n < 2:
        raise ValueError('Context invariance requires at least two texts/conditions')
    corr = np.array([[pearsonr(profiles[i,l], profiles[j,l]).statistic
                      for i in range(n) for j in range(i+1,n)] for l in range(layers)])
    between = np.var(profiles, axis=0, ddof=1)
    within = np.mean([np.nanvar(s, axis=1, ddof=1) for s in scores_list], axis=0)
    return corr.mean(axis=1), (between / (between + within + 1e-8)).mean(axis=1)


def profile_fractions(profile, nan_aware=False, fraction=0.2):
    """Return primacy, recency and recency/primacy; preserve source epsilons."""
    n = max(1, int(profile.shape[-1] * fraction))
    sum_fn = np.nansum if nan_aware else np.sum
    total = sum_fn(profile, axis=-1) + 1e-10
    early = sum_fn(profile[..., -n:], axis=-1)
    recent = sum_fn(profile[..., :n], axis=-1)
    return early / total, recent / total, recent / (early + 1e-10)


def assign_pos(words, nlp):
    """Original isolated-word POS policy, not context-aware POS tagging."""
    return np.array([next((t.pos_ for t in doc if t.pos_ != 'PUNCT'), 'X')
                     for doc in nlp.pipe(map(str, words))])


def linguistic_statistics(scores_list, tags_list, permutations=1000, seed=42):
    """Original pooled-word label permutation, two-sided p, BH per metric/model.

    Set seed=None for unseeded sampling. Original code had no fixed seed.
    Retain original p-value floor, rather than switch to a plus-one formula.
    """
    if permutations < 1:
        raise ValueError('permutations must be positive')
    scores = np.concatenate(scores_list, axis=1)
    tags = np.concatenate(tags_list)
    if scores.shape[1] != len(tags):
        raise ValueError('POS labels do not align with score rows')
    content, function = np.isin(tags, list(CONTENT_POS)), np.isin(tags, list(FUNCTION_POS))
    valid = content | function
    values = scores[:, valid, :]
    labels = content[valid]
    n_content = int(labels.sum())
    if not 0 < n_content < len(labels):
        raise ValueError('Both linguistic categories must have observations')

    def differences(c, f):
        cp, cr, _ = profile_fractions(np.nanmean(values[:, c, :], axis=1), nan_aware=True)
        fp, fr, _ = profile_fractions(np.nanmean(values[:, f, :], axis=1), nan_aware=True)
        return np.stack([cp-fp, cr-fr])

    observed = differences(labels, ~labels)
    hits = np.zeros_like(observed, dtype=int)
    invalid = ~np.isfinite(observed)
    rng = np.random.default_rng(seed)
    for _ in range(permutations):
        idx = rng.permutation(len(labels))
        delta = differences(idx[:n_content], idx[n_content:])
        invalid |= ~np.isfinite(delta)
        hits += np.abs(delta) >= np.abs(observed)
    if invalid.any():
        raise ValueError('Undefined permutation statistics; inspect missing score coverage')
    raw = np.maximum(hits / permutations, 1 / permutations)
    corrected = np.stack([multipletests(p, alpha=0.05, method='fdr_bh')[1] for p in raw])
    return {'prim_diff': observed[0], 'rec_diff': observed[1],
            'prim_pval': raw[0], 'rec_pval': raw[1],
            'prim_pval_fdr': corrected[0], 'rec_pval_fdr': corrected[1],
            'n_content': n_content, 'n_function': len(labels)-n_content,
            'n_excluded': len(tags)-len(labels)}
