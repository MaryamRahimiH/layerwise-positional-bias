import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from analysis.data import TextCondition,result_path,MODEL_LAYERS
from analysis.supplementary.metrics import band_metrics, regions, band_widths, normalized_grid, compare_profiles, linguistic_permutation
from analysis.supplementary.run import context_rows,main,context_analysis,model_analysis


def fixture(root,model,text,p):
    l=MODEL_LAYERS[model]; n=55; rng=np.random.default_rng(1)
    a=np.empty((l,n,p+1),dtype=object); a[:,:,0]=[f'word{i}' for i in range(n)]
    x=rng.uniform(.1,1,(l,n,p)); x/=x.sum(-1,keepdims=True)
    x[:,:p-1,:]=np.nan; x[:,-p:,:]=np.nan
    x[-1,p-1:-p,:]=0; x[-1,p-1:-p,0]=1
    a[:,:,1:]=x; np.save(result_path(root,model,text,p),a)


def test_bands():
    for p in (10,50,100,200):
        x=np.ones(p); r=band_metrics(x)
        assert r['middle_relative_importance']==pytest.approx(1)
        assert r['end_to_middle']==pytest.approx(1)
        assert r['start_to_middle']==pytest.approx(1)
    assert band_widths(np.ones(50),'fixed-two')==(2,2)
    assert band_widths(np.ones(50),'percentage')==(10,10)


def test_tv():
    x=normalized_grid([[1,0,0],[0,1,0]],np.linspace(0,1,101))
    r,tv,z=compare_profiles(x,x)
    np.testing.assert_allclose(tv,0)
    assert np.isnan(z[0]); np.testing.assert_allclose(z[1:],0)
    assert np.allclose(r[np.isfinite(r)],1)


def test_permutation():
    rng=np.random.default_rng(3); x=rng.random((3,12,10)); labels=np.arange(12)<5
    obs,p,q,z=linguistic_permutation(x,labels,(2,2),permutations=20,seed=0)
    c=x[:,labels,:].mean(1); f=x[:,~labels,:].mean(1)
    def frac(y): return np.stack([y[:,:2].sum(1),y[:,-2:].sum(1)],axis=1)/(y.sum(1)[:,None]+1e-10)
    np.testing.assert_allclose(obs,frac(c)-frac(f)); assert np.all(q>=p-1e-12)
    # Exact original null sampling, compare vectorized to direct calculation.
    rng=np.random.default_rng(0); hits=np.zeros_like(obs)
    for _ in range(20):
        idx=rng.permutation(len(labels)); null=frac(x[:,idx[:5]].mean(1))-frac(x[:,idx[5:]].mean(1)); hits+=np.abs(null)>=np.abs(obs)
    np.testing.assert_allclose(p,np.maximum(hits/20,1/20))


def test_end_to_end(tmp_path):
    root=tmp_path/'scores'; root.mkdir(); texts=[TextCondition('pieman'),TextCondition('shapes-social')]; models=['gpt-2','gpt-neo-2.7b']; windows=[10,20]
    for m in models:
        for t in texts:
            for p in windows: fixture(root,m,t,p)
    x,w=context_rows(root,models[0],texts[0],windows); assert len(w)==16; assert all(v.shape[1]==16 for v in x.values())
    base=['--models',*models,'--datasets','pieman','shapes-social','--window-words','10','20','--scores-dir',str(root),'--output-dir',str(tmp_path),'--skip-pos']
    main(['--analysis','context-length',*base]); main(['--analysis','model-similarity',*base]);
    assert (tmp_path/'context-length'/'context-band-metrics.csv').is_file()
    assert (tmp_path/'model-similarity'/'pairwise-model-similarity.csv').is_file()
    assert not json.loads((tmp_path/'model-similarity'/'coverage.json').read_text())['missing']
    class NLP:
        def pipe(self,words):
            for w in words: yield [SimpleNamespace(pos_='NOUN' if int(w[4:])%2 else 'DET')]
    from analysis.data import discover
    args=SimpleNamespace(scores_dir=root,preset=None,missing='error',permutations=5,seed=0)
    out=tmp_path/'ling'; out.mkdir(); context_analysis(args,discover(root),models,texts,windows,NLP(),out,[])
    assert (out/'word-type-by-length.csv').is_file()
    model_analysis(args,discover(root),models,texts,windows,NLP(),out,[])
    assert (out/'replication-summary.csv').is_file()
