import numpy as np
import pytest
from analysis.data import TextCondition, load_scores, result_path, discover, load_group
from analysis.metrics import (profile_fractions, relative_depth, context_invariance,
                              positional_profile, linguistic_statistics, assign_pos)
from analysis.run import matched_groups, main
from analysis.plots import consensus_indices


def fixture_scores(root, model='gpt-2', text=TextCondition('pieman'), window=10, layers=12):
    rng=np.random.default_rng(42)
    n=2*window+24
    arr=np.empty((layers,n,window+1),dtype=object)
    arr[:,:,0]=[f'word{i}' for i in range(n)]
    arr[:,:,1:]=rng.random((layers,n,window))
    p=result_path(root,model,text,window)
    np.save(p,arr)
    return arr,p


def test_trim_and_direction(tmp_path):
    arr,p=fixture_scores(tmp_path,window=50)
    a=load_scores(p,'gpt-2',50,'legacy-nine'); b=load_scores(p,'gpt-2',50)
    np.testing.assert_array_equal(a.scores,arr[:,9:-9,1:].astype(float))
    np.testing.assert_array_equal(b.scores,arr[:,49:-50,1:].astype(float))
    assert len(b.words)==25
    p,r,ratio=profile_fractions(np.array([[5,5,1,1,1,1,1,1,2,2]]))
    np.testing.assert_allclose([p[0],r[0],ratio[0]],[.2,.5,2.5])


def test_depth():
    assert relative_depth(12)[0]==0 and relative_depth(12)[-1]==1


def test_invariance():
    s=np.tile(np.arange(1,11,dtype=float),(12,20,1))
    r,v=context_invariance([s,s]); np.testing.assert_allclose(r,1); np.testing.assert_allclose(v,0)


def test_linguistic_reproducible():
    s=np.random.default_rng(8).random((3,30,10)); tags=np.array(['NOUN','DET']*15)
    a=linguistic_statistics([s],[tags],30,42); b=linguistic_statistics([s],[tags],30,42)
    for k in a: np.testing.assert_array_equal(a[k],b[k])
    p,r,_=profile_fractions(s[:,::2].mean(axis=1),True); fp,fr,_=profile_fractions(s[:,1::2].mean(axis=1),True)
    np.testing.assert_allclose(a['prim_diff'],p-fp); np.testing.assert_allclose(a['rec_diff'],r-fr)
    assert np.all(a['rec_pval_fdr']>=1/30)


def test_matching(tmp_path):
    t1,t2=TextCondition('pieman'),TextCondition('shapes-social')
    fixture_scores(tmp_path,text=t1); fixture_scores(tmp_path,text=t2)
    fixture_scores(tmp_path,model='llama-3.2-1b',text=t1,layers=16)
    models=('gpt-2','llama-3.2-1b'); inv=discover(tmp_path)
    assert matched_groups(inv,models,(t1,t2),10,'available')==[(models,(t1,))]
    assert len(matched_groups(inv,models,(t1,t2),10,'available',True))==2
    with pytest.raises(ValueError,match='Missing'): matched_groups(inv,models,(t1,t2),10,'error')


def test_consensus():
    d={'rec_diff':np.array([-.1,.2]),'rec_pval_fdr':np.array([.01,.01])}
    np.testing.assert_array_equal(consensus_indices({'a':d},'rec',np.array([0.,1.])),[0])


def test_full_plot_pipeline(tmp_path,monkeypatch):
    import spacy
    from types import SimpleNamespace
    class FakeNLP:
        meta={'name':'synthetic-test-only'}
        def pipe(self,words):
            for word in words: yield [SimpleNamespace(pos_='NOUN' if int(word[4:])%2==0 else 'DET')]
    monkeypatch.setattr(spacy,'load',lambda _:FakeNLP())
    for m,L in [('gpt-2',12),('llama-3.2-1b',16)]:
        for t in [TextCondition('pieman'),TextCondition('shapes-social')]: fixture_scores(tmp_path,m,t,10,L)
    main(['--models','gpt-2','llama-3.2-1b','--datasets','pieman','shapes-social','--window-words','10','--scores-dir',str(tmp_path),'--output-dir',str(tmp_path/'out'),'--permutations','5'])
    out=tmp_path/'out'/'analysis-run'
    assert len(list(out.rglob('*.pdf')))==7
    assert (out/'coverage.json').exists()
