"""Supplementary metrics. Numeric position zero is nearest the prediction."""
import numpy as np
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

BANDS = {'start': (0., .05), 'early': (.05, .20), 'middle': (.20, .80),
         'late': (.80, .95), 'end': (.95, 1.)}


def correlation(a, b, minimum=2):
    a, b = np.asarray(a), np.asarray(b)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if len(a) < minimum or np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def band_metrics(profile):
    """Original floor/ceil band rule: may overlap for short windows."""
    p = np.asarray(profile)[::-1]; n = len(p); total = np.sum(p)
    if not np.isfinite(total) or total <= 0:
        raise ValueError('Undefined positional profile')
    row = {}
    for name, (a, b) in BANDS.items():
        lo = max(0, min(int(np.floor(a*n)), n-1))
        hi = max(lo+1, min(int(np.ceil(b*n)), n))
        row[name+'_relative_importance'] = float(p[lo:hi].sum()/total/((hi-lo)/n))
        row[name+'_first_position'] = lo+1; row[name+'_last_position'] = hi
    middle = max(row['middle_relative_importance'], 1e-9)
    row['end_to_middle'] = row['end_relative_importance']/middle
    row['start_to_middle'] = row['start_relative_importance']/middle
    return row


def regions(profile):
    """Original descriptive trough/ramp/boundary heuristic, nearest-first."""
    p = np.asarray(profile); n = len(p)
    m = int(np.nanargmin(p[1:]))+2; trough = p[m-1]
    boundary = next((d for d in range(m+1,n+1) if p[d-1]>1.25*trough and np.all(p[d-1:]>trough)), n+1)
    ramp = next((max(1,d-1) for d in range(1,m+1) if p[d-1]<=5*trough),max(1,m-1))
    return m, float(trough), ramp, boundary


def band_widths(profile, mode):
    n = len(profile)
    if mode == 'percentage': return (max(1,int(.2*n)),)*2
    if mode == 'fixed-two': return (min(2,n),)*2
    if mode != 'data-dependent': raise ValueError(mode)
    m, _, ramp, boundary = regions(profile)
    return ramp, max(1,n-boundary+1 if boundary<=n else 2)


def linguistic_permutation(scores, labels, widths, permutations=1000, seed=0, rule='floor'):
    """Original label shuffling with bounded memory and explicit p-value convention."""
    x=np.asarray(scores); labels=np.asarray(labels,dtype=bool); nc=int(labels.sum()); w=len(labels)
    if not 0<nc<w or x.shape[1]!=w: raise ValueError('Both aligned POS groups required')
    kr,kp=widths
    def contrast(c,f):
        def fractions(p):
            den=np.nansum(p,axis=-1)+1e-10
            return np.stack([np.nansum(p[...,:kr],axis=-1)/den,np.nansum(p[...,-kp:],axis=-1)/den],axis=-1)
        return fractions(c)-fractions(f)
    def mean(a,b):
        return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)
    l,_,p=x.shape
    flat=np.nan_to_num(x,nan=0.).transpose(1,0,2).reshape(w,l*p)
    valid=np.isfinite(x).transpose(1,0,2).reshape(w,l*p).astype(float)
    total=flat.sum(0); counts=valid.sum(0)
    def delta(mask):
        s=mask@flat; c=mask@valid
        cp=mean(s,c).reshape(-1,l,p); fp=mean(total-s,counts-c).reshape(-1,l,p)
        if np.any(np.all(~np.isfinite(cp),axis=-1)|np.all(~np.isfinite(fp),axis=-1)):
            raise ValueError('No observations in a permutation group/layer')
        return contrast(cp,fp)
    obs=delta(labels.astype(float)[None,:])[0]; rng=np.random.default_rng(seed)
    hits=np.zeros_like(obs,dtype=int); nulls=[]
    for start in range(0,permutations,32):
        masks=np.zeros((min(32,permutations-start),w))
        for mask in masks: mask[rng.permutation(w)[:nc]]=1
        null=delta(masks); nulls.append(null)
        hits+=(np.abs(null)>=np.abs(obs)[None,:,:]-(1e-12 if rule=='plus-one' else 0)).sum(0)
    raw=(hits+1)/(permutations+1) if rule=='plus-one' else np.maximum(hits/permutations,1/permutations)
    q=np.column_stack([multipletests(raw[:,i],method='fdr_bh')[1] for i in range(2)])
    null=np.concatenate(nulls); sd=null.std(0)
    z=np.divide(obs-null.mean(0),sd,out=np.full_like(obs,np.nan),where=sd>0)
    return obs,raw,q,z


def normalized_grid(profiles, grid):
    x=np.asarray(profiles,float)
    if not np.isfinite(x).all() or np.any(x < -1e-10) or np.any(x.sum(-1)<=0):
        raise ValueError('Expected finite nonnegative profiles of positive mass')
    x=np.maximum(x,0); x=x/x.sum(-1,keepdims=True)
    return np.stack([np.interp(grid,np.linspace(0,1,len(x)),x[:,p]) for p in range(x.shape[1])],axis=-1)


def compare_profiles(a,b):
    r=np.array([correlation(x,y) for x,y in zip(a,b)])
    tv=.5*np.abs(a-b).sum(-1)
    aa,bb=a[:,1:],b[:,1:]; sa,sb=aa.sum(-1),bb.sum(-1)
    ok=(sa>1e-8)&(sb>1e-8); zoom=np.full(len(a),np.nan)
    zoom[ok]=.5*np.abs(aa[ok]/sa[ok,None]-bb[ok]/sb[ok,None]).sum(-1)
    return r,tv,zoom
