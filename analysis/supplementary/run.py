"""Rebuttal quantifications from saved word-position scores; no model extraction."""
import argparse
from itertools import combinations
from pathlib import Path
import json
import warnings
import numpy as np
from scipy.stats import spearmanr
from analysis.data import (MODEL_LAYERS, MAIN_MODELS, DATASETS, TextCondition, discover,
                           load_scores, result_path)
from analysis.metrics import assign_pos, CONTENT_POS, FUNCTION_POS, relative_depth
from analysis.run import write_csv, NARRATIVE
from .metrics import (band_metrics, regions, band_widths, correlation, linguistic_permutation,
                      normalized_grid, compare_profiles)

NEW_MODELS=('qwen-3-0.6b-base','gemma-3-270m')
GRID=np.linspace(0,1,101)


def average(x):
    return float(np.nanmean(x)) if np.isfinite(x).any() else float('nan')


def select_rows(group):
    """Match occurrence order exactly. Never align by repeated word identity alone."""
    ref=next(iter(group.values())).words
    if any(not np.array_equal(v.words,ref) for v in group.values()):
        raise ValueError('Word sequences differ; resolve input alignment before comparison')
    keep=np.logical_and.reduce([np.isfinite(v.scores).all(axis=(0,2)) for v in group.values()])
    if not keep.any(): raise ValueError('No jointly finite word rows')
    return {k:v.scores[:,keep,:] for k,v in group.items()},ref[keep]


def context_rows(root, model, text, windows, legacy=False):
    # Load original full transcript arrays directly, then align the same occurrences.
    # Prior loader validates metadata/layer count on the exact same files.
    group={}
    for p in windows:
        path=result_path(root,model,text,p)
        load_scores(path,model,p,'full-context')
        a=np.load(path,allow_pickle=True)
        group[p]=(a[0,:,0].astype(str),a[:,:,1:].astype(float))
    ref=max((v[0] for v in group.values()),key=len)
    offsets={}
    for p,(w,x) in group.items():
        if np.array_equal(w,ref): offsets[p]=0; continue
        hits=[i for i in range(len(ref)-len(w)+1) if np.array_equal(ref[i:i+len(w)],w)]
        if len(hits)!=1: raise ValueError('Cannot uniquely align full word sequences across windows')
        offsets[p]=hits[0]
    lo=max(offsets[p]+p-1 for p in windows)
    hi=min(offsets[p]+len(group[p][0])-p for p in windows)
    if legacy:
        # Original matched branch: leading max(P), trailing nine. Partial rows permitted.
        lo=max(max(offsets.values()),max(windows),9)
        hi=min(min(offsets[p]+len(group[p][0]) for p in windows),len(ref)-9)
    if hi<=lo: raise ValueError('No common full-context rows across lengths')
    values={p:x[:,lo-offsets[p]:hi-offsets[p],:] for p,(_,x) in group.items()}
    if legacy: keep=np.ones(hi-lo,dtype=bool)
    else: keep=np.logical_and.reduce([np.isfinite(x).all(axis=(0,2)) for x in values.values()])
    if not keep.any(): raise ValueError('No common finite rows across lengths')
    return {p:x[:,keep,:] for p,x in values.items()},ref[lo:hi][keep]


def tags_for(words,nlp):
    tags=assign_pos(words,nlp); valid=np.isin(tags,list(CONTENT_POS|FUNCTION_POS))
    return valid,np.isin(tags[valid],list(CONTENT_POS))


def context_analysis(args,inventory,models,texts,windows,nlp,out,coverage):
    bands=[]; geometry=[]; trends=[]; invariance=[]; linguistic=[]; trajectories=[]; consensus=[]; curve_summary=[]
    for model in models:
        eligible=[t for t in texts if all((model,t,p) in inventory for p in windows)]
        coverage.append(dict(analysis='context-length',model=model,windows=windows,eligible=[t.label for t in eligible],missing=[t.label for t in texts if t not in eligible]))
        if not eligible: continue
        data={}; tagdata={}
        for t in eligible:
            try:
                x,w=context_rows(args.scores_dir,model,t,windows,args.preset=='rebuttal')
            except ValueError as e:
                if args.preset or args.missing=='error': raise
                coverage.append(dict(analysis='context-length',model=model,text=t.label,skipped=str(e))); continue
            if nlp is not None:
                keep,labels=tags_for(w,nlp); tagdata[t]=labels
                x={p:v[:,keep,:] for p,v in x.items()}
            data[t]=x
            coverage.append(dict(analysis='context-length',model=model,text=t.label,word_rows=next(iter(x.values())).shape[1],pos_filtered=nlp is not None))
        intact=[t for t in data if t.condition=='original']
        scopes=[(t.label,[t]) for t in intact]
        if intact: scopes.append(('pooled-original',intact))
        scopes += [(t.label,[t]) for t in data if t.condition=='scrambled']
        for scope,group in scopes:
            profile_by_p={}; curve_by_mode={}; depth_curves={}
            for p in windows:
                x=np.concatenate([data[t][p] for t in group],axis=1)
                if x.shape[1]==0: continue
                pl=np.nanmean(x,axis=1); prof=np.nanmean(pl,axis=0); profile_by_p[p]=pl
                base=dict(model=model,scope=scope,window_words=p,n_words=x.shape[1])
                for layer,pr in [(0,prof),*enumerate(pl,1)]:
                    bands.append(dict(**base,layer=layer,**band_metrics(pr)))
                    m,trough,ramp,boundary=regions(pr)
                    last=boundary-1 if boundary<=p else p
                    geometry.append(dict(**base,layer=layer,trough_input_position=p-m+1,trough_importance=trough,peak_to_trough=float(np.nanmax(pr)/trough) if trough>0 else np.nan,recency_ramp_words=ramp,boundary_words=p-boundary+1,middle_words=max(0,last-ramp),boundary_mass_fraction=float(np.nansum(pr[boundary-1:])/np.nansum(pr)),middle_mass_fraction=float(np.nansum(pr[ramp:last])/np.nansum(pr)),recency_mass_fraction=float(np.nansum(pr[:ramp])/np.nansum(pr))))
                _,_,ramp,boundary=regions(prof); last=boundary-1 if boundary<=p else p
                k=max(1,int(.2*last)); total=np.nansum(pl[:,:last],axis=1)+1e-12
                rec=np.nansum(pl[:,:ramp],axis=1)/total; prim=np.nansum(pl[:,last-k:last],axis=1)/total
                depth_curves[p]=(rec,prim)
                for name,curve in [('recency',rec),('primacy',prim)]:
                    trends.append(dict(**base,metric=name,first_layer=curve[0],last_layer=curve[-1],pearson_depth=correlation(np.arange(len(curve)),curve),correlation_with_shortest=correlation(depth_curves[windows[0]][0 if name=='recency' else 1],curve)))
                if nlp is None or any(t.condition!='original' for t in group): continue
                labels=np.concatenate([tagdata[t] for t in group])
                if not labels.any() or labels.all(): continue
                for mode in ('percentage','fixed-two','data-dependent'):
                    widths=band_widths(prof,mode)
                    obs,raw,q,z=linguistic_permutation(x,labels,widths,args.permutations,args.seed)
                    curve_by_mode[mode,p]=(obs,q)
                    for l,d in enumerate(relative_depth(len(obs))):
                        for i,name in enumerate(('recency','primacy')):
                            linguistic.append(dict(**base,band_mode=mode,metric=name,recency_words=widths[0],primacy_words=widths[1],layer=l+1,relative_depth=d,delta=obs[l,i],p_raw=raw[l,i],p_fdr=q[l,i],z=z[l,i],content_words=int(labels.sum()),function_words=int((~labels).sum())))
            for mode in ('percentage','fixed-two','data-dependent'):
                if not all((mode,p) in curve_by_mode for p in windows): continue
                obs=np.stack([curve_by_mode[mode,p][0] for p in windows]); q=np.stack([curve_by_mode[mode,p][1] for p in windows]); keep=np.any(np.abs(obs)>1e-12,axis=(0,2))
                for i,name in enumerate(('recency','primacy')):
                    direction=(-1,1)[i]; y=obs[:,:,i]; sign=(direction*y>0); sig=sign&(q[:,:,i]<.05)
                    for l in range(y.shape[1]):
                        consensus.append(dict(model=model,scope=scope,band_mode=mode,metric=name,layer=l+1,relative_depth=relative_depth(y.shape[1])[l],mean_delta=y[:,l].mean(),sd_delta=y[:,l].std(),all_lengths_significant=bool(sig[:,l].all()),all_lengths_expected_direction=bool(sign[:,l].all()),mean_sd_expected_direction=bool(direction*y[:,l].mean()>y[:,l].std())))
                    for a,b in combinations(range(len(windows)),2):
                        u,v=y[a,keep],y[b,keep]; r=correlation(u,v); rho=spearmanr(u,v).statistic if len(u)>1 and np.isfinite(r) else np.nan
                        trajectories.append(dict(model=model,scope=scope,band_mode=mode,metric=name,window_a=windows[a],window_b=windows[b],layers=int(keep.sum()),pearson=r,spearman=rho))
                    for j,p in enumerate(windows):
                        curve_summary.append(dict(model=model,scope=scope,band_mode=mode,metric=name,window_words=p,mean_delta=y[j].mean(),expected_significant_layers=int(sig[j].sum()),layers=y.shape[1]))
        # Cross-text robustness, boundary estimated on the same pooled original sample.
        if intact:
            for p in windows:
                prof=np.nanmean(np.concatenate([data[t][p] for t in intact],axis=1),axis=(0,1)); _,_,_,boundary=regions(prof); last=min(p,boundary-1)
                for a,b in combinations(data,2):
                    x=np.nanmean(data[a][p],axis=1); y=np.nanmean(data[b][p],axis=1)
                    for l,(u,v) in enumerate(zip(x,y),1):
                        for region,end in [('full',p),('boundary-excluded',last)]:
                            uu,vv=u[:end],v[:end]; pos=(uu>0)&(vv>0)
                            invariance.append(dict(model=model,window_words=p,text_a=a.label,text_b=b.label,region=region,layer=l,pearson=correlation(uu,vv,4),log_pearson=correlation(np.log(uu[pos]),np.log(vv[pos]),4)))
    robustness_summary=[]
    keys={(r['model'],r['window_words'],r['text_a'],r['text_b'],r['region']) for r in invariance}
    for model,p,a,b,region in sorted(keys):
        group=[r for r in invariance if (r['model'],r['window_words'],r['text_a'],r['text_b'],r['region'])==(model,p,a,b,region)]
        for metric in ('pearson','log_pearson'):
            v=np.array([r[metric] for r in group]); v=v[np.isfinite(v)]
            robustness_summary.append(dict(model=model,window_words=p,text_a=a,text_b=b,region=region,metric=metric,valid_layers=len(v),minimum=float(v.min()) if len(v) else np.nan,median=float(np.median(v)) if len(v) else np.nan,mean=average(v)))
    write_csv(out/'context-robustness-summary.csv',robustness_summary)
    for name,rows in [('context-band-metrics',bands),('context-profile-geometry',geometry),('context-depth-trends',trends),('context-robustness',invariance),('word-type-by-length',linguistic),('word-type-trajectory-similarity',trajectories),('word-type-consensus',consensus),('word-type-summary',curve_summary)]: write_csv(out/(name+'.csv'),rows)


def model_analysis(args,inventory,models,texts,windows,nlp,out,coverage):
    pair_rows=[]; depth_rows=[]; summaries=[]; baseline=[]; new_summary=[]; diagnostics=[]; replication=[]; replication_layers=[]
    for p in windows:
        # Separate per-text comparisons from pooled comparisons using an identical cohort.
        cohorts=[]
        for t in texts:
            ms=[m for m in models if (m,t,p) in inventory]
            coverage.append(dict(analysis='model-similarity',window_words=p,text=t.label,available=ms,missing=[m for m in models if m not in ms]))
            if len(ms)>=2: cohorts.append((t.label,ms,[t]))
        ms=[m for m in models if any((m,t,p) in inventory for t in texts)]
        shared=[t for t in texts if all((m,t,p) in inventory for m in ms)]
        if len(ms)>=2 and shared: cohorts.append(('pooled-common-texts',ms,shared))
        for scope,ms,ts in cohorts:
            # Rebuttal preset uses the original six-model common finite row filter.
            if args.preset=='rebuttal' and scope!='pooled-common-texts': continue
            aligned={m:[] for m in ms}; profiles={m:[] for m in ms}; xs={m:[] for m in ms}; ws=[]
            for t in ts:
                group={m:load_scores(result_path(args.scores_dir,m,t,p),m,p,'legacy-nine' if args.preset else 'full-context') for m in ms}
                x,w=select_rows(group); ws.append(w)
                for m in ms:
                    pr=x[m].mean(1); profiles[m].append(pr); xs[m].append(x[m]); aligned[m].append(normalized_grid(pr,GRID))
                    final=pr[-1]/pr[-1].sum(); good=np.allclose(final,np.eye(1,p,0)[0],atol=1e-4)
                    diagnostics.append(dict(model=m,scope=scope,text=t.label,window_words=p,word_rows_before=len(group[m].words),joint_finite_words=len(w),final_recent=final[0],final_layer_expected=bool(good)))
                    if not good: warnings.warn(f'{m} {t.label}: final layer not concentrated on most recent position')
            meta=dict(scope=scope,window_words=p,texts=';'.join(t.label for t in ts),cohort_models=';'.join(ms))
            current=[]
            for a,b in combinations(ms,2):
                r,tv,z=map(np.stack,zip(*(compare_profiles(u,v) for u,v in zip(aligned[a],aligned[b]))))
                row=dict(**meta,model_a=a,model_b=b,pearson=average(r),tv=average(tv),early_tv=average(tv[:,GRID<1/3]),middle_tv=average(tv[:,(GRID>=1/3)&(GRID<2/3)]),late_tv=average(tv[:,GRID>=2/3]),non_recent_tv=average(z)); current.append(row); pair_rows.append(row)
                for i,d in enumerate(GRID):
                    depth_rows.append(dict(**meta,model_a=a,model_b=b,relative_depth=d,pearson=average(r[:,i]),full_tv=average(tv[:,i]),non_recent_tv=average(z[:,i]),non_recent_valid_texts=int(np.isfinite(z[:,i]).sum())))
            keys=['pearson','tv','early_tv','middle_tv','late_tv','non_recent_tv']
            orig=[r for r in current if r['model_a'] in MAIN_MODELS and r['model_b'] in MAIN_MODELS]
            if orig:
                for key in keys:
                    values=np.array([r[key] for r in orig]); valid=values[np.isfinite(values)]
                    baseline.append(dict(**meta,metric=key,original_pairs=len(orig),mean=average(values),minimum=valid.min() if len(valid) else np.nan,maximum=valid.max() if len(valid) else np.nan))
            for m in NEW_MODELS:
                g=[r for r in current if (r['model_a']==m and r['model_b'] in MAIN_MODELS) or (r['model_b']==m and r['model_a'] in MAIN_MODELS)]
                if not g: continue
                new_summary.append(dict(**meta,model=m,original_models_compared=len(g),**{k:average(np.array([r[k] for r in g])) for k in keys}))
                for d in GRID:
                    subset=[r for r in depth_rows if r['scope']==scope and r['window_words']==p and r['relative_depth']==d and ((r['model_a']==m and r['model_b'] in MAIN_MODELS) or (r['model_b']==m and r['model_a'] in MAIN_MODELS))]
                    for k in ('full_tv','non_recent_tv'):
                        candidates=[r for r in subset if np.isfinite(r[k])]
                        best=min((r[k] for r in candidates),default=np.nan)
                        close=[r['model_b'] if r['model_a']==m else r['model_a'] for r in candidates if np.isclose(r[k],best,atol=1e-8)]
                        summaries.append(dict(**meta,model=m,relative_depth=d,metric=k,closest_original_models=';'.join(close),distance=best))
            # Rebuttal scalar summaries of original metrics, without duplicate plots.
            natural=[i for i,t in enumerate(ts) if t.condition=='original']
            for m in ms:
                ps=np.stack(profiles[m]); L=ps.shape[1]; dep=relative_depth(L); k=max(1,int(.2*p)); mean=ps.mean(0); den=mean.sum(-1); rec=mean[:,:k].sum(-1)/den; prim=mean[:,-k:].sum(-1)/den
                rr=np.array([[correlation(u,v) for u,v in zip(ps[i],ps[j])] for i,j in combinations(range(len(ts)),2)])
                rn=np.array([[correlation(u[1:],v[1:]) for u,v in zip(ps[i],ps[j])] for i,j in combinations(range(len(ts)),2)])
                ctrl=[(i,j) for i,j in combinations(range(len(ts)),2) if {ts[i],ts[j]}=={TextCondition('pieman'),TextCondition('pieman','scrambled')}]
                cr=np.array([correlation(u,v) for u,v in zip(ps[ctrl[0][0]],ps[ctrl[0][1]])]) if ctrl else np.full(L,np.nan)
                row=dict(**meta,model=m,layers=L,mean_cross_text_r=average(rr),min_layer_mean_r=float(np.min(np.nanmean(rr,axis=0))) if rr.size else np.nan,mean_pieman_scrambled_r=average(cr),mean_r_no_recent_nonfinal=average(rn[:,:-1]) if rn.size else np.nan,recency_depth_rho=spearmanr(dep,rec).statistic,primacy_depth_rho=spearmanr(dep,prim).statistic,recency_increases=int((np.diff(rec)>0).sum()),recency_transitions=L-1,nonfinal_layers=L-1)
                obs=q=None
                if nlp is not None and natural:
                    words=np.concatenate([ws[i] for i in natural]); keep,labels=tags_for(words,nlp)
                    if labels.any() and not labels.all():
                        obs,raw,q,_=linguistic_permutation(np.concatenate([xs[m][i] for i in natural],axis=1)[:,keep,:],labels,(k,k),args.permutations,args.seed,rule='plus-one')
                row.update(rec_negative_layers=int((obs[:-1,0]<0).sum()) if obs is not None else np.nan,rec_negative_sig=int(((obs[:-1,0]<0)&(q[:-1,0]<.05)).sum()) if obs is not None else np.nan,prim_positive_layers=int((obs[:-1,1]>0).sum()) if obs is not None else np.nan,prim_positive_sig=int(((obs[:-1,1]>0)&(q[:-1,1]<.05)).sum()) if obs is not None else np.nan,mean_rec_delta=average(obs[:-1,0]) if obs is not None else np.nan,mean_prim_delta=average(obs[:-1,1]) if obs is not None else np.nan)
                replication.append(row)
                for l in range(L):
                    replication_layers.append(dict(**meta,model=m,layer=l+1,relative_depth=dep[l],recency=rec[l],primacy=prim[l],mean_r=average(rr[:,l]) if rr.size else np.nan,pieman_scrambled_r=cr[l],mean_r_no_recent=average(rn[:,l]) if rn.size else np.nan,rec_delta=obs[l,0] if obs is not None else np.nan,prim_delta=obs[l,1] if obs is not None else np.nan,rec_q=q[l,0] if q is not None else np.nan,prim_q=q[l,1] if q is not None else np.nan))
    for name,rows in [('pairwise-model-similarity',pair_rows),('depthwise-model-similarity',depth_rows),('closest-original-model',summaries),('original-model-variability',baseline),('new-model-comparison',new_summary),('model-diagnostics',diagnostics),('replication-summary',replication),('replication-layer-metrics',replication_layers)]: write_csv(out/(name+'.csv'),rows)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis',choices=['context-length','model-similarity'],required=True)
    p.add_argument('--preset',choices=['rebuttal'])
    p.add_argument('--models',nargs='+',choices=list(MODEL_LAYERS))
    p.add_argument('--datasets',nargs='+',default=None)
    p.add_argument('--condition',choices=['original','scrambled','both'],default=None)
    p.add_argument('--window-words',nargs='+',type=int)
    p.add_argument('--scores-dir',type=Path,default=Path('results/conductance'))
    p.add_argument('--output-dir',type=Path,default=Path('results/supplementary'))
    p.add_argument('--run-name',default=None)
    p.add_argument('--missing',choices=['error','available'],default='error')
    p.add_argument('--permutations',type=int,default=1000); p.add_argument('--seed',type=int,default=0)
    p.add_argument('--skip-pos',action='store_true',help='Run descriptive metrics without linguistic tests; context profiles then include all words (not the rebuttal estimator)')
    p.add_argument('--figures',action='store_true',help='Optional unique context-length summary figures; no duplicate main-paper plots')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args(argv)
    if args.permutations<1: p.error('Positive permutation count required')
    inv=discover(args.scores_dir)
    if args.preset:
        if any(x is not None for x in (args.models,args.datasets,args.condition,args.window_words)): p.error('Preset cannot be combined with overrides')
        models=['gpt-2'] if args.analysis=='context-length' else list(MAIN_MODELS+NEW_MODELS)
        texts=list(NARRATIVE); windows=[10,50,100,200] if args.analysis=='context-length' else [10]
    else:
        models=args.models or list(MODEL_LAYERS); windows=sorted(args.window_words or ([10,50,100,200] if args.analysis=='context-length' else [10]))
        ds=sorted({t.dataset for _,t,_ in inv}) if args.datasets==['all'] else args.datasets or DATASETS
        conditions=['original','scrambled'] if args.condition=='both' else [args.condition or 'original']
        texts=[TextCondition(d,c) for d in ds for c in conditions]
    if len(set(models))!=len(models) or len(set(texts))!=len(texts) or len(set(windows))!=len(windows) or any(w<2 for w in windows): p.error('Unique models, texts and windows >=2 required')
    missing=[dict(model=m,text=t.label,window_words=w) for m in models for t in texts for w in windows if (m,t,w) not in inv]
    present=[dict(model=m,text=t.label,window_words=w) for m in models for t in texts for w in windows if (m,t,w) in inv]
    plan=dict(analysis=args.analysis,preset=args.preset,models=models,texts=[t.label for t in texts],window_words=windows,present=present,missing=missing,seed=args.seed,permutations=args.permutations,pos_filtered_context_profiles=not args.skip_pos,context_alignment='legacy matched rows' if args.preset else 'jointly finite complete-context rows')
    if args.dry_run: print(json.dumps(plan,indent=2)); return
    if missing and (args.missing=='error' or args.preset): raise ValueError('Missing requested scores; use --dry-run to inspect or explicitly select --missing available for expanded analyses')
    if not present: raise ValueError('No saved scores match the selection')
    if args.run_name and (Path(args.run_name).name!=args.run_name or args.run_name in ('.','..')): p.error('Invalid run name')
    out=args.output_dir/(args.run_name or args.analysis); out.mkdir(parents=True,exist_ok=False)
    nlp=None
    if not args.skip_pos:
        import spacy
        nlp=spacy.load('en_core_web_sm'); plan['spacy_version']=spacy.__version__; plan['spacy_model_version']=nlp.meta.get('version')
    coverage=[]
    (context_analysis if args.analysis=='context-length' else model_analysis)(args,inv,models,texts,windows,nlp,out,coverage)
    plan['coverage']=coverage
    (out/'coverage.json').write_text(json.dumps(plan,indent=2)+'\n')
    if not list(out.glob('*.csv')): warnings.warn('No comparable groups; inspect coverage.json')
    if args.figures and args.analysis=='context-length':
        from .plots import plot_context_metrics
        plot_context_metrics(out)
    print(f'Finished: {out.name}')


if __name__=='__main__': main()
