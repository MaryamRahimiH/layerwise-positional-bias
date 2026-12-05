"""Run main-paper metrics and visualizations from standardized saved scores."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .data import MAIN_MODELS, MODEL_LAYERS, DATASETS, TextCondition, discover, load_group
from .metrics import positional_profile, context_invariance, profile_fractions, assign_pos, linguistic_statistics, relative_depth
from .plots import layer_profiles, depth_plot, linguistic_plot

ANALYSES=('profiles','invariance','primacy-recency','linguistic')
NARRATIVE=(TextCondition('pieman'),TextCondition('shapes-social'),TextCondition('pieman','scrambled'))


def write_csv(path, rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def layer_rows(metrics):
    return [dict(model=model,layer=i+1,relative_depth=float(d),**{k:float(v[i]) for k,v in values.items()})
            for model,values in metrics.items() for i,d in enumerate(relative_depth(len(next(iter(values.values())))))]


def matched_groups(inventory, models, texts, window, missing, per_text=False):
    """Strict or explicit complete-case comparison; never pool unmatched text sets."""
    available={m:{t for t in texts if (m,t,window) in inventory} for m in models}
    absent=[f'{m}: {t.label}' for m in models for t in texts if t not in available[m]]
    if absent and missing=='error': raise ValueError('Missing score files:\n  '+'\n  '.join(absent))
    if per_text:
        return [(tuple(m for m in models if t in available[m]),(t,)) for t in texts if any(t in available[m] for m in models)]
    if missing=='available':
        models=tuple(m for m in models if available[m])
        if not models: return []
        texts=tuple(t for t in texts if all(t in available[m] for m in models))
    return [(tuple(models),tuple(texts))] if models and texts else []


def run_group(args, analysis, models, texts, window, group_dir, trim, nlp):
    group_dir.mkdir(parents=True,exist_ok=False)
    group=load_group(args.scores_dir,models,texts,window,trim)
    info={'analysis':analysis,'models':list(models),'texts':[vars(t) for t in texts],
          'window_words':window,'boundary_trim':trim,'relative_depth':'(layer-1)/(L-1)',
          'permutations':args.permutations if analysis=='linguistic' else None,
          'seed':args.seed if analysis=='linguistic' else None,
          'spacy_model':nlp.meta if analysis=='linguistic' else None,
          'missing_score_fraction':{m:{t.label:float(np.isnan(group[m][t].scores).mean()) for t in texts} for m in models}}
    (group_dir/'run-metadata.json').write_text(json.dumps(info,indent=2)+'\n')
    title=f'{window}-word contexts | {len(models)} model(s), {len(texts)} text condition(s)'
    if analysis=='profiles':
        rows=[]
        for text in texts:
            profiles={m:positional_profile(group[m][text].scores) for m in models}
            layer_profiles({m:p[0] for m,p in profiles.items()},f'{text.label} | {window} words',group_dir/f'positional-profiles__{text.dataset}__{text.condition}.pdf',args.legacy_axes)
            for m,(avg,sd) in profiles.items():
                for l in range(len(avg)):
                    for p in range(window):
                        rows.append(dict(model=m,dataset=text.dataset,condition=text.condition,layer=l+1,relative_depth=float(relative_depth(len(avg))[l]),distance_from_prediction=p+1,context_position=window-p,mean=float(avg[l,p]),std=float(sd[l,p])))
        write_csv(group_dir/'positional-profiles.csv',rows)
    elif analysis=='invariance':
        metrics={}
        for m in models:
            r,v=context_invariance([group[m][t].scores for t in texts]); metrics[m]={'correlation':r,'between_story_ratio':v}
        write_csv(group_dir/'context-invariance.csv',layer_rows(metrics))
        depth_plot(metrics,['correlation'],['Cross-text correlation'],title,group_dir/'cross-text-consistency.pdf',args.legacy_axes)
        depth_plot(metrics,['between_story_ratio'],['Between-text variance ratio'],title,group_dir/'between-text-variance.pdf',args.legacy_axes)
    elif analysis=='primacy-recency':
        metrics={}; summaries=[]
        for m in models:
            template=np.nanmean([positional_profile(group[m][t].scores)[0] for t in texts],axis=0)
            p,r,ratio=profile_fractions(template); metrics[m]={'primacy':p,'recency':r,'recency_primacy_ratio':ratio}
            L=len(p)
            for name,a,b in [('early',0,L//3),('middle',L//3,2*L//3),('late',2*L//3,L)]:
                if b>a: summaries.append(dict(model=m,group=name,first_layer=a+1,last_layer=b,primacy=float(p[a:b].mean()),recency=float(r[a:b].mean()),recency_primacy_ratio=float(ratio[a:b].mean())))
            summaries.append(dict(model=m,group='all',first_layer=1,last_layer=L,primacy=float(p.mean()),recency=float(r.mean()),recency_primacy_ratio=float(ratio.mean())))
        write_csv(group_dir/'primacy-recency.csv',layer_rows(metrics)); write_csv(group_dir/'layer-group-summary.csv',summaries)
        write_csv(group_dir/'peak-layers.csv',[dict(model=m,peak_primacy_layer=int(np.argmax(v['primacy']))+1,peak_primacy=float(np.max(v['primacy'])),peak_recency_layer=int(np.argmax(v['recency']))+1,peak_recency=float(np.max(v['recency']))) for m,v in metrics.items()])
        depth_plot(metrics,['recency','primacy'],['Recency fraction','Primacy fraction'],title,group_dir/'primacy-recency.pdf',args.legacy_axes)
        depth_plot(metrics,['recency_primacy_ratio'],['Recency / primacy'],title,group_dir/'recency-primacy-ratio.pdf')
    else:
        tags=[assign_pos(group[models[0]][t].words,nlp) for t in texts]
        stats={m:linguistic_statistics([group[m][t].scores for t in texts],tags,args.permutations,args.seed) for m in models}
        write_csv(group_dir/'linguistic-categories.csv',layer_rows({m:{k:v for k,v in d.items() if isinstance(v,np.ndarray)} for m,d in stats.items()}))
        write_csv(group_dir/'category-counts.csv',[{'model':m,**{k:v for k,v in d.items() if k.startswith('n_')}} for m,d in stats.items()])
        linguistic_plot(stats,title,group_dir/'linguistic-categories.pdf',args.legacy_axes)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis',nargs='+',choices=ANALYSES,default=list(ANALYSES))
    p.add_argument('--models',nargs='+',choices=list(MODEL_LAYERS))
    p.add_argument('--datasets',nargs='+',help='Dataset IDs, or all (discover saved results)')
    p.add_argument('--window-words',nargs='+',type=int,default=None)
    p.add_argument('--condition',choices=['original','scrambled','both'],default=None)
    p.add_argument('--scope',choices=['pooled','per-text','both'],default='pooled')
    p.add_argument('--missing',choices=['error','available'],default='error',help='available explicitly uses matched common texts, dropping models with no data')
    p.add_argument('--preset',choices=['source-main','source-linguistic-50'],help='Active notebook configurations; not verified final paper settings')
    p.add_argument('--trim',choices=['full-context','legacy-nine'])
    p.add_argument('--legacy-axes',action='store_true')
    p.add_argument('--permutations',type=int,default=1000); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--scores-dir',type=Path,default=Path('results/conductance'))
    p.add_argument('--output-dir',type=Path,default=Path('results/analysis'))
    p.add_argument('--run-name',default='analysis-run',help='Unique directory name; existing runs are never overwritten')
    p.add_argument('--dry-run',action='store_true'); args=p.parse_args(argv)
    if Path(args.run_name).name!=args.run_name or args.run_name in ('.','..',''): p.error('run-name must be a directory name')
    if args.preset and any(x is not None for x in (args.models,args.datasets,args.window_words,args.condition)): p.error('Preset cannot be combined with model/text/window overrides')
    if args.permutations<1: p.error('Positive permutation count required')
    inventory=discover(args.scores_dir)
    if args.preset=='source-main':
        models=MAIN_MODELS; texts=NARRATIVE; windows=[10]; analyses=[a for a in args.analysis if a!='linguistic']; trim=args.trim or 'legacy-nine'
    elif args.preset=='source-linguistic-50':
        models=MAIN_MODELS[:3]; texts=NARRATIVE[:2]; windows=[50]; analyses=['linguistic']; trim=args.trim or 'legacy-nine'
    else:
        models=tuple(args.models or MODEL_LAYERS); windows=args.window_words or [10,50,100,200]; analyses=args.analysis; trim=args.trim or 'full-context'
        ids=tuple(sorted({t.dataset for _,t,_ in inventory})) if args.datasets==['all'] else tuple(args.datasets or DATASETS)
        conds=['original','scrambled'] if args.condition=='both' else [args.condition or 'original']
        texts=tuple(TextCondition(d,c) for d in ids for c in conds)
    if any(w<2 for w in windows): p.error('Use windows of at least two words')
    if len(set(models))!=len(models) or len(set(texts))!=len(texts) or len(set(windows))!=len(windows): p.error('Duplicate selections')
    plans=[]; skipped=[]
    for w in windows:
        for analysis in analyses:
            # Context invariance inherently needs multiple conditions. Linguistic comparisons default to natural text only.
            selected=tuple(t for t in texts if analysis!='linguistic' or t.condition=='original')
            scopes=['pooled','per-text'] if args.scope=='both' else [args.scope]
            if analysis=='invariance': scopes=['pooled']
            # Profile plots are already produced for each text, use per-text grouping for maximal coverage when available.
            if analysis=='profiles' and args.missing=='available': scopes=['per-text']
            for scope in scopes:
                groups=matched_groups(inventory,models,selected,w,args.missing,scope=='per-text')
                if not groups: skipped.append(f'{w} words / {analysis} / {scope}: no matched data')
                for i,(ms,ts) in enumerate(groups):
                    if analysis=='invariance' and len(ts)<2:
                        skipped.append(f'{w} words / invariance: fewer than two shared conditions'); continue
                    plans.append((analysis,ms,ts,w,f'{w}-words/{analysis}/{scope}-{i+1:02d}'))
    for analysis,ms,ts,w,folder in plans:
        print(f'{folder}: {", ".join(ms)} | {", ".join(t.label for t in ts)} | {trim}')
    for message in skipped: print('SKIP:',message)
    if not plans: p.error('No runnable analyses; check score files and selections')
    if args.dry_run: return
    nlp=None
    if any(x[0]=='linguistic' for x in plans):
        import spacy
        nlp=spacy.load('en_core_web_sm')
    root=args.output_dir/args.run_name; root.mkdir(parents=True,exist_ok=False)
    (root/'coverage.json').write_text(json.dumps({'requested_models':models,'requested_texts':[vars(t) for t in texts],'requested_windows':windows,'skipped':skipped,'groups':[{'analysis':a,'models':ms,'texts':[vars(t) for t in ts],'window':w,'directory':f} for a,ms,ts,w,f in plans]},indent=2)+'\n')
    for a,ms,ts,w,f in plans: run_group(args,a,ms,ts,w,root/f,trim,nlp)

if __name__=='__main__': main()
