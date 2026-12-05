"""Optional plots unique to the context-length control."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def plot_context_metrics(out):
    path=out/'context-band-metrics.csv'
    if not path.exists(): return
    data=pd.read_csv(path)
    for model,g in data[data.scope=='pooled-original'].groupby('model'):
        fig,axes=plt.subplots(1,2,figsize=(8,3.2))
        mean=g[g.layer==0].sort_values('window_words')
        axes[0].plot(mean.window_words,mean.middle_relative_importance,marker='o',label='Middle relative importance')
        axes[0].axhline(1,ls='--',lw=.8,color='gray'); axes[0].set(xlabel='Context length (words)',ylabel='Importance / uniform share')
        axes[1].plot(mean.window_words,mean.end_to_middle,marker='o',label='End / middle')
        axes[1].plot(mean.window_words,mean.start_to_middle,marker='s',label='Start / middle'); axes[1].set(xlabel='Context length (words)',ylabel='Relative importance ratio'); axes[1].legend(fontsize=8)
        fig.suptitle(f'{model} | pooled original texts'); fig.tight_layout(); fig.savefig(out/f'context-band-summary__{model}.pdf'); plt.close(fig)
        path2=out/'word-type-by-length.csv'
        if not path2.exists(): continue
        stats=pd.read_csv(path2); stats=stats[(stats.model==model)&(stats.scope=='pooled-original')&(stats.band_mode=='fixed-two')]
        if stats.empty: continue
        fig,axes=plt.subplots(1,2,figsize=(8,3.2))
        for ax,metric in zip(axes,['recency','primacy']):
            for p,rows in stats[stats.metric==metric].groupby('window_words'):
                ax.plot(rows.relative_depth,rows.delta,label=f'{p} words')
            ax.axhline(0,ls='--',color='gray',lw=.8); ax.set(xlabel='Relative layer depth',ylabel=f'{metric.title()} Δ (content − function)'); ax.legend(fontsize=8)
        fig.suptitle(f'{model} | fixed two-word bands'); fig.tight_layout(); fig.savefig(out/f'word-type-by-length__{model}.pdf'); plt.close(fig)
