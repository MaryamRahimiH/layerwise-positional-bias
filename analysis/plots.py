"""Publication-style plots, with adaptive layouts for expanded experiments."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .metrics import relative_depth

STYLE = {
    'gpt-2': ('GPT-2', (1., .5, 0.)),
    'gpt-neo-2.7b': ('GPT-Neo 2.7B', (.2, .7, .3)),
    'phi-2': ('Phi-2', (.2, .4, .8)),
    'llama-3-8b': ('Llama 3 8B', (.9, .2, .4)),
    'llama-3.2-1b': ('Llama 3.2 1B', '#8c564b'),
    'qwen-3-0.6b-base': ('Qwen 3 0.6B', '#9467bd'),
    'gemma-3-270m': ('Gemma 3 270M', '#17a2a4'),
}


def save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches='tight', transparent=True)
    plt.close(fig)


def decorate(ax):
    ax.grid(axis='y', ls='--', lw=.4, alpha=.4)
    ax.tick_params(labelsize=7, width=.5)
    for spine in ax.spines.values():
        spine.set_linewidth(.5)


def layer_profiles(profiles, title, path, legacy_axes=False):
    pairs = (max(len(p) for p in profiles.values()) + 1) // 2
    columns = min(8, pairs)
    rows = (pairs + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(max(5, columns*1.35), rows*1.7+1), squeeze=False)
    positions = np.arange(1, next(iter(profiles.values())).shape[1]+1)
    handles = []
    for model in profiles:
        label, color = STYLE[model]
        rgb = np.array(plt.matplotlib.colors.to_rgb(color))
        handles += [Line2D([], [], color=rgb+(1-rgb)*.4, label=f'{label} (odd)'),
                    Line2D([], [], color=rgb, label=f'{label} (even)')]
    for i, ax in enumerate(axes.flat):
        if i >= pairs:
            ax.axis('off'); continue
        for model, p in profiles.items():
            color = np.array(plt.matplotlib.colors.to_rgb(STYLE[model][1]))
            for offset in (0, 1):
                l = 2*i+offset
                if l >= len(p):
                    continue
                c = color+(1-color)*.4 if offset == 0 else color
                y = p[l, ::-1]  # chronological for figure; stored array is newest first
                ax.plot(positions, y, color=c, lw=1.4, marker='o' if len(positions)<=10 else None, ms=2)
                if legacy_axes:
                    cap = .35 if i//columns == 0 else .15
                    clipped = y > cap
                    ax.scatter(positions[clipped], np.full(clipped.sum(), cap), marker=(3,1,0), s=15, color=c, zorder=4)
                    ax.set_ylim(0,cap)
        if not legacy_axes:
            ax.set_ylim(bottom=0)
        ax.set_title(f'L{2*i+1}–{2*i+2}', fontsize=8)
        if i//columns == rows-1: ax.set_xlabel('Word position', fontsize=8)
        if i%columns == 0: ax.set_ylabel('Conductance', fontsize=8)
        decorate(ax)
    fig.suptitle(title, fontsize=11)
    fig.legend(handles=handles, loc='lower center', ncol=min(4,len(handles)), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0,.07+ .035*((len(handles)+3)//4),1,.92))
    save(fig,path)


def depth_plot(metrics, fields, labels, title, path, legacy_axes=False):
    fig, axes = plt.subplots(len(fields), 1, sharex=True, squeeze=False,
                             figsize=(4.4, 2.1*len(fields)+.45))
    for i,(field, label) in enumerate(zip(fields, labels)):
        ax=axes[i,0]
        for model, values in metrics.items():
            y=values[field]
            ax.plot(relative_depth(len(y)), y, marker='o', ms=3, lw=1.4,
                    label=STYLE[model][0], color=STYLE[model][1])
        ax.set_ylabel(label, fontsize=9)
        ax.set_xlim(0,1.02)
        if legacy_axes:
            limits={'correlation':(.993,1.0001),'recency':(.2,1.05),'primacy':(0,.4)}
            if field in limits: ax.set_ylim(*limits[field])
        decorate(ax)
        if len(fields)>1: ax.text(.02,.96,f'({chr(97+i)})',transform=ax.transAxes,va='top',fontsize=8,fontweight='bold')
    axes[0,0].legend(fontsize=7, ncol=2)
    axes[-1,0].set_xlabel('Relative layer depth', fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    save(fig,path)


def consensus_indices(stats, metric, grid):
    """Nearest actual layer must be significant and have expected sign in every included model."""
    mask=np.ones(len(grid),dtype=bool)
    for data in stats.values():
        delta=data[f'{metric}_diff']
        idx=np.abs(relative_depth(len(delta))[:,None]-grid).argmin(axis=0)
        sign=delta[idx]<0 if metric=='rec' else delta[idx]>0
        mask &= (data[f'{metric}_pval_fdr'][idx]<.05)&sign
    return np.flatnonzero(mask)


def linguistic_plot(stats, title, path, legacy_axes=False):
    grid=np.linspace(0,1,100)
    fig, axes=plt.subplots(1,2,figsize=(7.4,3.2))
    for ax, metric, label in zip(axes, ('rec','prim'), ('Recency','Primacy')):
        curves=[]
        for model,data in stats.items():
            v=data[f'{metric}_diff']; y=np.interp(grid,relative_depth(len(v)),v)
            curves.append(y); ax.plot(grid,y,color=STYLE[model][1],lw=1,alpha=.55)
        mean=np.mean(curves,axis=0); sd=np.std(curves,axis=0)
        ax.fill_between(grid,mean-sd,mean+sd,color='#95a5a6',alpha=.18)
        ax.plot(grid,mean,color='#2c3e50',lw=2.2)
        ax.axhline(0,color='#666666',ls='--',lw=.9)
        if legacy_axes: ax.set_ylim(*((-.155,.040) if metric=='rec' else (-.022,.072)))
        lo,hi=ax.get_ylim(); y=lo+.05*(hi-lo) if metric=='rec' else hi-.05*(hi-lo)
        idx=consensus_indices(stats,metric,grid)
        ax.scatter(grid[idx],np.full(len(idx),y),color='#1f4e79',marker='_',s=40)
        ax.set_xlim(0,1); ax.set_xlabel('Relative layer depth')
        ax.set_ylabel(f'Δ {label}\n(Content − Function)'); decorate(ax)
    handles=[Line2D([],[],color='#2c3e50',lw=2,label='Mean ± 1 SD'),
             Line2D([],[],color='#1f4e79',marker='_',lw=0,label='All included models: FDR p < .05, expected sign')]
    handles += [Line2D([],[],color=STYLE[m][1],label=STYLE[m][0]) for m in stats]
    fig.legend(handles=handles,loc='lower center',ncol=3,fontsize=7,frameon=False)
    fig.suptitle(title,fontsize=10)
    fig.tight_layout(rect=(0,.20,1,.92)); save(fig,path)
