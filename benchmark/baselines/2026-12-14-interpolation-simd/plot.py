"""Plot measured interpolation and PME speedups against the number of sources."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent

def rows(name):
    with (ROOT / name).open() as stream:
        return list(csv.DictReader(stream))

def series(data, filters, variant):
    selected = [r for r in data if all(r[k] == str(v) for k,v in filters.items())]
    scalar = {int(r['sources']): float(r['milliseconds']) for r in selected if r['variant']=='scalar'}
    other = {int(r['sources']): float(r['milliseconds']) for r in selected if r['variant']==variant}
    counts = sorted(scalar)
    return counts, [scalar[n]/other[n] for n in counts]

for threads in (1,4):
    data = rows(f'gather-{threads}-threads.csv')
    fig,axes = plt.subplots(2,2,figsize=(10,7),sharex=True)
    for row,precision in enumerate(('float','double')):
        for col,order in enumerate((4,6)):
            ax=axes[row,col]
            for components,color in ((1,'tab:blue'),(10,'tab:orange')):
                for variant,style in (('stencil','-'),('particles','--')):
                    x,y=series(data,dict(precision=precision,order=order,components=components),variant)
                    ax.plot(x,y,style,marker='o',color=color,label=f'{components} components, {variant}')
            ax.axhline(1,color='gray',linewidth=.8)
            ax.set_title(f'{precision}, spline order {order}')
            ax.set_xscale('log',base=2);ax.grid(alpha=.2)
            if col==0:ax.set_ylabel('Scalar time / SIMD time')
            if row==1:ax.set_xlabel('Number of sources')
    axes[0,0].legend(fontsize=8)
    fig.suptitle(f'Mesh interpolation including stencil preparation — {threads} thread(s), 32³ mesh')
    fig.tight_layout();fig.savefig(ROOT/f'gather-{threads}-threads.png',dpi=150);plt.close(fig)

    data=rows(f'pme-{threads}-threads.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True)
    for ax,precision in zip(axes,('float','double')):
        for stage,color in (('reciprocal','tab:blue'),('complete','tab:orange')):
            for variant,style in (('stencil','-'),('particles','--')):
                x,y=series(data,dict(precision=precision,stage=stage),variant)
                ax.plot(x,y,style,marker='o',color=color,label=f'{stage}, {variant}')
        ax.axhline(1,color='gray',linewidth=.8);ax.set_title(precision)
        ax.set_xscale('log',base=2);ax.set_xlabel('Number of sources');ax.grid(alpha=.2)
    axes[0].set_ylabel('Scalar interpolation time / SIMD interpolation time\n(entire measured stage)')
    axes[0].legend(fontsize=8)
    fig.suptitle(f'Rank-5 symmetric bundle PME — {threads} thread(s), 32³ mesh, order 4')
    fig.tight_layout();fig.savefig(ROOT/f'pme-{threads}-threads.png',dpi=150);plt.close(fig)
