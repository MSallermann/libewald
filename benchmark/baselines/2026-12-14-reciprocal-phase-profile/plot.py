"""Render phase attribution and the width/compiler controls from raw samples."""
from pathlib import Path
import csv
from statistics import mean, median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).parent

def load(name):
    with (ROOT/name).open() as stream:
        return list(csv.DictReader(stream))

def value(rows, precision, phase, variant, statistic=mean):
    return statistic(float(r['milliseconds']) for r in rows
                     if r['precision']==precision and r['experiment']=='shared'
                     and r['phase']==phase and r['variant']==variant)

phases = ['assignment','forward_fft','modes','inverse_fft','interpolation','other']
labels = ['Assignment + clear','Forward FFT','Reciprocal maps','Inverse FFT','Interpolation','Other']
colors = ['#4c78a8','#72b7b2','#b279a2','#f2cf5b','#f58518','#bab0ac']
fig, axes = plt.subplots(2,2,figsize=(10,8))
for row,threads in enumerate((1,4)):
    rows=load(f'native-{threads}-threads.csv')
    for col,precision in enumerate(('float','double')):
        ax=axes[row,col]
        bottom=np.zeros(2)
        for phase,label,color in zip(phases,labels,colors):
            heights=[value(rows,precision,phase,v) for v in ('scalar','stencil')]
            ax.bar(['Ordinary','Highway'],heights,bottom=bottom,label=label,color=color)
            bottom+=heights
        for x,total in enumerate(bottom):ax.text(x,total,f'{total:.2f} ms',ha='center',va='bottom')
        ax.set_ylim(0,max(bottom)*1.12)
        ax.set_title(f'{precision}, {threads} OpenMP thread(s)')
        ax.set_ylabel('Mean reciprocal-stage time (ms)')
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
handles,legend_labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,legend_labels,loc='lower center',ncol=3,fontsize=9)
fig.suptitle('Actual PME pipeline, shared plan/workspace\n4096 sources · rank-5 symmetric derivative bundle · 32³ mesh · cubic spline')
fig.tight_layout(rect=(0,.08,1,.93));fig.savefig(ROOT/'phase-breakdown.png',dpi=150);plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(11,5))
native=load('native-1-threads.csv');noauto=load('no-autovec-1-threads.csv')
x=np.arange(2);width=.35
for offset,rows,label in [(-width/2,native,'Ordinary gather: GCC auto-vectorized'),(width/2,noauto,'Ordinary gather: auto-vectorization disabled')]:
    ratios=[value(rows,p,'interpolation','scalar',median)/value(rows,p,'interpolation','stencil',median) for p in ('float','double')]
    axes[0].bar(x+offset,ratios,width,label=label)
axes[0].set_xticks(x,['float','double']);axes[0].set_ylabel('Ordinary / Highway gather time')
axes[0].set_title('Compiler control, one thread')
axes[0].legend(fontsize=8, loc='upper center', bbox_to_anchor=(.5,-.12))
for offset,build,label in [(-width/2,'native','Double: 4 lanes (256 bits)'),(width/2,'128','Double: 2 lanes (128 bits)')]:
    ratios=[]
    for threads in (1,4):
        rows=load(f'{build}-{threads}-threads.csv')
        ratios.append(value(rows,'double','interpolation','scalar',median)/value(rows,'double','interpolation','stencil',median))
    axes[1].bar(x+offset,ratios,width,label=label)
axes[1].set_xticks(x,['1 thread','4 threads']);axes[1].set_ylabel('Ordinary / Highway gather time')
axes[1].set_title('Width control, double precision');axes[1].legend(fontsize=8, loc='upper center', bbox_to_anchor=(.5,-.12))
for ax in axes:
    ax.axhline(1,color='gray',linewidth=.8);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Same CPU: Intel i7-10750H, GCC 13, AVX2 — not a cross-architecture comparison')
fig.tight_layout(rect=(0,.08,1,.95));fig.savefig(ROOT/'controls.png',dpi=150);plt.close(fig)
