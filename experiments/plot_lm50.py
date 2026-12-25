"""Render the observed LM50 training and validation curves, including partial runs."""

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ARMS = {
    'A': ('Ordinary training', '#304F72', 'o'),
    'B': ('Programmed seed', '#BD631F', 's'),
    'C': ('Seed + gradient norms', '#764BA7', '^'),
    'D': ('Seed + full gradients', '#008574', 'D'),
}


def draw_splits(root, logs):
    """Researcher view. The private test is a single point once scores have been locked."""
    score_path = root / 'scores.json'
    scores = json.loads(score_path.read_text())['arms'] if score_path.exists() else {}
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.967, top=0.78, bottom=0.14, hspace=0.34, wspace=0.1)
    fig.text(0.09, 0.927, 'Next-token loss by split', fontsize=22, weight='bold', color='#14283E')
    fig.text(0.967, 0.938, 'FineWeb-Edu    /    50.33M parameters', fontsize=11,
             ha='right', color='#40566F')
    styles = {'Training · trailing 50 updates': ('#7195B2', None),
              'Private validation': ('#14283E', 'o'),
              'Feedback after decision': ('#BF6615', '^'),
              'Final test': ('#00795B', 'D')}
    handles = [Line2D([0], [0], color=c, marker=m, markersize=6, linewidth=2 if i < 2 else 0, label=k)
               for i, (k, (c, m)) in enumerate(styles.items()) if i != 3 or scores]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.077, 0.9), ncol=4,
               frameon=False, fontsize=10)
    (train, _), (val, _), (feedback, _), (test, _) = styles.values()
    for ax, (a, (name, _, _)) in zip(axes.flat, ARMS.items()):
        ax.set_title(a + '   ' + name, loc='left', color='#233D54', fontsize=12, fontweight='bold', pad=10)
        ax.spines[['top', 'left', 'right']].set_visible(False)
        ax.spines['bottom'].set_color('#BCCBDC')
        ax.tick_params(length=0, pad=7, labelsize=9.5, colors='#40566F')
        ax.grid(axis='y', color='#DFE8ED', lw=0.8)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if a not in logs:
            continue
        log = logs[a]
        rows = log['train']
        if len(rows) >= 100:
            smooth = np.convolve([r['nats'] for r in rows], np.ones(50)/50, mode='valid')
            ax.plot([r['step']*0.032768 for r in rows[99:]], smooth[50:], color=train, lw=2.2)
        v = log['validation'][1:]
        ax.plot([r['tokens']/1e6 for r in v], [r['nats'] for r in v], color=val, marker='o', ms=3, lw=1)
        for edit in log['interventions']:
            ax.plot(edit['step']*0.032768, edit['after'], '^', color=feedback, ms=7, zorder=3)
        if a in scores:
            ax.plot(v[-1]['tokens']/1e6, scores[a]['test_nats'], 'D', color=test, ms=7, zorder=4)
            ax.text(0.98, 0.84, f"Test   {scores[a]['test_nats']:.4f}", transform=ax.transAxes,
                    ha='right', fontsize=10.5, color=test, weight='bold')
    axes[0, 0].set_xlim(0, 136)
    fig.supxlabel('Student training tokens (millions)', y=0.073, color='#40566F', fontsize=10.5)
    fig.supylabel('Mean loss (nats per token)', x=0.023, color='#40566F', fontsize=10.5)
    fig.text(0.09, 0.023, 'Showing updates 100 onward. Only C and D have feedback pauses. '
             'The test set is scored once per final checkpoint.', color='#53697B', fontsize=9.5)
    tmp = root / 'splits.tmp.png'
    fig.savefig(tmp, dpi=145, facecolor='white')
    plt.close(fig)
    tmp.replace(root / 'splits.png')


def draw(root: Path):
    logs = {a: json.loads((root/a/'log.json').read_text()) for a in ARMS if (root/a/'log.json').exists()}
    if 'A' not in logs or len(logs['A']['validation']) < 2:
        return
    draw_splits(root, logs)
    reference = {r['step']: r['nats'] for r in logs['A']['validation']}
    fig, (upper, lower) = plt.subplots(2, 1, figsize=(11.8, 7.2), sharex=True,
                                     gridspec_kw={'height_ratios': [2.2, 1]})
    fig.subplots_adjust(left=0.107, right=0.965, top=0.744, bottom=0.14, hspace=0.16)
    fig.text(0.107, 0.933, 'WEIGHTSMITH    /    EXPERIMENT 01', fontsize=10, color='#166F67', weight='bold')
    fig.text(0.107, 0.874, 'Learning curves on FineWeb-Edu', color='#14283E', fontsize=23, weight='bold')
    fig.text(0.965, 0.936, '50.33M parameters    ·    12,288 tokens in vocabulary', ha='right', color='#53697B', fontsize=10)
    complete = sum(bool(log.get('finished')) for log in logs.values())
    steps = '   ·   '.join(f"{a}  {row['validation'][-1]['step']:,}" for a,row in logs.items())
    label = f'Updates     {steps}' if complete < 4 else '4,000 updates per run'
    fig.text(0.965, 0.877, label, ha='right', color='#53697B', fontsize=10)
    handles = []
    for a,(name,color,marker) in ARMS.items():
        current = logs.get(a)
        handles.append(Line2D([0], [0], color=color if current else '#B1BCC3',
                              lw=2, marker=marker, markersize=5, label=a+'   '+name))
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.098,0.844), ncol=4,
               fontsize=10.2, frameon=False, columnspacing=2.45)
    special = len(logs) > 1
    if all(a in logs for a in 'BCD'):
        overlap = 0
        for rows in zip(*(logs[a]['validation'] for a in 'BCD')):
            if len({r['nats'] for r in rows}) != 1:
                break
            overlap = rows[0]['step']
        if overlap:
            fig.text(0.107, 0.758, f'B, C and D overlap exactly through update {overlap:,}.',
                     color='#40566F', fontsize=10)
    largest = 0
    for a, log in logs.items():
        _, color, marker = ARMS[a]
        rows = [r for r in log['validation'] if r['step']]
        if not rows:
            continue
        tokens = [r['tokens']/1e6 for r in rows]
        nats = [r['nats'] for r in rows]
        largest = max(largest,tokens[-1])
        upper.plot(tokens,nats,color=color,marker=marker,ms=4,lw=1.9,alpha=0.95)
        if special and a != 'A':
            common = [r for r in rows if r['step'] in reference]
            diffs = [r['nats'] - reference[r['step']] for r in common]
            lower.plot([r['tokens']/1e6 for r in common],diffs,color=color,lw=1.6,marker=marker,ms=3)
        elif not special:
            train = log['train']
            x = [r['step']*0.032768 for r in train]
            y = [r['nats'] for r in train]
            lower.plot(x,y,color='#9FB7CB',lw=0.65,alpha=0.8)
            if len(y) >= 20:
                lower.plot(x[19:],np.convolve(y,np.ones(20)/20,mode='valid'),color=color,lw=1.6)
        for edit in log['interventions']:
            if not edit['changes']:
                continue
            for ax in (upper,lower):
                ax.axvline(edit['step']*0.032768, color=color,lw=1,ls=':',alpha=0.78)
    if special:
        lower.axhline(0,color=ARMS['A'][1],lw=1.2)
        lower.set_ylabel('Difference vs A\n(nats per token)')
        note='Below zero beats A at equal training tokens. Dotted vertical lines mark committed interventions.'
    else:
        lower.set_ylabel('Training loss\n(nats per token)')
        note='The thin training curve shows individual updates. The darker curve averages the last 20 updates.'
    upper.set_ylabel('Validation loss\n(nats per token)')
    for ax in (upper,lower):
        ax.spines[['top','left','right']].set_visible(False)
        ax.spines['bottom'].set_color('#B7C7D4')
        ax.grid(axis='y',color='#DFE8ED',lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=7,labelsize=9.5,colors='#40566F')
        ax.yaxis.set_major_locator(MaxNLocator(5 if ax is upper else 4))
        ax.yaxis.label.set_color('#40566F')
        ax.yaxis.label.set_size(10)
    lower.set_xlim(0,largest*1.025)
    lower.set_xlabel('Student training tokens (millions)',labelpad=9,color='#40566F')
    fig.text(0.107,0.023,'Showing updates 100 onward. '+note,fontsize=9.5,color='#53697B')
    tmp=root/'curves.tmp.png'
    fig.savefig(tmp,dpi=155,facecolor='white')
    plt.close(fig)
    tmp.replace(root/'curves.png')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--watch", action="store_true")
    args = ap.parse_args()
    prev = None
    while True:
        signature = tuple(p.stat().st_mtime_ns for p in sorted(args.out.glob('?/log.json')))
        if prev != signature:
            draw(args.out)
            prev = signature
        if not args.watch or (args.out/'completed').exists():
            break
        time.sleep(15)
