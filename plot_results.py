"""Generate Snake AI figures. Run from the repository root."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'

def read(name):
    with (RESULTS / name).open(newline='') as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]

def save(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=200, bbox_inches='tight')
    plt.close(fig)

def main():
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for version in (1, 2, 3):
        rows = read(f'training_history_v{version}.csv')
        ax.plot([r['episode'] for r in rows], [r['average_score'] for r in rows], label=f'V{version}', linewidth=1.3)
    ax.set(title='Training learning curves', xlabel='Training episode', ylabel='Rolling mean score (100 episodes)')
    ax.legend(); ax.grid(alpha=.2); save(fig, 'learning_curves.png')

    fig, ax = plt.subplots(figsize=(7, 4.5))
    scores = [0.1357, 0.0282, 26.8863, 54.8559]
    bars = ax.bar(['Random', 'V1', 'V2', 'V3'], scores)
    ax.bar_label(bars, labels=[f'{v:.4f}' for v in scores], padding=4)
    ax.set(title='Greedy evaluation: architecture comparison', ylabel='Mean score', ylim=(0, 63))
    ax.text(.5, -.15, '10,000 episodes per agent; 1,000-step cap. Reported benchmark results.', transform=ax.transAxes, ha='center', fontsize=9)
    save(fig, 'architecture_comparison.png')

    rows = read('epsilon_experiment.csv')
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([r['epsilon']*100 for r in rows], [r['average_score'] for r in rows], marker='o')
    for r in rows:
        ax.annotate(f"{r['average_score']:.2f}", (r['epsilon']*100,r['average_score']), xytext=(0,8), textcoords='offset points', ha='center')
    ax.set(title='Frozen V3: sensitivity to exploration', xlabel='Epsilon (%)', ylabel='Mean score', ylim=(0,65), xticks=[0,1,5,10]); ax.grid(alpha=.2)
    ax.text(.5,-.18,'200 episodes per setting; 1,000-step cap.',transform=ax.transAxes,ha='center',fontsize=9)
    save(fig,'epsilon_sensitivity.png')

    fig, ax = plt.subplots(figsize=(7, 4.5))
    rates = [2938,3892.71,1700.89]
    bars = ax.bar(['V1','V2','V3'], rates)
    ax.bar_label(bars, labels=[f'{v:,.0f}' for v in rates], padding=4)
    ax.set(title='CPU smoke-test throughput', ylabel='Environment steps per second', ylim=(0,4500))
    ax.text(.5,-.15,'Previously reported smoke-test timings; V1 approximate.',transform=ax.transAxes,ha='center',fontsize=9)
    save(fig,'training_throughput.png')

if __name__ == '__main__':
    main()
