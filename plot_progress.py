"""
Plot the learning curve of a training run.

Usage:
    python plot_progress.py                      # latest run in ./runs
    python plot_progress.py runs/ppo_carracing_YYYYmmdd_HHMMSS

Reads   <run>/train_episodes.csv  (every training episode, true game score)
        <run>/eval_scores.csv     (periodic deterministic evaluation, true game score)
Writes  <run>/learning_curve.png
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SOLVED_SCORE = 900

# Reference palette (light mode)
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
TRAIN = "#2a78d6"  
EVAL = "#eb6834"  
THRESHOLD = "#8c8b86"


def _read_csv(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0].keys()}


def _rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    out = np.empty_like(x)
    csum = np.cumsum(np.insert(x, 0, 0.0))
    for i in range(len(x)):
        lo = max(0, i + 1 - window)
        out[i] = (csum[i + 1] - csum[lo]) / (i + 1 - lo)
    return out


def plot_run(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    train = _read_csv(run_dir / "train_episodes.csv")
    evals = _read_csv(run_dir / "eval_scores.csv")

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_SECONDARY,
                         "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY})
    fig, ax = plt.subplots(figsize=(11, 6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    if train:
        t, s = train["timestep"], train["score"]
        ax.scatter(t, s, s=6, color=TRAIN, alpha=0.15, linewidths=0, label="_nolegend_")
        window = max(10, min(100, len(s) // 10))
        rm = _rolling_mean(s, window)
        ax.plot(t, rm, color=TRAIN, linewidth=2, label=f"Training episodes ({window}-episode average)")
        ax.annotate(f"{rm[-1]:.0f}", (t[-1], rm[-1]), xytext=(8, -10), textcoords="offset points",
                    va="top", color=TEXT_PRIMARY, fontsize=9)

    if evals:
        t, m, sd = evals["timestep"], evals["mean_score"], evals["std_score"]
        ax.fill_between(t, m - sd, m + sd, color=EVAL, alpha=0.15, linewidth=0)
        ax.plot(t, m, color=EVAL, linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.5,
                label="Evaluation (deterministic policy, mean ± 1 std)")
        best = int(np.argmax(m))
        ax.annotate(f"best eval {m[best]:.0f}", (t[best], m[best]), xytext=(0, 14), textcoords="offset points",
                    ha="center", va="bottom", color=TEXT_PRIMARY, fontsize=9,
                    arrowprops=dict(arrowstyle="-", color=TEXT_SECONDARY, linewidth=0.8))

    ax.axhline(SOLVED_SCORE, color=THRESHOLD, linestyle="--", linewidth=1.2)
    ax.text(0.005, SOLVED_SCORE, f" solved ({SOLVED_SCORE})", transform=ax.get_yaxis_transform(),
            va="bottom", ha="left", color=TEXT_SECONDARY, fontsize=9)

    ax.set_xlabel("Environment steps (agent decisions)")
    ax.set_ylabel("Game score (true CarRacing reward)")
    ax.set_title("PPO on CarRacing-v3: learning progress", loc="left", color=TEXT_PRIMARY, fontsize=13, pad=12)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v / 1e6:.1f}M" if v >= 1e6 else f"{v / 1e3:.0f}k"))
    if train or evals:
        ax.legend(loc="upper left", bbox_to_anchor=(0, 0.93), frameon=False, labelcolor=TEXT_PRIMARY)

    out = run_dir / "learning_curve.png"
    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    return out


def latest_run(runs_root: Path = Path(__file__).parent / "runs") -> Path:
    runs = sorted(p for p in runs_root.glob("*") if p.is_dir())
    if not runs:
        sys.exit(f"No runs found in {runs_root}")
    return runs[-1]


if __name__ == "__main__":
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_run()
    print(f"Saved {plot_run(run)}")
