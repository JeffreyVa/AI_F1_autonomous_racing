"""Make graphs from the comparison CSVs in results/.

    python plot_results.py

Reads results/model_comparison.csv (every model on both tracks, no noise,
the 50 evaluation episodes), results/race_comparison.csv (40 oval races vs
3011k opponents) and results/observation_cost.csv, and writes PNGs to
results/figures/.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results"
FIGURES = RESULTS / "figures"
RAYS, GRID, MUTED = "#1f6fd1", "#e07b1f", "#b8b8b8"
OK, CRASH, OFF = "#2e9e5b", "#d64545", "#e8b72f"


def read(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def short(model):
    name = model.replace("ppo_f1_agent_", "").replace("rays_", "")
    return "grid_1" if name == "road_traffic" else name.replace("road_traffic", "grid")


def order(row):
    return (row["observation"] != "rays", float(row["steps_k"]), row["model"])


def style(ax, title, ylabel=None):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=150)
    plt.close(fig)
    print("wrote", FIGURES / name)


def progress(solo):
    """Oval distance per episode against training steps, rays vs grid."""
    oval = [r for r in solo if r["track"] == "oval"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for obs, color, label in (("rays", RAYS, "Rays"), ("grid", GRID, "Grid (road_traffic)")):
        main = sorted(
            (r for r in oval if r["observation"] == obs and r["line"] in ("main", "grid")),
            key=lambda r: float(r["steps_k"]),
        )
        # Start each line at an untrained car: 0 steps, 0 km.
        ax.plot([0.0] + [float(r["steps_k"]) / 1000 for r in main],
                [0.0] + [float(r["km_per_episode"]) for r in main],
                "-o", color=color, label=label, linewidth=2)
    branches = [r for r in oval if r["line"] == "branch"]
    ax.scatter([float(r["steps_k"]) / 1000 for r in branches], [float(r["km_per_episode"]) for r in branches],
               facecolors="white", edgecolors=RAYS, linewidths=2, zorder=3, label="Rays side branches")
    best = max((r for r in oval if r["line"] != "mixed"), key=lambda r: float(r["km_per_episode"]))
    ax.set_xlim(left=0)
    ax.annotate(f"{short(best['model'])}: {float(best['km_per_episode']):.2f} km",
                (float(best["steps_k"]) / 1000, float(best["km_per_episode"])),
                xytext=(10, 6), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Training steps (millions)")
    full = max(float(r["mean_speed"]) for r in oval) * 300 / 1000
    ax.axhline(full, color="#888", linestyle="--", linewidth=1)
    ax.text(0.05, full + 0.12, f"never crashing at top speed: about {full:.1f} km", fontsize=8, color="#666")
    ax.set_ylim(0, full + 0.8)
    style(ax, "Oval: distance driven per episode (up to 300 s)", "km per episode")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "1_oval_distance.png")


def outcomes(solo):
    """How each oval episode ended, per model."""
    rows = sorted((r for r in solo if r["track"] == "oval"), key=order)
    names = [short(r["model"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(rows) + 1.2))
    left = [0.0] * len(rows)
    for field, color, label in (("finish_rate", OK, "Finished"), ("crash_rate", CRASH, "Crashed"),
                                ("off_road_rate", OFF, "Off track")):
        values = [float(r[field]) * 100 for r in rows]
        ax.barh(names, values, left=left, color=color, label=label)
        left = [a + b for a, b in zip(left, values)]
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of 50 episodes")
    style(ax, "Oval: how episodes end")
    ax.grid(axis="x", color="#e5e5e5")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.07), fontsize=9)
    save(fig, "2_oval_outcomes.png")


def monza(solo):
    """Distance per Monza episode, per model."""
    rows = sorted((r for r in solo if r["track"] == "monza"), key=order)
    names = [short(r["model"]) for r in rows]
    km = [float(r["km_per_episode"]) for r in rows]
    colors = [RAYS if r["line"] == "mixed" else MUTED for r in rows]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(rows) + 1.2))
    ax.barh(names, km, color=colors)
    for y, (value, row) in enumerate(zip(km, rows)):
        ax.text(value + 0.05, y, f"{value:.2f} km · {float(row['finish_rate']):.0%} finished",
                va="center", fontsize=8)
    ax.axvline(1.41, color="#888", linestyle="--", linewidth=1)
    ax.text(1.43, len(rows) - 0.6, "1 lap", fontsize=8, color="#666")
    ax.invert_yaxis()
    ax.set_xlim(0, max(km) * 1.45)
    ax.set_xlabel("km per episode (300 s)")
    style(ax, "Monza: only mixed-track training gets round")
    ax.grid(axis="x", color="#e5e5e5")
    ax.grid(axis="y", visible=False)
    save(fig, "3_monza_distance.png")


def race(race_rows):
    """Race results against the fixed 3011k opponents."""
    rows = sorted(race_rows, key=lambda r: float(r["steps_k"]))
    labels = [short(r["model"]).replace("best_", "") + (" (no race training)" if "best_" in r["model"] else "")
              for r in rows]
    metrics = (("finish_rate", "Finished", OK), ("win_rate", "Won", RAYS), ("crash_rate", "Crashed", CRASH))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [3, 2]})
    width = 0.26
    for i, (field, label, color) in enumerate(metrics):
        xs = [x + (i - 1) * width for x in range(len(rows))]
        values = [float(r[field]) * 100 for r in rows]
        ax.bar(xs, values, width, color=color, label=label)
        for x, v in zip(xs, values):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(rows)), labels, fontsize=8)
    ax.set_ylim(0, 105)
    style(ax, "Four-car races on the oval (40 races)", "% of races")
    ax.legend(frameon=False, fontsize=9)
    over = [float(r["overtakes_per_race"]) for r in rows]
    under = [float(r["overtaken_per_race"]) for r in rows]
    xs = range(len(rows))
    ax2.bar([x - 0.18 for x in xs], over, 0.36, color=RAYS, label="Overtakes")
    ax2.bar([x + 0.18 for x in xs], under, 0.36, color=MUTED, label="Overtaken")
    ax2.set_xticks(list(xs), [short(r["model"]).replace("best_", "") for r in rows], fontsize=8)
    style(ax2, "Passing per race")
    ax2.legend(frameon=False, fontsize=9)
    save(fig, "4_race_results.png")


def observation_cost(cost):
    """Inputs and step time per observation."""
    names = [r["observation"] for r in cost]
    colors = [RAYS if n == "rays" else GRID if n == "grid" else MUTED for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, field, title in zip(axes, ("inputs", "policy_parameters", "ms_per_step"),
                                ("Numbers per observation", "Policy parameters", "ms per step (incl. simulator)")):
        values = [float(r[field]) for r in cost]
        ax.bar(names, values, color=colors)
        for x, v in enumerate(values):
            ax.text(x, v * 1.02, f"{v:,.0f}" if v >= 10 else f"{v:.1f}", ha="center", fontsize=8)
        style(ax, title)
    save(fig, "5_observation_cost.png")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    solo = read("model_comparison.csv")
    progress(solo)
    outcomes(solo)
    monza(solo)
    race(read("race_comparison.csv"))
    observation_cost(read("observation_cost.csv"))


if __name__ == "__main__":
    main()
