"""Graphs for the real-size tracks (Monza, Silverstone, Shanghai, Spa, and the
held-out Hungaroring).

    python plot_real_tracks.py

6_real_tracks_progress.png: km driven per episode against training steps, for
every model evaluated on the real-size tracks (results/training_log.csv, 50
episodes per track, no noise). Steps before 4.5M were on the oval and the
quarter-size Monza (other charts), so the axis starts at 4.5M. The line follows the chain of runs that led to
the final model; grey dots are runs that were rolled back.

7_final_model_tracks.png: the final model on each track, from the 200-episode
re-test on fresh seeds (results/final_model_retest.csv): how episodes ended,
and km driven per episode.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results"
FIGURES = RESULTS / "figures"
TRAINING_TRACKS = ("monza", "silverstone", "shanghai", "spa")
HELD_OUT = "hungaroring"
TRACK_NAMES = {
    "monza": "Monza",
    "silverstone": "Silverstone",
    "shanghai": "Shanghai",
    "spa": "Spa",
    "hungaroring": "Hungaroring\n(never trained on)",
}
FINAL_MODEL = "ppo_f1_agent_sliced_rays_8591k_r150_p10_lr3e-5_n0.34_g0.995_rs"
SERIES_1, SERIES_2, MUTED = "#257de0", "#f47230", "#b8b8b8"
FINISHED, OFF_ROAD, CRASH = "#008a17", "#f2a600", "#ec4647"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
FULL_EPISODE_KM = 10.5  # 300 s at about 35 m/s

# The chain of runs that led to the final model, with what changed in each.
# 4528k is the model before the real-size tracks (60 m rays); its numbers come
# from the "before" evaluation of the first real-size run, which wasn't logged
# as its own row.
START = {
    "steps_k": 4528,
    "label": "start: 60 m rays",
    "train": (9.10 + 9.06 + 9.50 + 5.61) / 4,
    "held_out": 8.72,
}
LINEAGE = [
    ("ppo_f1_agent_rays_5036k_rays150_lr1e-4", "150 m rays"),
    ("ppo_f1_agent_rays_5544k_r150_p10_lr5e-5_n0.3", "steering input,\nthrottle noise 0.3"),
    ("ppo_f1_agent_sliced_rays_6052k_r150_p10_lr5e-5_n0.31", "sliced rays"),
    ("ppo_f1_agent_sliced_rays_6560k_r150_p10_lr5e-5_n0.3_g0.995", "gamma 0.995"),
    ("ppo_f1_agent_sliced_rays_7068k_r150_p10_lr5e-5_n0.32_g0.995", ""),
    ("ppo_f1_agent_sliced_rays_7576k_r150_p10_lr3e-5_n0.33_g0.995_rs", "random starts"),
    ("ppo_f1_agent_sliced_rays_8083k_r150_p10_lr3e-5_n0.33_g0.995_rs", "Monza 40%"),
    (FINAL_MODEL, "final model"),
]


def read(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=TEXT)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_2)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=TEXT_2)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", FIGURES / name)


def real_track_models():
    """{snapshot: {"steps_k", "train", "held_out"}} for every model evaluated on
    all five real-size tracks; train = mean km/episode over the training tracks."""
    by_model = {}
    for row in read("training_log.csv"):
        by_model.setdefault(row["snapshot"], {})[row["track"]] = row
    models = {}
    for snapshot, rows in by_model.items():
        if not all(track in rows for track in (*TRAINING_TRACKS, HELD_OUT)):
            continue
        km = {track: float(rows[track]["det_km_per_episode"]) for track in rows}
        models[snapshot] = {
            "steps_k": float(rows[HELD_OUT]["steps_k"]),
            "train": sum(km[t] for t in TRAINING_TRACKS) / len(TRAINING_TRACKS),
            "held_out": km[HELD_OUT],
        }
    return models


def progress():
    models = real_track_models()
    chain = [START] + [dict(models[name], label=label) for name, label in LINEAGE]
    on_chain = {name for name, _ in LINEAGE}
    dead_ends = [m for name, m in models.items() if name not in on_chain]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.axhline(FULL_EPISODE_KM, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(4.4, FULL_EPISODE_KM + 0.15, "a full 300 s episode ≈ 10.5 km", color=TEXT_2, fontsize=9)
    ax.scatter(
        [m["steps_k"] / 1000 for m in dead_ends], [m["train"] for m in dead_ends],
        s=36, facecolor="white", edgecolor=MUTED, linewidth=1.5, zorder=2,
        label="rolled-back runs (training tracks)",
    )
    x = [m["steps_k"] / 1000 for m in chain]
    ax.plot(x, [m["held_out"] for m in chain], color=SERIES_2, linewidth=2, zorder=3,
            marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.5,
            label="Hungaroring (never trained on)")
    ax.plot(x, [m["train"] for m in chain], color=SERIES_1, linewidth=2, zorder=4,
            marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5,
            label="training tracks (average of 4)")
    # What changed at each step, in the empty band under the lines, joined to
    # its point by a faint guide (heights alternate so labels never collide).
    labelled = [(xi, m) for xi, m in zip(x, chain) if m["label"]]
    for k, (xi, m) in enumerate(labelled):
        label_y = 2.6 if k % 2 == 0 else 1.2
        ax.plot([xi, xi], [label_y + 0.55, min(m["train"], m["held_out"]) - 0.25],
                color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)), zorder=1)
        ax.text(xi, label_y, m["label"], ha="center", va="bottom", fontsize=8.5, color=TEXT,
                fontweight="bold" if m["label"] == "final model" else "normal")
    ax.set_xlim(4.35, 9.3)
    ax.set_ylim(0, 11.5)
    ax.set_xticks([4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}M")
    ax.grid(axis="y", color=GRID)
    style(ax, "Km driven per episode vs. training steps, real-size F1 tracks",
          "training steps", "km per episode (no noise)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=9)
    ax.text(0, -0.24, "50 evaluation episodes per track per model. Episodes end at the first crash or off-track, "
            "or after 300 s.", transform=ax.transAxes, fontsize=8.5, color=TEXT_2)
    save(fig, "6_real_tracks_progress.png")


def final_model():
    rows = {row["track"]: row for row in read("final_model_retest.csv")}
    tracks = [*TRAINING_TRACKS, HELD_OUT]
    episodes = int(rows[tracks[0]]["episodes"])
    names = [TRACK_NAMES[t] for t in tracks]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})

    y = list(range(len(tracks)))[::-1]
    start = [0.0] * len(tracks)
    for key, color, label in (
        ("finish_rate", FINISHED, "finished (300 s)"),
        ("off_road_rate", OFF_ROAD, "left the track"),
        ("crash_rate", CRASH, "crashed"),
    ):
        share = [float(rows[t][key]) * 100 for t in tracks]
        left.barh(y, share, left=start, color=color, height=0.6, label=label,
                  edgecolor="white", linewidth=2)
        for yi, s, value in zip(y, start, share):
            if value >= 6:
                left.text(s + value / 2, yi, f"{value:.0f}%", ha="center", va="center",
                          fontsize=9, color="white" if key != "off_road_rate" else TEXT,
                          fontweight="bold")
        start = [s + v for s, v in zip(start, share)]
    left.set_yticks(y, names)
    left.set_xlim(0, 100)
    left.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    style(left, "How episodes ended")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, frameon=False, fontsize=9)

    km = [float(rows[t]["km_per_episode"]) for t in tracks]
    right.barh(y, km, color=SERIES_1, height=0.6)
    for yi, value in zip(y, km):
        right.text(value + 0.15, yi, f"{value:.1f} km", va="center", fontsize=9, color=TEXT, zorder=3,
                   bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    right.axvline(FULL_EPISODE_KM, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    right.set_yticks(y, [""] * len(tracks))
    right.set_xlim(0, 12)
    right.grid(axis="x", color=GRID)
    style(right, "Km driven per episode")
    right.text(FULL_EPISODE_KM, len(tracks) - 0.45, "full episode", ha="center", fontsize=8, color=TEXT_2)

    fig.suptitle(f"Final model (8591k, sliced rays) on each track: {episodes} episodes per track, no noise",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.text(0.01, -0.06, "Fresh seeds never used during training or model selection. "
             "3 slow traffic cars per episode.", fontsize=8.5, color=TEXT_2)
    save(fig, "7_final_model_tracks.png")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    progress()
    if (RESULTS / "final_model_retest.csv").exists():
        final_model()
    else:
        print("skipped 7_final_model_tracks.png: results/final_model_retest.csv is missing")


if __name__ == "__main__":
    main()
