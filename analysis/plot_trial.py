"""
Plot one trial: gaze on the screen layout (left) and gaze distance from the centre
over time (right), from object onset to the response.

Reads three files of one participant folder:
    <folder>.csv              raw tracker file (the gaze trace)
    <folder>_analysis.csv     fixations and trial values (made by preprocess.py)
    <folder>_session.csv      name positions, names, images

to run (from the fcaEye folder):
    python analysis/plot_trial.py data/<participant folder> <trialID> [out.png]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image

import preprocess as pp         # read_crs, within_trials, combine_eyes, SAMPLE_MS, ...

PROJECT_DIR = Path(__file__).resolve().parent.parent
STIM_DIR = PROJECT_DIR / "stimObj"

# Colours
TARGET = "#2a78d6"      # correct name (blue)
CHOSEN = "#e8643c"      # wrong choice (orange)
GAZE = "#8a8985"        # gaze trace
FIX = "#2a78d6"         # fixations
GRID = "#d9d8d4"        # other name circles
INK = "#0b0b0b"
MUTED = "#52514e"

ATTRS = {"targetAttrs": str, "previousAttrs": str, "selectedAttrs": str, "fixatedAttrs": str}


def load_trial(participant_dir, trial_id):
    """
    Return (gaze, rows, session) for one trial.

    gaze:    the trial's samples, with t_ms = ms since object onset (sample number x 2 ms,
             the same clock as preprocess.py)
    rows:    the trial's rows of _analysis.csv
    session: the session-file row
    """
    folder = Path(participant_dir)
    stem = folder.name

    session = pd.read_csv(folder / (stem + "_session.csv"),
                          dtype={f"g{i}Image": str for i in range(8)}).iloc[0]
    analysis = pd.read_csv(folder / (stem + "_analysis.csv"), dtype=ATTRS)
    rows = analysis[analysis["trialID"] == trial_id]
    if rows.empty:
        raise ValueError(f"trialID {trial_id} is not in {stem}_analysis.csv (practice trials are not)")

    samples = pp.combine_eyes(pp.within_trials(pp.read_crs(folder / (stem + ".csv"))))
    gaze = samples[samples["sessionTrialN"] == trial_id].reset_index(drop=True)
    gaze["t_ms"] = gaze.index * pp.SAMPLE_MS                         # ms since dot_on
    onset = gaze.loc[gaze["Comment"].str.startswith("event=object_on"), "t_ms"].iloc[0]
    gaze["t_ms"] = gaze["t_ms"] - onset                              # ms since object onset
    return gaze, rows, session


def fixations_on_screen(gaze, rows):
    """Fixations up to the response, in time order, with their mean gaze point (px)."""
    trial = rows.iloc[0]
    fix = rows[(rows["eventType"] == "fixation")
               & (rows["onset_ms"] < trial["responseTime_ms"])].sort_values("onset_ms").copy()
    xs, ys = [], []
    for f in fix.itertuples():
        during = gaze[(gaze["t_ms"] >= f.onset_ms) & (gaze["t_ms"] <= f.offset_ms)]
        xs.append(during["gazeX"].mean())
        ys.append(during["gazeY"].mean())
    fix["x"], fix["y"] = xs, ys
    return fix.reset_index(drop=True)


def visit_order(fix):
    """{object: [visit numbers]}: names in fixation order, consecutive repeats merged."""
    names = [o for o in fix["fixatedObj"] if isinstance(o, str) and o.startswith("g")]
    path = [o for i, o in enumerate(names) if i == 0 or o != names[i - 1]]
    visits = {}
    for k, obj in enumerate(path, start=1):
        visits.setdefault(obj, []).append(k)
    return visits


def draw_screen(ax, gaze, fix, trial, session):
    """Left panel: names, central object, gaze trace and numbered fixations."""
    ppd = session["px_per_deg"]
    radius = session["nameSelectRadius_px"]
    half_w, half_h = pp.SCR_WIDTH_PX / 2, pp.SCR_HEIGHT_PX / 2

    ax.set_xlim(-half_w, half_w)
    ax.set_ylim(-half_h, half_h)                  # y up, as in the tracker data
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(GRID)

    # central object and the 2 deg circle
    code = str(session[trial["targetObj"] + "Image"]).zfill(6)       # keep leading zeros
    image = STIM_DIR / (code + ".png")
    if image.exists():
        ax.imshow(Image.open(image), extent=(-60, 60, -60, 60), zorder=1)
    ax.add_patch(Circle((0, 0), pp.CENTRE_RADIUS_DEG * ppd, fill=False, ls="--", ec=MUTED, zorder=2))
    ax.text(0, -pp.CENTRE_RADIUS_DEG * ppd - 12, "2° circle", ha="center", va="top", fontsize=8, color=MUTED)

    # names: target in blue, a wrong choice in orange, the rest grey
    visits = visit_order(fix)
    for obj in pp.OBJECTS:
        x, y = session[obj + "X"], session[obj + "Y"]
        if obj == trial["targetObj"]:
            colour, width = TARGET, 2.5
        elif obj == trial["selectedObj"]:
            colour, width = CHOSEN, 2.5
        else:
            colour, width = GRID, 1
        ax.add_patch(Circle((x, y), radius, fill=False, ec=colour, lw=width, zorder=2))
        ax.text(x, y, session[obj + "Name"], ha="center", va="center", fontsize=11, color=INK, zorder=6)
        ax.text(x, y - radius - 4, obj, ha="center", va="top", fontsize=7, color=MUTED)
        if obj in visits:
            label = "visit " + ", ".join(str(k) for k in visits[obj])
            ax.text(x, y + radius + 4, label, ha="center", va="bottom", fontsize=8,
                    fontweight="bold", color=INK)

    # gaze trace from object onset to the response
    window = gaze[(gaze["t_ms"] >= 0) & (gaze["t_ms"] <= trial["responseTime_ms"])]
    ax.plot(window["gazeX"], window["gazeY"], color=GAZE, lw=1, zorder=3,
            label="gaze (object onset → response)")

    # fixations: circles at their mean gaze point, numbered in order
    for k, f in enumerate(fix.itertuples(), start=1):
        ax.add_patch(Circle((f.x, f.y), 7, color=FIX, alpha=0.4, zorder=4))
        ax.text(f.x + 8, f.y + 8, str(k), fontsize=8, color=INK, zorder=5)

    ax.legend(loc="lower left", frameon=False, fontsize=8)
    ax.set_title("Screen (names at this session's positions)", loc="left", fontsize=10)


def draw_distance(ax, gaze, fix, trial, session):
    """Right panel: gaze distance from the centre over time, fixations shaded."""
    ppd = session["px_per_deg"]
    end = trial["responseTime_ms"]
    shown = gaze[(gaze["t_ms"] >= -150) & (gaze["t_ms"] <= end + 150)]

    for f in fix.itertuples():
        ax.axvspan(f.onset_ms, f.offset_ms, color=FIX, alpha=0.12, lw=0)
    ax.plot(shown["t_ms"], np.hypot(shown["gazeX"], shown["gazeY"]) / ppd, color=GAZE, lw=1.5)
    ax.axhline(pp.CENTRE_RADIUS_DEG, color=MUTED, ls="--", lw=1)

    marks = [(0, "object onset"), (trial["leaveCentre_ms"], "leaves 2°"),
             (trial["dwellStart_ms"], "final dwell starts"), (end, "response")]
    for x, label in marks:
        if pd.notna(x):
            ax.axvline(x, color=INK, lw=0.8)
            ax.text(x, 10.3, label, rotation=90, ha="right", va="top", fontsize=8)

    ax.set_xlim(-150, end + 150)
    ax.set_ylim(0, 10.5)
    ax.set_xlabel("ms since object onset")
    ax.set_ylabel("distance from centre (°)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Gaze distance from the centre (shaded = fixations)", loc="left", fontsize=10)


def title_lines(trial, session):
    """Two lines of trial information for the top of the figure."""
    target_name = session[trial["targetObj"] + "Name"]
    search = trial["dwellStart_ms"] - trial["leaveCentre_ms"]
    line1 = (f"{trial['pid']} · trialID {trial['trialID']} ({trial['phase']}, block {trial['block']:.0f}, "
             f"trial {trial['trialN']}): target {trial['targetObj']} \"{target_name}\" (blue) · "
             f"chosen {trial['selectedObj']} · {trial['outcome']} · previous target {trial['previousObj']}")
    line2 = (f"latency {trial['leaveCentre_ms']:.0f} ms · search {search:.0f} ms · "
             f"response {trial['responseTime_ms']:.0f} ms · target {trial['targetAttrs']} · "
             f"previous {trial['previousAttrs']}")
    return line1, line2


def plot_trial(participant_dir, trial_id, out=None):
    gaze, rows, session = load_trial(participant_dir, trial_id)
    trial = rows.iloc[0]                 # trial values are the same on every row of the trial
    fix = fixations_on_screen(gaze, rows)

    fig = plt.figure(figsize=(12, 6.4))
    ax_screen = fig.add_axes([0.02, 0.05, 0.5, 0.75])
    ax_time = fig.add_axes([0.58, 0.1, 0.4, 0.68])
    draw_screen(ax_screen, gaze, fix, trial, session)
    draw_distance(ax_time, gaze, fix, trial, session)

    line1, line2 = title_lines(trial, session)
    fig.text(0.02, 0.97, line1, fontsize=9.5, va="top")
    fig.text(0.02, 0.935, line2, fontsize=9, va="top", color=MUTED)

    if out:
        fig.savefig(out, dpi=150)
    return fig


if __name__ == "__main__":
    folder, trial_id = sys.argv[1], int(sys.argv[2])
    out = sys.argv[3] if len(sys.argv) > 3 else f"trial{trial_id}_{Path(folder).name}.png"
    plot_trial(folder, trial_id, out)
    print("saved", out)
