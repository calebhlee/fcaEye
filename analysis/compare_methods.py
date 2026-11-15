# AI usage: code co-written with Claude Opus 5.5.
# Research questions, experimental design and program requirements came from Caleb and Britt.

"""Compare the fixation and saccade detection methods on the pilot data.

Reads <session>_samples.csv and <session>_events.csv (made by preprocess.py)
and judges each method against stretches where the answer is known:

  hold   the last centralHold_ms before dot_fixated: gaze stayed within
         2 deg of the central dot (the experiment checked it), so one
         fixation is expected
  dwell  selectionStart_us to the selection marker: the final ~1000 ms
         dwell on the chosen name, also checked live; one fixation expected
  first large saccade after object_on (amplitude >= LARGE_SACCADE_DEG):
         about 8 deg (centre to a name), shortly before gaze leaves the
         2-deg circle around the centre

Fixation methods: I-VT five-point, I-VT Savitzky-Golay, I-DT.
Saccade methods:  Engbert with five-point or Savitzky-Golay velocity.

Decision rule (set before looking at the results):
  fixations: fewest pieces and highest coverage in hold and dwell
  velocity:  higher saccade detection rate and smaller spread of
             (saccade onset - leaving the 2-deg circle); if about equal,
             five-point (less smoothing, sharper timing)

Run (from the project folder):
    python analysis/compare_methods.py              # every session in data/
Writes data/method_comparison.csv.
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

LARGE_SACCADE_DEG = 3.0          # "large" saccade: not a microsaccade
CENTRE_RADIUS_DEG = 2.0          # the central-fixation circle

ALL_FIXATION_METHODS = {         # label: (eventType, velocityMethod)
    "ivt_fivepoint": ("fixation_ivt", "fivepoint"),
    "ivt_savitzky_golay": ("fixation_ivt", "savitzky_golay"),
    "idt": ("fixation_idt", "none"),
}
ALL_SACCADE_METHODS = ["fivepoint", "savitzky_golay"]

# The methods in the session being summarised (set by methods_present)
FIXATION_METHODS = dict(ALL_FIXATION_METHODS)
SACCADE_METHODS = list(ALL_SACCADE_METHODS)


# ---------------------------------------------------------------- loading

def load_session(session_dir):
    """(samples, events, trials, settings) for one session folder."""
    session_dir = Path(session_dir)
    stem = session_dir.name
    samples = pd.read_csv(session_dir / f"{stem}_samples.csv",
                          usecols=["participantID", "sessionTrialN", "phase",
                                   "time_ms", "Timestamp", "trialEvent",
                                   "gazeX", "gazeY", "eyesUsed"],
                          dtype={"participantID": str})
    events = pd.read_csv(session_dir / f"{stem}_events.csv",
                         dtype={"participantID": str})
    trials = pd.read_csv(session_dir / f"{stem}_trials.csv")
    session = pd.read_csv(session_dir / f"{stem}_session.csv").iloc[0]
    settings = {"hold_ms": float(session["CENTRAL_FIXATION.centralHold_ms"]),
                "px_per_deg": float(session["px_per_deg"])}
    return samples, events, trials, settings


def methods_present(events):
    """Limit the comparison to the methods in this events file
    (preprocess.py may run only one rule)."""
    present = set(zip(events["eventType"], events["velocityMethod"]))
    fixation = {m: key for m, key in ALL_FIXATION_METHODS.items()
                if key in present}
    saccade = [v for v in ALL_SACCADE_METHODS if ("saccade", v) in present]
    return fixation, saccade


def fixation_labels(samples, events):
    """{method: boolean array}: is each sample inside a fixation of that method.

    A sample counts if onset_ms <= time_ms <= offset_ms of a fixation in
    its own trial.
    """
    labels = {m: np.zeros(len(samples), dtype=bool) for m in FIXATION_METHODS}
    rows_by_trial = samples.groupby("sessionTrialN").indices   # trial -> rows
    times = samples["time_ms"].to_numpy()
    for method, (event_type, velocity) in FIXATION_METHODS.items():
        fix = events[(events["eventType"] == event_type)
                     & (events["velocityMethod"] == velocity)]
        for trial, group in fix.groupby("sessionTrialN"):
            rows = rows_by_trial.get(trial)
            if rows is None:
                continue
            t = times[rows]
            inside = np.zeros(len(rows), dtype=bool)
            for onset, offset in zip(group["onset_ms"], group["offset_ms"]):
                inside |= (t >= onset) & (t <= offset)
            labels[method][rows] = inside
    return labels


# ---------------------------------------------------------------- known stretches

def known_stretches(samples, trials, settings):
    """{trial: {"hold": rows, "dwell": rows}} of sample rows.

    hold: samples in the last hold_ms before the dot_fixated marker.
    dwell: samples from selectionStart_us up to the selection marker.
    """
    stretches = {}
    selection_start = trials.set_index("sessionTrialN")["selectionStart_us"]
    for trial, g in samples.groupby("sessionTrialN"):
        found = {}
        fixated = g.index[g["trialEvent"] == "dot_fixated"]
        if len(fixated):
            t_fixated = g.at[fixated[0], "time_ms"]
            found["hold"] = g.index[(g["time_ms"] >= t_fixated - settings["hold_ms"])
                                    & (g["time_ms"] < t_fixated)]
        selected = g.index[g["trialEvent"] == "selection"]
        start_us = selection_start.get(trial, np.nan)
        if len(selected) and not np.isnan(start_us):
            end_us = g.at[selected[0], "Timestamp"]
            found["dwell"] = g.index[(g["Timestamp"] >= start_us)
                                     & (g["Timestamp"] < end_us)]
        stretches[trial] = found
    return stretches


def stretch_scores(samples, events, labels, stretches):
    """One row per (trial, stretch, fixation method): pieces and coverage.

    pieces: fixations of that method overlapping the stretch.
    coverage: % of the stretch's tracked samples (eyesUsed != none)
    labelled fixation.
    """
    tracked = (samples["eyesUsed"] != "none").to_numpy()
    times = samples["time_ms"].to_numpy()
    rows = []
    for trial, found in stretches.items():
        for stretch, idx in found.items():
            if len(idx) == 0:
                continue
            t0, t1 = times[idx].min(), times[idx].max()
            ok = tracked[idx]
            for method, (event_type, velocity) in FIXATION_METHODS.items():
                fix = events[(events["sessionTrialN"] == trial)
                             & (events["eventType"] == event_type)
                             & (events["velocityMethod"] == velocity)]
                pieces = int(((fix["onset_ms"] <= t1)
                              & (fix["offset_ms"] >= t0)).sum())
                inside = labels[method][idx]
                coverage = (100 * inside[ok].mean()) if ok.any() else np.nan
                rows.append({"sessionTrialN": trial, "stretch": stretch,
                             "method": method, "pieces": pieces,
                             "coverage": coverage})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- saccades

def saccade_scores(samples, events, settings):
    """One row per (trial with object_on, velocity method).

    found: a saccade >= LARGE_SACCADE_DEG starting at or after object_on
    amplitude: of the first such saccade
    onset_minus_leave_ms: its onset minus the first sample after object_on
        whose gaze is outside the 2-deg circle (lost samples skipped)
    """
    radius_px = CENTRE_RADIUS_DEG * settings["px_per_deg"]
    rows = []
    for trial, g in samples.groupby("sessionTrialN"):
        cue = g.index[g["trialEvent"] == "object_on"]
        if not len(cue):
            continue
        t_cue = g.at[cue[0], "time_ms"]
        after = g[g["time_ms"] >= t_cue]
        outside = np.hypot(after["gazeX"], after["gazeY"]) > radius_px
        t_leave = after.loc[outside, "time_ms"].min()   # NaN if never
        for velocity in SACCADE_METHODS:
            sac = events[(events["sessionTrialN"] == trial)
                         & (events["eventType"] == "saccade")
                         & (events["velocityMethod"] == velocity)
                         & (events["onset_ms"] >= t_cue)
                         & (events["amplitude"] >= LARGE_SACCADE_DEG)]
            first = sac.sort_values("onset_ms").head(1)
            found = len(first) == 1
            rows.append({
                "sessionTrialN": trial, "method": velocity, "found": found,
                "amplitude": first["amplitude"].iloc[0] if found else np.nan,
                "onset_minus_leave_ms": (first["onset_ms"].iloc[0] - t_leave)
                if found else np.nan,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- agreement

def kappa(a, b):
    """Cohen's kappa of two yes/no labelings: agreement corrected for chance."""
    observed = np.mean(a == b)
    p_a, p_b = a.mean(), b.mean()
    chance = p_a * p_b + (1 - p_a) * (1 - p_b)
    return (observed - chance) / (1 - chance) if chance < 1 else np.nan


def agreement(samples, labels):
    """% agreement and kappa for each pair of fixation methods (tracked samples)."""
    ok = (samples["eyesUsed"] != "none").to_numpy()
    rows = []
    for m1, m2 in combinations(FIXATION_METHODS, 2):
        a, b = labels[m1][ok], labels[m2][ok]
        rows.append({"pair": f"{m1} vs {m2}",
                     "agree_pct": round(100 * np.mean(a == b), 1),
                     "kappa": round(kappa(a, b), 3)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- summary

def summarise(session_dir):
    """Print the comparison for one session; return its summary rows."""
    samples, events, trials, settings = load_session(session_dir)
    global FIXATION_METHODS, SACCADE_METHODS
    FIXATION_METHODS, SACCADE_METHODS = methods_present(events)
    pid = samples["participantID"].iloc[0]
    phase_of = trials.set_index("sessionTrialN")["phase"]
    labels = fixation_labels(samples, events)

    scores = stretch_scores(samples, events, labels,
                            known_stretches(samples, trials, settings))
    scores["phase"] = scores["sessionTrialN"].map(phase_of)
    sacc = saccade_scores(samples, events, settings)
    sacc["phase"] = sacc["sessionTrialN"].map(phase_of)

    print(f"\n==================== {Path(session_dir).name}")
    print("\nKnown fixation stretches (median pieces, % with 1 piece, "
          "mean coverage %):")
    fix_table = (scores.groupby(["stretch", "phase", "method"])
                 .agg(trials=("pieces", "size"),
                      median_pieces=("pieces", "median"),
                      one_piece_pct=("pieces", lambda p: 100 * (p == 1).mean()),
                      coverage_pct=("coverage", "mean"))
                 .round(1))
    print(fix_table.to_string())

    print("\nFirst large saccade after object_on (>= "
          f"{LARGE_SACCADE_DEG} deg):")
    sac_table = (sacc.groupby(["phase", "method"])
                 .agg(trials=("found", "size"),
                      found_pct=("found", lambda f: 100 * f.mean()),
                      amplitude_median=("amplitude", "median"),
                      onset_minus_leave_median=("onset_minus_leave_ms", "median"),
                      onset_minus_leave_iqr=("onset_minus_leave_ms",
                                             lambda d: d.quantile(.75) - d.quantile(.25)))
                 .round(1))
    print(sac_table.to_string())

    fix_events = events[events["eventType"].str.startswith("fixation")]
    print("\nAll fixations (descriptive): per trial, median duration (ms)")
    print(fix_events.groupby(["eventType", "velocityMethod"])
          .agg(per_trial=("sessionTrialN",
                          lambda t: len(t) / samples["sessionTrialN"].nunique()),
               median_duration=("duration_ms", "median"))
          .round(1).to_string())

    if len(FIXATION_METHODS) > 1:
        print("\nSample-by-sample agreement (tracked samples):")
        print(agreement(samples, labels).to_string(index=False))

    out = []
    for (stretch, phase, method), row in fix_table.iterrows():
        out.append({"participantID": pid, "measure": f"{stretch}_fixation",
                    "phase": phase, "method": method, **row.to_dict()})
    for (phase, method), row in sac_table.iterrows():
        out.append({"participantID": pid, "measure": "first_large_saccade",
                    "phase": phase, "method": method, **row.to_dict()})
    return out


def session_dirs(args):
    if args:
        return [Path(a) for a in args]
    return sorted(p for p in DATA_DIR.iterdir()
                  if p.is_dir() and any(p.glob("*_events.csv")))


if __name__ == "__main__":
    rows = []
    for folder in session_dirs(sys.argv[1:]):
        rows += summarise(folder)
    out_path = DATA_DIR / "method_comparison.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")
