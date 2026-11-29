# AI usage: code co-written with Claude Opus 5.5.
# Research questions, experimental design and program requirements came from Caleb and Britt.


"""
preprocess the raw gaze file for pymovements

pymovements works with a 'Gaze' object, which is built from a sample table and a description of the setup.
This file takes in a raw CRS gaze file and converts it into pymovement-compatible format (described below)

to run:
    python analysis/preprocess.py data/<participant folder name>

writes data/<participant folder name>/<participant folder name>_analysis.csv:
one row per fixation or saccade (>= SACCADE_MIN_DEG) from object onset to
selection/timeout, with the trial and session variables. Times are ms since
object onset. Practice trials are left out.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pymovements as pm

# The formal context (objects g0-g7, attributes m0-m5) from the experiment's settings
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import CONTEXT      # noqa: E402

# Settings 
SCR_WIDTH_PX = 1024
SCR_HEIGHT_PX = 768
SCR_WIDTH_CM = 40.0
SCR_HEIGHT_CM = 30.0
VIEW_DIST_CM = 85.0
SAMPLING_RATE_HZ = 500
SAMPLE_MS = 1000 / SAMPLING_RATE_HZ     # 2 ms

# Trial window
TRIAL_START = "dot_on"
TRIAL_END = "blank_on"
INTERRUPTIONS = ["fixation_timeout", "pause_on", "recalibration_start", "trials_end", "session_end", "session_ended_early"]

# Detection methods.
VEL = {"method": "savitzky_golay", "degree": 2, "window_length": 7}
FIX = {"method": "ivt", "velocity_threshold": 20.0, "minimum_duration": 100, "name": "fixation"}
SAC = {"method": "microsaccades", "threshold_factor": 6, "minimum_duration": 6, "name": "saccade"}

# Analysis file
SACCADE_MIN_DEG = 3.0       # smaller saccades (microsaccades) are left out
CENTRE_RADIUS_DEG = 2.0     # the central-fixation circle
OBJECTS = [f"g{i}" for i in range(8)]
COLUMNS = ["pid", "phase", "block", "trialN",
           "eventType", "onset_ms", "offset_ms", "duration_ms", "locationX_deg",
           "locationY_deg", "amplitude_deg", "peakVel_degps",
           "fixatedObj", "targetObj", "selectedObj", "previousObj", "outcome",
           "targetAttrs", "previousAttrs", "selectedAttrs", "fixatedAttrs",
           "targetSlot", "previousSlot", "selectedSlot", "fixatedSlot",
           "leaveCentre_ms", "dwellStart_ms", "responseTime_ms",
           "calibrationN", "interruption", "testAttempt",
           "featureMapping", "ringVersion", "age", "gender", "trialID"]


def read_crs(path):
    """
    Read the LiveTrack file into one table (one row = one sample).

    Drop header row, set gaze coordinates to NaN if the eye is lost or off screen.
    """
    samples = pd.read_csv(path, skipinitialspace=True, dtype=str)

    samples.columns = samples.columns.str.strip()                                   # remove space in names
    samples = samples[samples["Timestamp"] != "Timestamp"].reset_index(drop=True)   # drop header lines

    for column in samples.columns:
        if column != "Comment":
            samples[column] = pd.to_numeric(samples[column])
    samples["Comment"] = samples["Comment"].fillna("").str.strip()

    for eye in ["Left", "Right"]:
        x = samples[eye + "ScreenX"]
        y = samples[eye + "ScreenY"]
        lost = (x == 0) & (y == 0)
        off_screen = (x.abs() > SCR_WIDTH_PX/2) | (y.abs() > SCR_HEIGHT_PX/2)
        missing = lost | off_screen
        samples.loc[missing, eye + "ScreenX"] = np.nan
        samples.loc[missing, eye + "ScreenY"] = np.nan

    return samples

def within_trials(samples):
    """
    Keep only the samples inside trial windows: between "dot_on" and "blank_on" (or INTERRUPTIONS);
    add sessionTrialN

    Rows outside trial are dropped
    """
    n_trial = []
    local_trial = None

    for comment in samples["Comment"]:
        if comment.startswith("event="):
            # "event=dot_on trial=12" -> {"event": "dot_on", "trial": "12"}
            fields = {}
            for part in comment.split():
                key, value = part.split("=", 1)
                fields[key] = value
            event = fields["event"]

            if event == TRIAL_END or event in INTERRUPTIONS:
                local_trial = None
            if event == TRIAL_START:
                local_trial = int(fields["trial"])

        n_trial.append(local_trial)

    samples["sessionTrialN"] = n_trial
    samples = samples[samples["sessionTrialN"].notna()].reset_index(drop=True)
    samples["sessionTrialN"] = samples["sessionTrialN"].astype(int)
    return samples

def combine_eyes(samples):
    """
    Add gazeX, gazeY, and eyesUsed: pymovements variables

    both eyes valid -> their average
    one eye valid -> that eye
    no eye valid -> NaN
    """
    left_ok = samples["LeftScreenX"].notna()
    right_ok = samples["RightScreenX"].notna()

    samples["gazeX"] = samples[["LeftScreenX", "RightScreenX"]].mean(axis=1, skipna=True)
    samples["gazeY"] = samples[["LeftScreenY", "RightScreenY"]].mean(axis=1, skipna=True)

    samples["eyesUsed"] = "none"
    samples.loc[left_ok & right_ok, "eyesUsed"] = "both"
    samples.loc[left_ok & ~right_ok, "eyesUsed"] = "left"
    samples.loc[~left_ok & right_ok, "eyesUsed"] = "right"
    return samples

def mk_gaze(samples):
    """
    Make a pymovement Gaze object.

    pymovements requires equal timestamp (our Tracker's own steps vary for some reason: e.g., 1875, 2000, 2125 us).
    So we are setting time_ms = sample number x 2 ms within each trial, so the steps are equal. 
    See the raw CRS gaze file for original timestamp.

    sessionTrialN is given as trial_columns; pymovements handles each trial separately when detecting saccades.
    """
    samples["time_ms"] = samples.groupby("sessionTrialN").cumcount() * SAMPLE_MS

    experiment = pm.Experiment(
        screen_width_px=SCR_WIDTH_PX,
        screen_height_px=SCR_HEIGHT_PX,
        screen_width_cm=SCR_WIDTH_CM,
        screen_height_cm=SCR_HEIGHT_CM,
        distance_cm=VIEW_DIST_CM,
        origin="center",
        sampling_rate=SAMPLING_RATE_HZ,
    )

    table = samples[["sessionTrialN", "time_ms", "gazeX", "gazeY"]]
    gaze = pm.gaze.from_pandas(
        table, 
        experiment=experiment,
        trial_columns="sessionTrialN",
        time_column="time_ms",
        time_unit="ms",
        pixel_columns=["gazeX", "gazeY"]
    )
    return gaze

def detect_events(gaze):
    """
    Detect fixations and saccades. The methods are set in VEL, FIX, SAC.
    
    Steps: pixels -> degrees, positions -> velocity (deg/s), detect events.
    Returns the events table: one row per event, in time_ms of each trial.
    """
    gaze.pix2deg()
    gaze.pos2vel(**VEL)    # ** passes each item of the block as a named argument
    gaze.detect(**FIX)
    gaze.detect(**SAC)
    gaze.compute_event_properties("location", name="fixation")                       # mean position (deg)
    gaze.compute_event_properties(["amplitude", "peak_velocity"], name="saccade")    # deg, deg/s
    return gaze.events.frame

def first_time(trial, mask):
    """time_ms of the first sample of one trial's samples where mask is True; NaN if none."""
    hits = trial.loc[mask, "time_ms"]
    return hits.iloc[0] if len(hits) else np.nan

def attrs(obj):
    """An object's row of the formal context as text, e.g. g1 -> "101010" (m0-m5);
    empty for no object (e.g. no previous target, "centre", "other")."""
    if obj not in CONTEXT:
        return np.nan
    return "".join(str(v) for v in CONTEXT[obj])

def slot(obj, ring):
    """Ring slot (1-8, counter-clockwise from slot 1) of an object's name; empty for no object."""
    if obj not in ring:
        return np.nan
    return ring.index(obj) + 1

def fixated_obj(trial, onset, offset, session):
    """
    Where a fixation was: the object whose name selection circle holds the fixation's
    mean gaze point (g0-g7); otherwise "centre" (within CENTRE_RADIUS_DEG) or "other".
    """
    during = trial[(trial["time_ms"] >= onset) & (trial["time_ms"] <= offset)]
    x, y = during["gazeX"].mean(), during["gazeY"].mean()
    for obj in OBJECTS:
        if np.hypot(x - session[obj + "X"], y - session[obj + "Y"]) < session["nameSelectRadius_px"]:
            return obj
    if np.hypot(x, y) < CENTRE_RADIUS_DEG * session["px_per_deg"]:
        return "centre"
    return "other"

def analysis_rows(samples, events, trials, session):
    """
    One row per fixation or saccade (>= SACCADE_MIN_DEG) that overlaps the window
    object onset -> selection/timeout. Times are ms since object onset; events keep
    their full times (onset_ms can be negative, offset_ms can be after responseTime_ms).
    A trial without events gets one row with empty event columns.
    Row order: trials in session order; within a trial, all fixations, then all
    saccades, each by onset.
    """
    events = events[(events["name"] == "fixation") | (events["amplitude"] >= SACCADE_MIN_DEG)]
    centre_px = CENTRE_RADIUS_DEG * session["px_per_deg"]
    ring = session["ringOrder"].split("|")     # objects in slots 1-8

    rows = []
    for t in trials[trials["phase"] != "practice"].itertuples(index=False):
        row = {
            "pid": session["participantID"], "age": session["age"], "gender": session["gender"],
            "featureMapping": session["featureMapping"], "ringVersion": session["ringVersion"],
            "trialID": t.sessionTrialN, "trialN": t.blockTrialN,
            "phase": t.phase, "block": t.block, "testAttempt": t.testAttempt,
            "calibrationN": t.calibrationN, "targetObj": t.targetObj,
            "selectedObj": t.selectedObj, "previousObj": t.previousObj,
            "outcome": t.outcome, "interruption": t.interruption,
            "targetAttrs": attrs(t.targetObj), "previousAttrs": attrs(t.previousObj),
            "selectedAttrs": attrs(t.selectedObj),
            "targetSlot": slot(t.targetObj, ring), "previousSlot": slot(t.previousObj, ring),
            "selectedSlot": slot(t.selectedObj, ring),
        }
        trial = samples[samples["sessionTrialN"] == t.sessionTrialN]

        # markers land on the first sample after they were sent
        t_cue = first_time(trial, trial["Comment"].str.startswith("event=object_on"))
        if np.isnan(t_cue):                     # object never shown (interrupted)
            rows.append(row)
            continue
        t_end = first_time(trial, trial["Comment"].str.startswith(("event=selection", "event=timeout")))
        if np.isnan(t_end):                     # interrupted after object onset
            t_end = trial["time_ms"].iloc[-1]
        t_dwell = np.nan
        if not np.isnan(t.selectionStart_us):
            t_dwell = first_time(trial, trial["Timestamp"] >= t.selectionStart_us)
        window = trial[(trial["time_ms"] >= t_cue) & (trial["time_ms"] <= t_end)]
        t_leave = first_time(window, np.hypot(window["gazeX"], window["gazeY"]) > centre_px)

        row["leaveCentre_ms"] = t_leave - t_cue
        row["dwellStart_ms"] = t_dwell - t_cue
        row["responseTime_ms"] = t_end - t_cue

        trial_events = events[(events["sessionTrialN"] == t.sessionTrialN)
                              & (events["offset"] > t_cue)
                              & (events["onset"] < t_end)].sort_values(["name", "onset"])   # "fixation" before "saccade"
        if trial_events.empty:
            rows.append(row)
            continue
        for e in trial_events.itertuples():
            is_fix = e.name == "fixation"
            fixated = fixated_obj(trial, e.onset, e.offset, session) if is_fix else np.nan
            rows.append({**row,                 # the trial values, then this event's values
                "eventType": e.name,
                "onset_ms": e.onset - t_cue,
                "offset_ms": e.offset - t_cue,
                "duration_ms": e.duration,
                "locationX_deg": e.locationX,
                "locationY_deg": e.locationY,
                "amplitude_deg": e.amplitude,
                "peakVel_degps": e.peak_velocity,
                "fixatedObj": fixated,
                "fixatedAttrs": attrs(fixated),
                "fixatedSlot": slot(fixated, ring),
            })
    table = pd.DataFrame(rows).reindex(columns=COLUMNS)
    # whole numbers stay whole when some rows are empty (1, not 1.0)
    for column in ["targetSlot", "previousSlot", "selectedSlot", "fixatedSlot"]:
        table[column] = table[column].astype("Int64")
    return table

def main(participant_dir):
    participant_dir = Path(participant_dir)
    path = participant_dir / (participant_dir.name + ".csv")     # the raw tracker file

    samples = read_crs(path)
    samples = within_trials(samples)
    samples = combine_eyes(samples)
    gaze = mk_gaze(samples)
    events = detect_events(gaze).to_pandas()        # polars -> pandas table

    # location is one column of [x, y] pairs: split it into two columns
    location = events["location"].apply(lambda v: [np.nan, np.nan] if v is None else list(v))
    events["locationX"] = location.str[0]
    events["locationY"] = location.str[1]

    trials = pd.read_csv(participant_dir / (participant_dir.name + "_trials.csv"))
    session = pd.read_csv(participant_dir / (participant_dir.name + "_session.csv")).iloc[0]
    table = analysis_rows(samples, events, trials, session)
    table.to_csv(participant_dir / (participant_dir.name + "_analysis.csv"), index=False)

    print(path.name)
    print(" samples in trials:", len(samples))
    print(" trials:", samples["sessionTrialN"].nunique())
    print(" eyesUsed:", samples["eyesUsed"].value_counts().to_dict())
    print(" events detected:", events["name"].value_counts().to_dict())
    print(" analysis rows:", len(table), "from", table["trialID"].nunique(), "trials")
    print(" rows per eventType:", table["eventType"].value_counts(dropna=False).to_dict())

if __name__ == "__main__":
    main(sys.argv[1])