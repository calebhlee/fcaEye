"""
preprocess the raw gaze file for pymovements

pymovements works with a 'Gaze' object, which is built from a sample table and a description of the setup.
This file takes in a raw CRS gaze file and converts it into pymovement-compatible format (described below)

to run:
    python analysis/preprocess.py data/<participant folder name>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pymovements as pm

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
    return gaze.events.frame

def main(participant_dir):
    participant_dir = Path(participant_dir)
    path = participant_dir / (participant_dir.name + ".csv")     # the raw tracker file

    samples = read_crs(path)
    samples = within_trials(samples)
    samples = combine_eyes(samples)
    gaze = mk_gaze(samples)
    events = detect_events(gaze)
    events.write_csv(participant_dir / (participant_dir.name + "_events.csv"))

    print(path.name)
    print(" samples in trials:", len(samples))
    print(" trials:", samples["sessionTrialN"].nunique())
    print(" eyesUsed:", samples["eyesUsed"].value_counts().to_dict())
    print(" events:", events["name"].value_counts().to_dicts())
    print(events.head())

if __name__ == "__main__":
    main(sys.argv[1])