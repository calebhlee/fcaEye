# AI usage: code co-written with Claude Opus 5.5.
# Research questions, experimental design and program requirements came from Caleb and Britt.

"""Turn one session's tracker file into data for fixation/saccade detection.

Replaces merge.py and detection.py.

Step 1 (this part): tracker file -> one table of samples, labelled by trial.
    read_tracker   all screen-position blocks of the LiveTrack file
    read_markers   the event markers in the Comment column
    gaze_point     gazeX, gazeY: average of both eyes (one eye if the other
                   is lost); eyesUsed says which
    cut_trials     sessionTrialN and trialEvent for every sample in a trial
                   window (dot_on up to blank_on); other samples are dropped
    trial_time     time_ms: ms since that trial's dot_on (tracker clock)

Step 2: trial columns, pymovements detection, two files per session.
    join_trials     trial-file columns on every sample (by sessionTrialN)
    to_pymovements  pixels as pymovements expects them (top-left origin,
                    y down) and a time of sample number x 2 ms
    detect_events   degrees, velocity (two methods), fixations and saccades
    save_session    <session>_samples.csv and <session>_events.csv

Events (eventType, velocityMethod):
    fixation_ivt  savitzky_golay   velocity < 20 deg/s, >= 100 ms
    saccade       savitzky_golay   Engbert & Kliegl threshold (factor 6), >= 6 ms
    fixation_idt  none             within 1.0 deg, >= 100 ms (off: RUN_IDT)
Current rule: I-VT with Savitzky-Golay velocity, being tested on a clean
session. The other methods compared on the pilot data (five-point
velocity, I-DT) can be switched back on in VELOCITY_METHODS and RUN_IDT.

Degrees: from the screen centre, x to the right, y UP (as gazeX/gazeY).

Step 3: per-trial measures, <session>_trialmeasures.csv (trial_measures).
    saccadeLatency_ms  object onset -> first sample > 2 deg from the centre
    searchTime_ms      that moment -> start of the final dwell
    nFixations, nSaccades (>= 3 deg), nMicrosaccades (< 3 deg)
                       starting from object onset up to the final dwell
                       start (timeout trials: up to the timeout)
    scanpath           names fixated from object onset up to selection
                       (timeout: up to the timeout), consecutive repeats
                       merged; a fixation is on a name if its mean gaze
                       point is inside that name's live selection circle
    concept relations of previous target and of an error's chosen object
                       to the target (from CONTEXT in src/config.py)
    data quality       lostPct, gazeAtCue_deg, centredAtCue

Run (from the project folder):
    python analysis/preprocess.py                       # every session in data/
    python analysis/preprocess.py data/P137c4286_20261108
"""

import io
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import pymovements as pm

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

# Screen and tracker (as in src/config.py: DISPLAY, CALIBRATION)
SCREEN = {"width_px": 1024, "height_px": 768, "width_cm": 40.0,
          "height_cm": 30.0, "distance_cm": 85.0, "sampling_rate": 500}
SAMPLE_MS = 1000 / SCREEN["sampling_rate"]      # 2 ms

# Velocity method(s) (pymovements pos2vel). Current rule: Savitzky-Golay
# only. To compare again, add back: "fivepoint": {},  (+-2 samples)
VELOCITY_METHODS = {
    "savitzky_golay": {"degree": 2, "window_length": 7},  # 7 samples, 14 ms
}

# I-DT fixations (position-based). Off under the current rule.
RUN_IDT = False

# Detection settings (pymovements defaults, written out)
IVT = {"velocity_threshold": 20.0, "minimum_duration": 100}    # deg/s, ms
IDT = {"dispersion_threshold": 1.0, "minimum_duration": 100}   # deg, ms
ENGBERT = {"threshold_factor": 6, "minimum_duration": 6}       # ms

# Per-trial measures (step 3)
CENTRE_RADIUS_DEG = 2.0         # the central-fixation circle
SACCADE_MIN_DEG = 3.0           # saccades >= this; smaller = microsaccades
DETECTION = "savitzky_golay"    # velocity method of the events used

# The formal context (objects g0-g7, attributes m0-m5), from the experiment
sys.path.insert(0, str(PROJECT_DIR / "src"))
from config import CONTEXT      # noqa: E402

# Trial-file columns added to every sample and event
TRIAL_COLUMNS = ["phase", "block", "blockTrialN", "testAttempt",
                 "targetObj", "previousObj", "selectedObj", "outcome",
                 "interruption", "calibrationN"]

# Trial events (as in src/data_record/trialdata.MARKER_TIMES). A trial window
# starts at dot_on; trialEvent is the latest of these at each sample.
TRIAL_EVENTS = ["dot_on", "dot_fixated", "names_on", "object_on",
                "selection", "timeout", "feedback_on", "blank_on"]

# Markers that end a trial window early (an interrupted trial), besides
# blank_on (the normal end) and the next dot_on.
WINDOW_ENDERS = ["fixation_timeout", "pause_on", "recalibration_start",
                 "trials_end", "session_end", "session_ended_early"]


# ---------------------------------------------------------------- reading

def read_tracker(path):
    """All screen-position samples of a LiveTrack file, as one table.

    The file has a header line ("Timestamp, ...") at the start and again at
    each change of results type. Blocks whose header has LeftGazeX are raw
    camera values (during a recalibration) and are dropped; blocks with
    LeftScreenX are screen pixels (centre = 0, y up), the ones we use.

    clockSegment goes up by 1 at each new block and each time Timestamp
    goes down (the tracker restarts its clock at StartTracking).
    """
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    header_rows = [i for i, line in enumerate(lines)
                   if line.startswith("Timestamp")]

    blocks = []
    for k, start in enumerate(header_rows):
        end = header_rows[k + 1] if k + 1 < len(header_rows) else len(lines)
        if "LeftGazeX" in lines[start] or end - start < 2:
            continue                    # raw camera block, or no samples
        block = pd.read_csv(io.StringIO("\n".join(lines[start:end])),
                            skipinitialspace=True, dtype={"Comment": str})
        block.columns = block.columns.str.strip()
        block["block"] = k
        blocks.append(block)

    samples = pd.concat(blocks, ignore_index=True)
    samples["Comment"] = samples["Comment"].fillna("").str.strip()

    new_block = samples["block"].diff().fillna(0) != 0
    clock_restart = samples["Timestamp"].diff().fillna(0) < 0
    samples["clockSegment"] = (new_block | clock_restart).cumsum()
    return samples.drop(columns="block")


def read_markers(samples):
    """Every marker as (row, event name, {field: value}).

    A marker is text such as "event=object_on trial=12" in the Comment
    column; it lands on the first sample after it was sent.
    """
    markers = []
    for row, text in samples["Comment"].items():
        if not text.startswith("event="):
            continue
        fields = dict(part.split("=", 1) for part in text.split() if "=" in part)
        event = fields.pop("event")
        markers.append((row, event, fields))
    return markers


# ---------------------------------------------------------------- gaze

def gaze_point(samples):
    """Add gazeX, gazeY (average of both eyes) and eyesUsed.

    The tracker writes (0, 0) for an eye it lost. Such an eye is left out;
    if both are lost, gazeX and gazeY are empty (NaN) and eyesUsed is
    "none". The same rule as the live gaze check in the experiment.
    """
    eyes = {}
    for side in ("Left", "Right"):
        x = samples[f"{side}ScreenX"].to_numpy(dtype=float)
        y = samples[f"{side}ScreenY"].to_numpy(dtype=float)
        lost = (x == 0) & (y == 0)
        eyes[side] = (np.where(lost, np.nan, x), np.where(lost, np.nan, y), lost)

    (lx, ly, left_lost), (rx, ry, right_lost) = eyes["Left"], eyes["Right"]
    # nanmean: the mean of the values that are not NaN (one eye if the other
    # is lost). With both NaN it warns and gives NaN, which is what we want.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        samples["gazeX"] = np.nanmean([lx, rx], axis=0)
        samples["gazeY"] = np.nanmean([ly, ry], axis=0)

    samples["eyesUsed"] = np.select(
        [~left_lost & ~right_lost, ~left_lost, ~right_lost],
        ["both", "left", "right"], default="none")
    return samples


# ---------------------------------------------------------------- trials

def cut_trials(samples, markers):
    """Label each sample with sessionTrialN and trialEvent; drop the rest.

    A trial window starts at its dot_on marker and ends just before
    blank_on (the normal end), or at a WINDOW_ENDERS marker or the next
    dot_on (an interrupted trial). trialEvent is the latest TRIAL_EVENTS
    marker at each sample, e.g. "object_on" from the object onset on.
    """
    n = len(samples)
    trial_n = np.full(n, -1)                    # -1 = not in a trial window
    trial_event = np.full(n, "", dtype=object)

    open_trial = None                           # (trial number, start row)
    events_in_window = []                       # (row, event) in that window

    def close(end_row):
        trial, start = open_trial
        trial_n[start:end_row] = trial
        # trialEvent: fill forward from each event marker inside the window
        for row, event in events_in_window:
            trial_event[row:end_row] = event

    for row, event, fields in markers:
        ends_window = (event == "blank_on" or event in WINDOW_ENDERS
                       or event == "dot_on")
        if open_trial is not None and ends_window:
            close(row)
            open_trial, events_in_window = None, []
        if event == "dot_on":
            open_trial = (int(fields["trial"]), row)
        if open_trial is not None and event in TRIAL_EVENTS:
            events_in_window.append((row, event))
    if open_trial is not None:                  # file ended inside a trial
        close(n)

    samples["sessionTrialN"] = trial_n
    samples["trialEvent"] = trial_event
    return samples[samples["sessionTrialN"] >= 0].reset_index(drop=True)


def trial_time(samples):
    """Add time_ms: ms since that trial's dot_on, from the tracker clock.

    Each trial lies within one clock segment, so clock restarts do not
    affect it (checked: an error is raised if a trial spans two segments).
    """
    spans = samples.groupby("sessionTrialN")["clockSegment"].nunique()
    if (spans > 1).any():
        raise ValueError("trials spanning two clock segments: "
                         f"{list(spans[spans > 1].index)}")
    start_us = samples.groupby("sessionTrialN")["Timestamp"].transform("first")
    samples["time_ms"] = (samples["Timestamp"] - start_us) / 1000
    return samples


def load_samples(session_dir):
    """Step 1 for one session folder: the labelled sample table."""
    session_dir = Path(session_dir)
    samples = read_tracker(session_dir / f"{session_dir.name}.csv")
    markers = read_markers(samples)
    samples = gaze_point(samples)
    samples = cut_trials(samples, markers)
    samples = trial_time(samples)
    columns = ["sessionTrialN", "time_ms", "trialEvent", "gazeX", "gazeY",
               "eyesUsed", "Timestamp", "clockSegment"]
    return samples[columns]


# ---------------------------------------------------------------- step 2

def join_trials(samples, trials):
    """Add the TRIAL_COLUMNS of the trial file to every sample."""
    return samples.merge(trials[["sessionTrialN"] + TRIAL_COLUMNS],
                         on="sessionTrialN", how="left")


def to_pymovements(samples):
    """A pymovements Gaze object, one trial per sessionTrialN.

    Pixels: pymovements counts from the top-left corner with y down, the
    tracker from the centre with y up, so x + width/2 and height/2 - y.
    Time: sample number x 2 ms within each trial. The tracker's own steps
    vary slightly (1875 / 2000 / 2125 us) and I-DT needs equal steps; the
    real Timestamp stays in the samples table.
    """
    frame = pd.DataFrame({
        "sessionTrialN": samples["sessionTrialN"],
        "t": samples.groupby("sessionTrialN").cumcount() * int(SAMPLE_MS),
        "x": samples["gazeX"] + SCREEN["width_px"] / 2,
        "y": SCREEN["height_px"] / 2 - samples["gazeY"],
    })
    experiment = pm.Experiment(
        screen_width_px=SCREEN["width_px"], screen_height_px=SCREEN["height_px"],
        screen_width_cm=SCREEN["width_cm"], screen_height_cm=SCREEN["height_cm"],
        distance_cm=SCREEN["distance_cm"], origin="upper left",
        sampling_rate=SCREEN["sampling_rate"])
    gaze = pm.gaze.from_pandas(frame, experiment=experiment,
                               trial_columns="sessionTrialN", time_column="t",
                               time_unit="ms", pixel_columns=["x", "y"])
    gaze.pix2deg()
    return gaze


def _pairs(series):
    """A polars list column [a, b] as two numpy arrays."""
    values = np.array(series.to_list(), dtype=float)
    return values[:, 0], values[:, 1]


def _events_table(gaze, velocity_method):
    """The Gaze object's events as a pandas table, with velocityMethod."""
    events = gaze.events.frame.to_pandas()
    events["velocityMethod"] = velocity_method
    return events


def detect_events(samples):
    """Degrees, velocities (both methods) and events for one session.

    Adds to samples: xDeg, yDeg, and xVel_<method>, yVel_<method> (deg/s)
    for each VELOCITY_METHODS. Returns (samples, events); events has one
    row per fixation or saccade (pymovements columns: sessionTrialN, name,
    onset, offset, duration in ms of sample time, plus properties).
    """
    tables = []

    # Degrees; I-DT (if on) works on positions, so it is run once.
    gaze = to_pymovements(samples)
    x_deg, y_deg = _pairs(gaze.samples["position"])
    samples["xDeg"], samples["yDeg"] = x_deg, -y_deg       # y up
    if RUN_IDT:
        gaze.detect("idt", name="fixation_idt", **IDT)
        gaze.compute_event_properties("location", name="fixation_idt")
        tables.append(_events_table(gaze, "none"))

    # I-VT and Engbert saccades use velocity: once per velocity method.
    for method, settings in VELOCITY_METHODS.items():
        gaze = to_pymovements(samples)
        gaze.pos2vel(method=method, **settings)
        x_vel, y_vel = _pairs(gaze.samples["velocity"])
        samples[f"xVel_{method}"], samples[f"yVel_{method}"] = x_vel, -y_vel
        gaze.detect("ivt", name="fixation_ivt", **IVT)
        gaze.detect("microsaccades", name="saccade", **ENGBERT)
        gaze.compute_event_properties("location", name="fixation_ivt")
        gaze.compute_event_properties(["amplitude", "peak_velocity"],
                                      name="saccade")
        tables.append(_events_table(gaze, method))

    return samples, pd.concat(tables, ignore_index=True)


def tidy_events(events, samples):
    """Event table in the agreed columns, times on the tracker clock.

    onset_ms / offset_ms: time_ms (ms since dot_on, tracker clock) of the
    event's first / last sample; onsetTimestamp: the tracker Timestamp of
    the first sample (to compare with objectOn_us); onsetEvent: the
    trialEvent at onset. Locations in degrees, y up.
    """
    # sample number within its trial, to find each event's samples
    samples = samples.assign(
        sampleN=samples.groupby("sessionTrialN").cumcount())
    lookup = samples.set_index(["sessionTrialN", "sampleN"])

    def at(trial, t_ms, column):
        key = (trial, min(int(t_ms // SAMPLE_MS),
                          last_sample[trial]))
        return lookup.at[key, column]

    last_sample = samples.groupby("sessionTrialN")["sampleN"].max()
    rows = []
    for e in events.itertuples(index=False):
        trial = int(e.sessionTrialN)
        location = getattr(e, "location", None)
        has_location = isinstance(location, (list, np.ndarray)) and len(location) == 2
        rows.append({
            "sessionTrialN": trial,
            "eventType": e.name,
            "velocityMethod": e.velocityMethod,
            "onset_ms": at(trial, e.onset, "time_ms"),
            "offset_ms": at(trial, e.offset, "time_ms"),
            "duration_ms": e.duration,
            "onsetTimestamp": at(trial, e.onset, "Timestamp"),
            "onsetEvent": at(trial, e.onset, "trialEvent"),
            "locationX": location[0] if has_location else np.nan,
            "locationY": -location[1] if has_location else np.nan,   # y up
            "amplitude": getattr(e, "amplitude", np.nan),
            "peakVelocity": getattr(e, "peak_velocity", np.nan),
        })
    return pd.DataFrame(rows)


def save_session(session_dir):
    """Steps 1 and 2 for one session folder; write the two files."""
    session_dir = Path(session_dir)
    stem = session_dir.name
    trials = pd.read_csv(session_dir / f"{stem}_trials.csv")
    pid = pd.read_csv(session_dir / f"{stem}_session.csv")["participantID"].iloc[0]

    samples = load_samples(session_dir)
    samples, events = detect_events(samples)
    events = tidy_events(events, samples)

    samples = join_trials(samples, trials)
    samples.insert(0, "participantID", pid)
    sample_columns = (["participantID", "sessionTrialN"] + TRIAL_COLUMNS
                      + ["time_ms", "Timestamp", "trialEvent", "gazeX", "gazeY",
                         "xDeg", "yDeg"]
                      + [f"{axis}Vel_{m}" for m in VELOCITY_METHODS
                         for axis in ("x", "y")]
                      + ["eyesUsed"])
    samples = samples[sample_columns]

    events = events.merge(trials[["sessionTrialN", "phase"]],
                          on="sessionTrialN", how="left")
    events.insert(0, "participantID", pid)
    event_columns = ["participantID", "sessionTrialN", "phase", "eventType",
                     "velocityMethod", "onset_ms", "offset_ms", "duration_ms",
                     "onsetTimestamp", "onsetEvent", "locationX", "locationY",
                     "amplitude", "peakVelocity"]
    events = events[event_columns].sort_values(
        ["sessionTrialN", "eventType", "velocityMethod", "onset_ms"])

    samples.to_csv(session_dir / f"{stem}_samples.csv", index=False)
    events.to_csv(session_dir / f"{stem}_events.csv", index=False)
    return samples, events


# ---------------------------------------------------------------- step 3

def concept_relation(obj_a, obj_b):
    """(shared attributes, size of the smallest category with both).

    The smallest category containing both objects holds every object that
    has all the attributes the two share (with none shared: all objects).
    Empty values if either object is missing.
    """
    if obj_a not in CONTEXT or obj_b not in CONTEXT:
        return np.nan, np.nan
    shared = [j for j, (a, b) in enumerate(zip(CONTEXT[obj_a], CONTEXT[obj_b]))
              if a == 1 and b == 1]
    members = [g for g, row in CONTEXT.items() if all(row[j] == 1 for j in shared)]
    return len(shared), len(members)


def first_time(g, mask):
    """time_ms of the first sample of trial table g where mask is True, or NaN."""
    hits = g.loc[mask, "time_ms"]
    return hits.iloc[0] if len(hits) else np.nan


def trial_measures(samples, events, trials, session):
    """One row per trial (all trials; measures that do not apply are empty).

    samples, events: as saved by save_session; trials: the trial file;
    session: the session-file row.
    """
    px_per_deg = float(session["px_per_deg"])
    centre_px = CENTRE_RADIUS_DEG * px_per_deg
    name_radius = float(session["nameSelectRadius_px"])
    names = {g: (float(session[f"{g}X"]), float(session[f"{g}Y"]))
             for g in CONTEXT if f"{g}X" in session}
    fixations = events[(events["eventType"] == "fixation_ivt")
                       & (events["velocityMethod"] == DETECTION)]
    saccades = events[(events["eventType"] == "saccade")
                      & (events["velocityMethod"] == DETECTION)]
    by_trial = dict(tuple(samples.groupby("sessionTrialN")))

    def on_name(g, onset, offset):
        """Name whose selection circle holds the fixation's mean gaze point."""
        during = g[(g["time_ms"] >= onset) & (g["time_ms"] <= offset)]
        x, y = during["gazeX"].mean(), during["gazeY"].mean()
        for obj, (nx, ny) in names.items():
            if np.hypot(x - nx, y - ny) < name_radius:
                return obj
        return None

    rows = []
    for t in trials.itertuples(index=False):
        row = {c: getattr(t, c) for c in
               ["sessionTrialN", "phase", "block", "blockTrialN", "testAttempt",
                "calibrationN", "targetObj", "previousObj", "selectedObj",
                "outcome", "interruption"]}
        shared, smallest = concept_relation(t.previousObj, t.targetObj)
        row.update(prevSharedAttributes=shared, prevSmallestCategory=smallest,
                   prevSameObj=(t.previousObj == t.targetObj)
                   if isinstance(t.previousObj, str) else np.nan)
        if t.outcome == "incorrect":
            shared, smallest = concept_relation(t.selectedObj, t.targetObj)
        else:
            shared, smallest = np.nan, np.nan
        row.update(errorSharedAttributes=shared, errorSmallestCategory=smallest)

        g = by_trial.get(t.sessionTrialN)
        t_cue = np.nan if g is None else first_time(g, g["trialEvent"] == "object_on")
        if np.isnan(t_cue):
            rows.append(row)                    # no object shown: no gaze measures
            continue

        # window ends: selection or timeout marker, else the last sample
        t_end = first_time(g, g["trialEvent"].isin(["selection", "timeout"]))
        if np.isnan(t_end):
            t_end = g["time_ms"].iloc[-1]
        start_us = t.selectionStart_us
        t_dwell = (first_time(g, g["Timestamp"] >= start_us)
                   if not np.isnan(start_us) else np.nan)
        t_count_end = t_dwell if not np.isnan(t_dwell) else t_end

        after = g[(g["time_ms"] >= t_cue) & (g["time_ms"] <= t_end)]
        distance = np.hypot(after["gazeX"], after["gazeY"])
        t_leave = first_time(after, distance > centre_px)
        row["saccadeLatency_ms"] = t_leave - t_cue
        row["searchTime_ms"] = t_dwell - t_leave

        f = fixations[(fixations["sessionTrialN"] == t.sessionTrialN)
                      & (fixations["onset_ms"] >= t_cue)]
        s = saccades[(saccades["sessionTrialN"] == t.sessionTrialN)
                     & (saccades["onset_ms"] >= t_cue)
                     & (saccades["onset_ms"] < t_count_end)]
        row["nFixations"] = int((f["onset_ms"] < t_count_end).sum())
        row["nSaccades"] = int((s["amplitude"] >= SACCADE_MIN_DEG).sum())
        row["nMicrosaccades"] = int((s["amplitude"] < SACCADE_MIN_DEG).sum())

        # scanpath: names only (fixations elsewhere are left out), then
        # consecutive repeats merged: A A B -> A|B, A B A stays A|B|A
        visited = [on_name(g, e.onset_ms, e.offset_ms)
                   for e in f[f["onset_ms"] < t_end].itertuples()]
        visited = [v for v in visited if v is not None]
        path = [v for i, v in enumerate(visited) if i == 0 or v != visited[i - 1]]
        row["scanpath"] = "|".join(path)
        row["scanpathLength"] = len(path)
        row["firstFixatedObj"] = path[0] if path else np.nan
        row["firstFixatedIsTarget"] = (path[0] == t.targetObj) if path else np.nan

        row["lostPct"] = 100 * (after["eyesUsed"] == "none").mean()
        # gaze at object onset: the last tracked sample within 50 ms before it
        before = g[(g["time_ms"] <= t_cue) & (g["time_ms"] >= t_cue - 50)
                   & g["gazeX"].notna()]
        if len(before):
            at_cue = np.hypot(before["gazeX"].iloc[-1], before["gazeY"].iloc[-1])
            row["gazeAtCue_deg"] = at_cue / px_per_deg
            row["centredAtCue"] = at_cue < centre_px
        rows.append(row)

    measures = pd.DataFrame(rows)
    measures.insert(0, "participantID", session["participantID"])
    for column in ("featureMapping", "ringVersion"):
        measures.insert(measures.columns.get_loc("calibrationN") + 1, column,
                        session.get(column, np.nan))
    columns = ["participantID", "sessionTrialN", "phase", "block",
               "blockTrialN", "testAttempt", "calibrationN", "featureMapping",
               "ringVersion", "targetObj", "previousObj", "selectedObj",
               "outcome", "interruption", "prevSharedAttributes",
               "prevSmallestCategory", "prevSameObj", "errorSharedAttributes",
               "errorSmallestCategory", "saccadeLatency_ms", "searchTime_ms",
               "nFixations", "nSaccades", "nMicrosaccades", "scanpath",
               "scanpathLength", "firstFixatedObj", "firstFixatedIsTarget",
               "lostPct", "gazeAtCue_deg", "centredAtCue"]
    return measures.reindex(columns=columns)


def save_trial_measures(session_dir, samples=None, events=None):
    """Write <session>_trialmeasures.csv (reads the saved files if not given)."""
    session_dir = Path(session_dir)
    stem = session_dir.name
    if samples is None:
        samples = pd.read_csv(session_dir / f"{stem}_samples.csv",
                              dtype={"participantID": str}, low_memory=False)
    if events is None:
        events = pd.read_csv(session_dir / f"{stem}_events.csv",
                             dtype={"participantID": str})
    trials = pd.read_csv(session_dir / f"{stem}_trials.csv")
    session = pd.read_csv(session_dir / f"{stem}_session.csv",
                          dtype={"participantID": str}).iloc[0]
    measures = trial_measures(samples, events, trials, session)
    measures.to_csv(session_dir / f"{stem}_trialmeasures.csv", index=False)
    return measures


# ---------------------------------------------------------------- checks

def check_step1(session_dir, samples):
    """Print the step-1 checks for one session."""
    session_dir = Path(session_dir)
    trials = pd.read_csv(session_dir / f"{session_dir.name}_trials.csv")
    in_file = set(trials["sessionTrialN"])
    in_samples = set(samples["sessionTrialN"])
    first = samples.groupby("sessionTrialN").first()

    print(f"\n== {session_dir.name}")
    print(f"trials in trial file: {len(in_file)}; with a sample window: "
          f"{len(in_file & in_samples)}; missing: {sorted(in_file - in_samples)}")
    print(f"every window starts at dot_on: "
          f"{(first['trialEvent'] == 'dot_on').all()}")
    print(f"samples in trial windows: {len(samples)} "
          f"({len(samples) * 2 / 1000 / 60:.1f} min at 500 Hz)")
    print("eyes used (% of samples):",
          (samples["eyesUsed"].value_counts(normalize=True) * 100)
          .round(2).to_dict())


def session_dirs(args):
    if args:
        return [Path(a) for a in args]
    return sorted(p for p in DATA_DIR.iterdir() if p.is_dir())


if __name__ == "__main__":
    for folder in session_dirs(sys.argv[1:]):
        samples, events = save_session(folder)
        print(f"\n== {folder.name}: {len(samples)} samples, {len(events)} events")
        print(events.groupby(["eventType", "velocityMethod"]).size().to_string())
        measures = save_trial_measures(folder, samples, events)
        print(f"trial measures: {len(measures)} trials")
