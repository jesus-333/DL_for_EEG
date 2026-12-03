"""
Preprocessing, epoching, split and normalization of the pain EEG dataset (varPain, TUM, BIDS format).

This module is **specific** to the varPain dataset and therefore lives outside ``jade`` (which must stay dataset agnostic).
It turns the raw BrainVision recordings into the ``.npy`` files read by :class:`~jade.dataset.dataset_time.EEG_Dataset`, following the pipeline

    read raw recording -> preprocess (continuous signal) -> epoch -> split -> select -> reject -> normalize -> save

Everything is driven by a TOML config (see ``config/pain_dataset.toml`` for the commented default).
The main entry points are :func:`prepare_dataset` (build the dataset, or reuse it if a dataset with the same config already exists) and :func:`load_split` (read one split as an :class:`~jade.dataset.dataset_time.EEG_Dataset` plus its metadata table).
See ``README.md`` (in this folder) for an overview and ``examples_filters_and_splits.md`` for examples of the selection filters and of the split modes.

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

from __future__ import annotations

# Full module imports
import copy
import datetime
import hashlib
import json
import logging
import os
import shutil
import warnings

import numpy as np
import pandas as pd
import toml

# tomllib (Python >= 3.11) reads TOML 1.0, which allows lists with mixed types (e.g. subjects = [1, "sub-005"]). The toml package (TOML 0.5) is the fallback, and it is always used to write.
try :
    import tomllib
except ImportError :
    tomllib = None

# Specific imports
from concurrent.futures import ProcessPoolExecutor
from typing import Optional, Union

# Internal imports
from jade.config.filter import filter_config

logger = logging.getLogger(__name__)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Module constants

# Windows (in seconds, relative to the laser onset) available by name.
# More windows can be added here; the user can also define two windows of their own (custom_normal and custom_test, see CUSTOM_WINDOW_NAMES).
PREDEFINED_WINDOWS = {
    "pre"       : (-1.0, 0.0),  # Baseline before the laser.
    "post"      : ( 0.0, 1.0),  # Response to the laser (laser-evoked potential, ~150-500 ms).
    "post_late" : ( 1.0, 2.0),  # Late response, without the laser-evoked potential (control).
}

# Windows whose start and end are set by the user in the config.
CUSTOM_WINDOW_NAMES = ("custom_normal", "custom_test")

# Name of the windows cut from the resting state recordings.
REST_WINDOW_NAME = "rest"

# Limits (in seconds, relative to the laser) inside which a window must lie.
# The intensity marker is at -3.02 s (before it there is the previous trial) and the auditory cue that starts the verbal rating is at +2.985 s.
TRIAL_LIMITS_S = (-3.0, 2.98)

# Names of the task of the recordings (the "task-" entity of the BIDS file names).
PAIN_TASK = "varPain"
REST_TASK = "RestEyesClosed"

# Annotation descriptions written by BrainVision in the marker file (.vmrk), read by MNE as "Type/Value".
# The markers of the resting state files are not used (see get_rest_interval).
INTENSITY_ANNOTATIONS = {"Stimulus/S  1" : 1, "Stimulus/S  2" : 2, "Stimulus/S  3" : 3, "Stimulus/S  4" : 4}
LASER_ANNOTATION      = "Laser/L  1"
CUE_ANNOTATION        = "Stimulus/S  7"
RATING_PREFIX         = "Comment/"

# Accepted values of the categorical options.
SPLIT_NAMES           = ("train", "validation", "test")
SPLIT_MODES           = ("none", "subject", "session", "trial")
REFERENCE_TYPES       = ("none", "average")
NORMALIZATION_METHODS = ("none", "zscore", "robust_zscore")
NORMALIZATION_GROUPS  = ("session", "subject", "global")

# For the robust z-score the statistics of a group are computed on (at most) this number of random windows, to keep the median affordable.
MAX_WINDOWS_ROBUST_STATS = 2000

# Factor that converts the interquartile range to the standard deviation of a Gaussian (so the robust z-score has the same scale of the z-score).
IQR_TO_STD = 1.349

# File written at the end of the creation: its presence marks a complete dataset (used by the cache).
DATASET_INFO_FILE = "dataset_info.json"

# Default config. Every key missing from the user config takes the value written here.
DEFAULT_CONFIG = {
    "data" : {
        "subjects"         : "all",
        "sessions"         : [1, 2],
        "exclude_subjects" : [],
    },
    "preprocess" : {
        "drop_channels"         : ["GSR_MR_100_finger"],
        "pick_channels"         : [],
        "add_reference_channel" : "FCz",
        "reference"             : "average",
        "filters"               : [],
        "resample_freq"         : 0,
    },
    "windows" : {
        "use"                        : ["pre", "post"],
        "custom_normal"              : [],
        "custom_test"                : [],
        "allow_outside_trial_limits" : False,
        "rest"                       : {"use" : False, "length" : 1.0, "step" : 1.0},
    },
    "split" : {
        "mode"                : "subject",
        "seed"                : 42,
        "validation_fraction" : 0.1,
        "test_fraction"       : 0.2,
        "train_subjects"      : [],
        "validation_subjects" : [],
        "test_subjects"       : [],
        "train_sessions"      : [1],
        "test_sessions"       : [2],
    },
    "selection" : {
        "train"      : "window == 'pre'",
        "validation" : "window == 'pre'",
        "test"       : "",
    },
    "rejection" : {
        "ptp_threshold_uV" : 0,
        "splits"           : ["train", "validation"],
    },
    "normalization" : {
        "method"    : "zscore",
        "group"     : "session",
        "reference" : "window == 'pre'",
    },
}

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Config

def load_config(path_config : Union[str, os.PathLike]) -> dict :
    """
    Read the TOML config of the pain dataset, check it and fill the missing keys with their default value.

    The filters in ``preprocess.filters`` can be inline tables or paths to TOML files (e.g. the ones in ``training/config/starting_config/dataset/filter/``).
    A relative path is resolved with respect to the folder of the config file.

    Parameters
    ----------
    path_config : str or os.PathLike
        Path to the TOML config.

    Returns
    -------
    dict
        The checked config (see :func:`check_config`).
    """

    config = read_toml(path_config)
    return check_config(config, base_folder = os.path.dirname(os.path.abspath(path_config)))

def read_toml(path_toml : Union[str, os.PathLike]) -> dict :
    """
    Read a TOML file, with :mod:`tomllib` when available (TOML 1.0, mixed-type lists allowed) and with the ``toml`` package otherwise.

    Parameters
    ----------
    path_toml : str or os.PathLike
        Path to the TOML file.

    Returns
    -------
    dict
        The content of the file.
    """

    if tomllib is not None :
        with open(path_toml, "rb") as toml_file : return tomllib.load(toml_file)
    return toml.load(path_toml)

def check_config(config : dict, base_folder : Optional[str] = None) -> dict :
    """
    Check the config of the pain dataset and fill the missing keys with their default value (see ``DEFAULT_CONFIG``).

    The subjects and the sessions are converted to the BIDS format (``'sub-001'``, ``'ses-1'``), the filters are converted to dictionaries validated by :class:`~jade.config.filter.filter_config` and the windows are checked (see :func:`get_window_definitions`).

    Parameters
    ----------
    config : dict
        The config (e.g. read from a TOML file). It is not modified.
    base_folder : str, optional
        Folder used to resolve the relative paths of the filter TOML files. Default: the current working directory.

    Returns
    -------
    dict
        A new, complete and checked config.
    """

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Merge with the default config

    checked_config = copy.deepcopy(DEFAULT_CONFIG)
    for section, values in config.items() :
        if section not in checked_config :
            raise ValueError(f"Unknown section [{section}] in the config. Valid sections are {list(checked_config.keys())}.")
        for key, value in values.items() :
            if key not in checked_config[section] :
                raise ValueError(f"Unknown key {repr(key)} in section [{section}]. Valid keys are {list(checked_config[section].keys())}.")
            if key == "rest" :
                # The rest options are a nested table: merge them key by key.
                unknown_keys = set(value) - set(checked_config["windows"]["rest"])
                if len(unknown_keys) > 0 : raise ValueError(f"Unknown keys {sorted(unknown_keys)} in section [windows.rest].")
                checked_config["windows"]["rest"].update(value)
            else :
                checked_config[section][key] = copy.deepcopy(value)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Data

    data_config = checked_config["data"]
    if isinstance(data_config["subjects"], str) :
        if data_config["subjects"] != "all" : raise ValueError(f"data.subjects must be 'all' or a list of subjects, got {repr(data_config['subjects'])}.")
    else :
        data_config["subjects"] = [format_subject(subject) for subject in data_config["subjects"]]
    data_config["sessions"]         = [format_session(session) for session in data_config["sessions"]]
    data_config["exclude_subjects"] = [format_subject(subject) for subject in data_config["exclude_subjects"]]
    if len(data_config["sessions"]) == 0 : raise ValueError("data.sessions must contain at least one session.")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Preprocess

    preprocess_config = checked_config["preprocess"]
    if preprocess_config["reference"] not in REFERENCE_TYPES :
        raise ValueError(f"preprocess.reference must be one of {REFERENCE_TYPES}, got {repr(preprocess_config['reference'])}.")
    if preprocess_config["resample_freq"] < 0 :
        raise ValueError(f"preprocess.resample_freq must be 0 (no resampling) or positive, got {preprocess_config['resample_freq']}.")

    # Every filter becomes a complete dictionary validated by jade's filter_config (an invalid filter raises here, before any data is read).
    checked_filters = []
    for filter_entry in preprocess_config["filters"] :
        if isinstance(filter_entry, str) :
            path_filter = filter_entry if os.path.isabs(filter_entry) or base_folder is None else os.path.join(base_folder, filter_entry)
            filter_entry = read_toml(path_filter)
        checked_filters.append(filter_config.from_dict(filter_entry).to_dict())
    preprocess_config["filters"] = checked_filters

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Windows (raises if the windows are not valid)

    get_window_definitions(checked_config)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Split

    split_config = checked_config["split"]
    if split_config["mode"] not in SPLIT_MODES :
        raise ValueError(f"split.mode must be one of {SPLIT_MODES}, got {repr(split_config['mode'])}.")
    for key in ("validation_fraction", "test_fraction") :
        if not 0 <= split_config[key] < 1 : raise ValueError(f"split.{key} must be in [0, 1), got {split_config[key]}.")
    if split_config["validation_fraction"] + split_config["test_fraction"] >= 1 :
        raise ValueError("split.validation_fraction + split.test_fraction must be smaller than 1 (some data must remain for training).")
    for key in ("train_subjects", "validation_subjects", "test_subjects") :
        split_config[key] = [format_subject(subject) for subject in split_config[key]]
    for key in ("train_sessions", "test_sessions") :
        split_config[key] = [format_session(session) for session in split_config[key]]
    if split_config["mode"] == "session" and len(set(split_config["train_sessions"]) & set(split_config["test_sessions"])) > 0 :
        raise ValueError("split.train_sessions and split.test_sessions must not overlap.")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Selection, rejection, normalization

    for split_name in SPLIT_NAMES :
        if not isinstance(checked_config["selection"][split_name], str) :
            raise ValueError(f"selection.{split_name} must be a string (a pandas query, or '' to keep every window).")
    for split_name in checked_config["rejection"]["splits"] :
        if split_name not in SPLIT_NAMES : raise ValueError(f"rejection.splits must contain only {SPLIT_NAMES}, got {repr(split_name)}.")
    if checked_config["rejection"]["ptp_threshold_uV"] < 0 :
        raise ValueError("rejection.ptp_threshold_uV must be 0 (no rejection) or positive.")

    normalization_config = checked_config["normalization"]
    if normalization_config["method"] not in NORMALIZATION_METHODS :
        raise ValueError(f"normalization.method must be one of {NORMALIZATION_METHODS}, got {repr(normalization_config['method'])}.")
    if normalization_config["group"] not in NORMALIZATION_GROUPS :
        raise ValueError(f"normalization.group must be one of {NORMALIZATION_GROUPS}, got {repr(normalization_config['group'])}.")

    return checked_config

def format_subject(subject : Union[int, str]) -> str :
    """
    Convert a subject identifier to the BIDS format, e.g. ``1``, ``'1'``, ``'001'`` and ``'sub-001'`` all become ``'sub-001'``.

    Parameters
    ----------
    subject : int or str
        The subject identifier.

    Returns
    -------
    str
        The subject in the format ``'sub-XXX'``.
    """

    subject_number = str(subject).strip()
    if subject_number.startswith("sub-") : subject_number = subject_number[4:]
    if not subject_number.isdigit() or isinstance(subject, bool) :
        raise ValueError(f"Invalid subject {repr(subject)}. Use an integer (e.g. 1) or a string like 'sub-001'.")
    return f"sub-{int(subject_number):03d}"

def format_session(session : Union[int, str]) -> str :
    """
    Convert a session identifier to the BIDS format, e.g. ``1``, ``'1'`` and ``'ses-1'`` all become ``'ses-1'``.

    Parameters
    ----------
    session : int or str
        The session identifier.

    Returns
    -------
    str
        The session in the format ``'ses-X'``.
    """

    session_number = str(session).strip()
    if session_number.startswith("ses-") : session_number = session_number[4:]
    if not session_number.isdigit() or isinstance(session, bool) :
        raise ValueError(f"Invalid session {repr(session)}. Use an integer (e.g. 1) or a string like 'ses-1'.")
    return f"ses-{int(session_number)}"

def get_window_definitions(config : dict) -> dict :
    """
    Get the start and end (in seconds) of every window to cut from the task recordings.

    The windows are the predefined ones (``PREDEFINED_WINDOWS``) and the two custom ones (``custom_normal`` and ``custom_test``) listed in ``windows.use``.
    All the windows (rest included) must have the same length, because they are stored in a single array (and the model needs a fixed input length).
    A window outside ``TRIAL_LIMITS_S`` raises an error, unless ``windows.allow_outside_trial_limits`` is True (then it only gives a warning).

    Parameters
    ----------
    config : dict
        The config (only the ``windows`` section is used).

    Returns
    -------
    dict
        Map from the window name to the tuple ``(start, end)`` in seconds, relative to the laser.
    """

    windows_config = config["windows"]
    window_definitions = dict()

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Resolve the names

    if len(set(windows_config["use"])) != len(windows_config["use"]) : raise ValueError(f"windows.use contains duplicates: {windows_config['use']}.")
    for window_name in windows_config["use"] :
        if window_name in PREDEFINED_WINDOWS :
            window_definitions[window_name] = PREDEFINED_WINDOWS[window_name]
        elif window_name in CUSTOM_WINDOW_NAMES :
            if len(windows_config[window_name]) != 2 :
                raise ValueError(f"The window {repr(window_name)} is listed in windows.use, so windows.{window_name} must be [start, end] (in seconds, relative to the laser).")
            window_definitions[window_name] = tuple(float(value) for value in windows_config[window_name])
        else :
            raise ValueError(f"Unknown window {repr(window_name)}. Valid names are {list(PREDEFINED_WINDOWS) + list(CUSTOM_WINDOW_NAMES)}.")

    if len(window_definitions) == 0 and not windows_config["rest"]["use"] :
        raise ValueError("No window selected: list at least one window in windows.use or set windows.rest.use = true.")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Check the limits and the lengths

    for window_name, (start, end) in window_definitions.items() :
        if end <= start : raise ValueError(f"The window {repr(window_name)} must have end > start, got [{start}, {end}].")
        if start < TRIAL_LIMITS_S[0] or end > TRIAL_LIMITS_S[1] :
            message = (f"The window {repr(window_name)} = [{start}, {end}] s is outside the trial limits {list(TRIAL_LIMITS_S)} s "
                       f"(before -3 s there is the previous trial, after +2.985 s the cue and the verbal rating).")
            if windows_config["allow_outside_trial_limits"] : warnings.warn(message)
            else : raise ValueError(message + " Set windows.allow_outside_trial_limits = true to allow it.")

    lengths = {window_name : round(end - start, 6) for window_name, (start, end) in window_definitions.items()}
    if windows_config["rest"]["use"] : lengths[REST_WINDOW_NAME] = round(float(windows_config["rest"]["length"]), 6)
    if len(set(lengths.values())) > 1 :
        raise ValueError(f"All the windows must have the same length (they are stored in a single array). Got {lengths} (seconds).")
    if windows_config["rest"]["use"] and windows_config["rest"]["step"] <= 0 :
        raise ValueError("windows.rest.step must be positive.")

    return window_definitions

def get_window_length(config : dict) -> float :
    """
    Get the common length (in seconds) of the windows.

    Parameters
    ----------
    config : dict
        The checked config.

    Returns
    -------
    float
        The length of every window, in seconds.
    """

    window_definitions = get_window_definitions(config)
    if len(window_definitions) > 0 :
        start, end = next(iter(window_definitions.values()))
        return end - start
    return float(config["windows"]["rest"]["length"])

def compute_config_hash(config : dict) -> str :
    """
    Compute a short hash that identifies the content of a dataset created with a given config.

    Two configs that produce the same data have the same hash (the hash is computed on the checked config, so e.g. ``subjects = [1]`` and ``subjects = ['sub-001']`` are equivalent).

    Parameters
    ----------
    config : dict
        The checked config.

    Returns
    -------
    str
        The first 12 hexadecimal characters of the SHA-1 of the config.
    """

    config_string = json.dumps(config, sort_keys = True, default = str)
    return hashlib.sha1(config_string.encode("utf-8")).hexdigest()[:12]

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Raw recordings

def find_recordings(path_raw_data : Union[str, os.PathLike], config : dict) -> tuple :
    """
    Find the BrainVision header files (``.vhdr``) of the recordings requested by the config.

    The data must be in the BIDS structure ``{path_raw_data}/sub-XXX/ses-X/eeg/sub-XXX_ses-X_task-{task}_eeg.vhdr``.

    Parameters
    ----------
    path_raw_data : str or os.PathLike
        Root folder of the dataset (the one containing the ``sub-*`` folders).
    config : dict
        The checked config.

    Returns
    -------
    recordings : list of dict
        One dictionary per recording, with the keys ``subject``, ``session``, ``task`` and ``path``.
    missing : list of dict
        The requested recordings that do not exist (same keys, without ``path``). Expected for some subjects/sessions (see the README of the dataset).
    """

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Subjects

    if not os.path.isdir(path_raw_data) : raise FileNotFoundError(f"The folder {path_raw_data} does not exist.")
    subjects_available = sorted(name for name in os.listdir(path_raw_data) if name.startswith("sub-") and os.path.isdir(os.path.join(path_raw_data, name)))

    if config["data"]["subjects"] == "all" :
        subjects = subjects_available
    else :
        subjects = config["data"]["subjects"]
        subjects_not_found = sorted(set(subjects) - set(subjects_available))
        if len(subjects_not_found) > 0 : warnings.warn(f"These subjects are not in {path_raw_data} and will be ignored: {subjects_not_found}.")
        subjects = [subject for subject in subjects if subject in subjects_available]
    subjects = [subject for subject in subjects if subject not in config["data"]["exclude_subjects"]]
    if len(subjects) == 0 : raise ValueError(f"No subject to process in {path_raw_data} (check data.subjects and data.exclude_subjects).")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Recordings (task recordings when at least one trial window is used, rest recordings when the rest windows are used)

    tasks = []
    if len(get_window_definitions(config)) > 0 : tasks.append(PAIN_TASK)
    if config["windows"]["rest"]["use"] : tasks.append(REST_TASK)

    recordings, missing = [], []
    for subject in subjects :
        for session in config["data"]["sessions"] :
            for task in tasks :
                path_recording = os.path.join(path_raw_data, subject, session, "eeg", f"{subject}_{session}_task-{task}_eeg.vhdr")
                if os.path.isfile(path_recording) :
                    recordings.append(dict(subject = subject, session = session, task = task, path = path_recording))
                else :
                    missing.append(dict(subject = subject, session = session, task = task))

    return recordings, missing

def read_and_preprocess_recording(path_recording : str, preprocess_config : dict) :
    """
    Read a BrainVision recording with MNE and preprocess the continuous signal.

    The steps, in order (each one is skipped when disabled in the config): drop channels, pick channels, add the reference channel back (as a flat channel), re-reference, filter, resample.
    The filters are applied to the continuous recording, before the epoching, to avoid the edge effects of filtering short windows.

    Parameters
    ----------
    path_recording : str
        Path to the ``.vhdr`` file.
    preprocess_config : dict
        The ``preprocess`` section of the checked config.

    Returns
    -------
    mne.io.Raw
        The preprocessed recording (data in volts, as always in MNE).
    """

    import mne

    # MNE warns that the electrode positions of the skin conductance channel and of the added reference channel are unknown: the positions are never used here.
    with warnings.catch_warnings() :
        warnings.filterwarnings("ignore", message = "Not setting position")
        raw = mne.io.read_raw_brainvision(path_recording, preload = True, verbose = False)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Channels

    # Drop by name: the skin conductance channel is typed as EEG in some files, so it cannot be removed by type.
    channels_to_drop = [channel for channel in preprocess_config["drop_channels"] if channel in raw.ch_names]
    if len(channels_to_drop) > 0 : raw.drop_channels(channels_to_drop)
    if len(preprocess_config["pick_channels"]) > 0 :
        channels_not_found = [channel for channel in preprocess_config["pick_channels"] if channel not in raw.ch_names + [preprocess_config["add_reference_channel"]]]
        if len(channels_not_found) > 0 : raise ValueError(f"preprocess.pick_channels contains channels not in {path_recording}: {channels_not_found}.")

    # The online reference (FCz) is not stored: add it back as a flat channel, so it gets a signal after re-referencing.
    if preprocess_config["add_reference_channel"] != "" :
        with warnings.catch_warnings() :
            warnings.filterwarnings("ignore", message = "Location for this channel is unknown")
            raw = mne.add_reference_channels(raw, preprocess_config["add_reference_channel"], copy = False)
    if preprocess_config["reference"] == "average" :
        raw.set_eeg_reference("average", projection = False, verbose = False)

    # The channel subset is picked after the re-referencing, so the average reference uses all the channels.
    if len(preprocess_config["pick_channels"]) > 0 :
        raw.pick(preprocess_config["pick_channels"])

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Filters and resampling

    for filter_dict in preprocess_config["filters"] :
        apply_filter(raw, filter_config.from_dict(filter_dict))

    if preprocess_config["resample_freq"] > 0 :
        raw.resample(sfreq = float(preprocess_config["resample_freq"]), verbose = False)

    return raw

def apply_filter(raw, config_filter : filter_config) :
    """
    Apply a :class:`~jade.config.filter.filter_config` to an MNE ``Raw`` object, in place.

    A ``notch`` filter goes through ``Raw.notch_filter``, every other type through ``Raw.filter`` (MNE reads the kind of filter from ``l_freq`` / ``h_freq``).
    It mirrors the private ``_apply_filter`` of :mod:`jade.dataset.moabb_dataset`, which is not imported because it is not part of the public API of ``jade``.

    Parameters
    ----------
    raw : mne.io.Raw
        The recording to filter (modified in place).
    config_filter : filter_config
        The filter parameters.

    Returns
    -------
    mne.io.Raw
        The same (filtered) recording.
    """

    # Parameters shared by the two MNE methods.
    common_parameters = dict(
        picks         = config_filter.picks,
        method        = config_filter.method,
        iir_params    = config_filter.iir_params,
        filter_length = config_filter.filter_length,
        phase         = config_filter.phase,
        fir_window    = config_filter.fir_window,
        fir_design    = config_filter.fir_design,
        verbose       = False,
    )

    if config_filter.filter_type == "notch" :
        raw.notch_filter(freqs = config_filter.freqs, **common_parameters)
    else :
        raw.filter(
            l_freq            = config_filter.l_freq,
            h_freq            = config_filter.h_freq,
            l_trans_bandwidth = config_filter.l_trans_bandwidth,
            h_trans_bandwidth = config_filter.h_trans_bandwidth,
            **common_parameters
        )
    return raw

def parse_trials(raw) -> pd.DataFrame :
    """
    Rebuild the trials of a varPain recording from its annotations.

    A trial starts at an intensity marker (``S 1`` - ``S 4``) and collects the following laser (``L 1``), auditory cue (``S 7``) and verbal rating (a ``Comment`` whose value is a number), until the next intensity marker.
    The trials are numbered from 1, in order of time.

    Parameters
    ----------
    raw : mne.io.Raw
        The varPain recording.

    Returns
    -------
    pandas.DataFrame
        One row per trial, with the columns ``trial``, ``intensity``, ``rating`` (NaN if missing), ``laser_onset_s`` (NaN if no laser was applied) and ``cue_onset_s``.
        The onsets are in seconds from the start of the recording.
    """

    trials = []
    current_trial = None
    for onset, description in sorted(zip(raw.annotations.onset - raw.first_time, raw.annotations.description)) :
        if description in INTENSITY_ANNOTATIONS :
            current_trial = dict(trial = len(trials) + 1, intensity = INTENSITY_ANNOTATIONS[description], rating = np.nan, laser_onset_s = np.nan, cue_onset_s = np.nan)
            trials.append(current_trial)
        elif current_trial is None :
            # Markers before the first trial (e.g. the start of the experiment) are not part of any trial.
            continue
        elif description == LASER_ANNOTATION and np.isnan(current_trial["laser_onset_s"]) :
            current_trial["laser_onset_s"] = float(onset)
        elif description == CUE_ANNOTATION and np.isnan(current_trial["cue_onset_s"]) :
            current_trial["cue_onset_s"] = float(onset)
        elif description.startswith(RATING_PREFIX) and description[len(RATING_PREFIX):].strip().isdigit() and np.isnan(current_trial["rating"]) :
            current_trial["rating"] = float(description[len(RATING_PREFIX):])

    return pd.DataFrame(trials, columns = ["trial", "intensity", "rating", "laser_onset_s", "cue_onset_s"])

def get_rest_interval(raw) -> tuple :
    """
    Get the start and end (in seconds from the start of the file) of the resting state period.

    The resting state files of this dataset were written by FieldTrip and already contain **only** the 5 minutes of rest: their duration is equal (to 1 sample) to the interval between the markers ``S 2`` (start) and ``S 4`` (end) in all the 150 files checked.
    The marker positions, however, were not shifted (``S 2`` is at ~16 s and ``S 4`` is after the end of the file, so MNE drops it).
    The markers are therefore ignored and the whole file is used.

    Parameters
    ----------
    raw : mne.io.Raw
        The resting state recording.

    Returns
    -------
    tuple of float
        ``(start, end)`` in seconds, i.e. ``(0, duration of the file)``.
    """

    return 0.0, float(raw.times[-1] + 1 / raw.info["sfreq"])

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Epoching (one recording)

def epoch_recording(recording : dict, config : dict, path_session_files : str) -> dict :
    """
    Read, preprocess and cut a single recording into windows, then save the windows in a temporary ``.npy`` file.

    This is the function run in parallel (one call per recording) by :func:`prepare_dataset`.

    Parameters
    ----------
    recording : dict
        The recording, as returned by :func:`find_recordings`.
    config : dict
        The checked config.
    path_session_files : str
        Folder where the windows of the recording are saved (as ``{subject}_{session}_{task}.npy``, shape ``[windows, 1, channels, time samples]``, float32, µV).

    Returns
    -------
    dict
        With the keys ``metadata`` (one row per window), ``skipped`` (the trials that could not be used, with the reason), ``ch_names`` and ``fs``.
    """

    raw = read_and_preprocess_recording(recording["path"], config["preprocess"])
    fs  = raw.info["sfreq"]
    n_times = int(round(get_window_length(config) * fs))

    # Data in µV (MNE works in volts). float32 halves the memory.
    data = (raw.get_data() * 1e6).astype(np.float32)

    metadata_rows, skipped_rows, windows = [], [], []
    base_row = dict(subject = recording["subject"], session = recording["session"], task = recording["task"])

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Windows aligned to the laser (task recordings)

    if recording["task"] == PAIN_TASK :
        trials = parse_trials(raw)
        for _, trial in trials.iterrows() :
            if np.isnan(trial["laser_onset_s"]) :
                skipped_rows.append(dict(**base_row, trial = int(trial["trial"]), reason = "no laser stimulus"))
                continue
            for window_name, (start, end) in get_window_definitions(config).items() :
                first_sample = int(round((trial["laser_onset_s"] + start) * fs))
                if first_sample < 0 or first_sample + n_times > data.shape[1] :
                    skipped_rows.append(dict(**base_row, trial = int(trial["trial"]), reason = f"window {window_name} outside the recording"))
                    continue
                windows.append(data[:, first_sample : first_sample + n_times])
                metadata_rows.append(dict(**base_row, trial = int(trial["trial"]), intensity = int(trial["intensity"]), rating = trial["rating"],
                                          window = window_name, window_start_s = start, window_end_s = end, first_sample = first_sample))

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Consecutive windows (resting state recordings)

    else :
        rest_start, rest_end = get_rest_interval(raw)
        step = float(config["windows"]["rest"]["step"])
        window_start = rest_start
        index_rest_window = 1
        while int(round(window_start * fs)) + n_times <= min(int(round(rest_end * fs)), data.shape[1]) :
            first_sample = int(round(window_start * fs))
            windows.append(data[:, first_sample : first_sample + n_times])
            # The start and end of a rest window are relative to the start of the resting state period. Each rest window counts as its own "trial" (for the split by trial).
            metadata_rows.append(dict(**base_row, trial = index_rest_window, intensity = np.nan, rating = np.nan, window = REST_WINDOW_NAME,
                                      window_start_s = round(window_start - rest_start, 6), window_end_s = round(window_start - rest_start + n_times / fs, 6), first_sample = first_sample))
            window_start += step
            index_rest_window += 1

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Save the windows

    session_file = f"{recording['subject']}_{recording['session']}_{recording['task']}.npy"
    windows = np.stack(windows)[:, None] if len(windows) > 0 else np.zeros((0, 1, data.shape[0], n_times), dtype = np.float32)
    np.save(os.path.join(path_session_files, session_file), windows)

    metadata = pd.DataFrame(metadata_rows)
    if len(metadata) > 0 :
        metadata["session_file"]          = session_file
        metadata["index_in_session_file"] = np.arange(len(metadata))
        # Largest peak-to-peak amplitude over the channels (µV, before the normalization), used by the amplitude rejection.
        metadata["ptp_max_uV"] = (windows.max(axis = -1) - windows.min(axis = -1)).max(axis = (1, 2))

    return dict(metadata = metadata, skipped = pd.DataFrame(skipped_rows), ch_names = list(raw.ch_names), fs = float(fs))

def _epoch_recording_star(arguments : tuple) -> dict :
    """
    Call :func:`epoch_recording` with a tuple of arguments (needed by ``ProcessPoolExecutor.map``).
    """

    return epoch_recording(*arguments)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Split, selection, rejection

def assign_splits(metadata : pd.DataFrame, split_config : dict) -> pd.Series :
    """
    Assign every window to a split (``'train'``, ``'validation'``, ``'test'``), or to ``None`` when it is not used.

    The two windows of the same trial always end in the same split. The modes are:

    - ``'none'``: everything in train;
    - ``'subject'``: different subjects in the three splits (cross-subject). The subjects are drawn at random with the fractions of the config, unless they are listed explicitly in ``train_subjects`` / ``validation_subjects`` / ``test_subjects`` (then the subjects not listed are not used);
    - ``'session'``: the sessions in ``train_sessions`` for training (a fraction of their trials for validation), the ones in ``test_sessions`` for test;
    - ``'trial'``: inside every recording, a random fraction of the trials for validation and one for test (works both for a single subject and for many).

    Parameters
    ----------
    metadata : pandas.DataFrame
        The windows (columns ``subject``, ``session``, ``task``, ``trial`` are used).
    split_config : dict
        The ``split`` section of the checked config.

    Returns
    -------
    pandas.Series
        The split of every window (same index of ``metadata``).
    """

    mode = split_config["mode"]
    seed = split_config["seed"]
    split = pd.Series([None] * len(metadata), index = metadata.index, dtype = object)

    if mode == "none" :
        split[:] = "train"

    elif mode == "subject" :
        subjects = sorted(metadata["subject"].unique())
        explicit_lists = [split_config["train_subjects"], split_config["validation_subjects"], split_config["test_subjects"]]
        if any(len(subject_list) > 0 for subject_list in explicit_lists) :
            # Explicit lists: check that no subject is in two splits.
            all_listed = [subject for subject_list in explicit_lists for subject in subject_list]
            if len(all_listed) != len(set(all_listed)) : raise ValueError("A subject is listed in more than one of split.train_subjects / validation_subjects / test_subjects.")
            not_listed = sorted(set(subjects) - set(all_listed))
            if len(not_listed) > 0 : warnings.warn(f"These subjects are not listed in any split and will not be used: {not_listed}.")
            subject_to_split = {subject : split_name for split_name, subject_list in zip(SPLIT_NAMES, explicit_lists) for subject in subject_list}
        else :
            # Random draw of the subjects.
            if len(subjects) < 2 : raise ValueError("split.mode = 'subject' needs at least 2 subjects. For a single subject use split.mode = 'trial'.")
            shuffled_subjects = list(np.random.default_rng(seed).permutation(subjects))
            n_test       = int(round(split_config["test_fraction"] * len(subjects)))
            n_validation = int(round(split_config["validation_fraction"] * len(subjects)))
            if n_test + n_validation >= len(subjects) : raise ValueError(f"With {len(subjects)} subjects the fractions leave no subject for training.")
            subject_to_split = {subject : "test" for subject in shuffled_subjects[:n_test]}
            subject_to_split.update({subject : "validation" for subject in shuffled_subjects[n_test : n_test + n_validation]})
            subject_to_split.update({subject : "train" for subject in shuffled_subjects[n_test + n_validation :]})
        split[:] = metadata["subject"].map(subject_to_split).values

    elif mode == "session" :
        split[metadata["session"].isin(split_config["test_sessions"]).values] = "test"
        is_train_session = metadata["session"].isin(split_config["train_sessions"])
        split[is_train_session.values] = _split_trials_inside_recordings(metadata[is_train_session], split_config["validation_fraction"], 0, seed)

    elif mode == "trial" :
        split[:] = _split_trials_inside_recordings(metadata, split_config["validation_fraction"], split_config["test_fraction"], seed)

    return split

def _split_trials_inside_recordings(metadata : pd.DataFrame, validation_fraction : float, test_fraction : float, seed : int) -> pd.Series :
    """
    Inside every recording, assign a random fraction of the trials to validation, one to test and the rest to train.

    The random generator of every recording depends on the seed and on the recording, so the result does not depend on which other recordings are processed.

    Parameters
    ----------
    metadata : pandas.DataFrame
        The windows to split.
    validation_fraction : float
        Fraction of the trials of each recording assigned to validation.
    test_fraction : float
        Fraction of the trials of each recording assigned to test.
    seed : int
        The random seed.

    Returns
    -------
    pandas.Series
        The split of every window (same index of ``metadata``).
    """

    split = pd.Series(["train"] * len(metadata), index = metadata.index, dtype = object)
    for (subject, session, task), recording_metadata in metadata.groupby(["subject", "session", "task"]) :
        trials = np.sort(recording_metadata["trial"].unique())
        recording_seed = [seed, int(subject[4:]), int(session[4:]), 0 if task == PAIN_TASK else 1]
        shuffled_trials = np.random.default_rng(recording_seed).permutation(trials)
        n_test       = int(round(test_fraction * len(trials)))
        n_validation = int(round(validation_fraction * len(trials)))
        trial_to_split = {trial : "test" for trial in shuffled_trials[:n_test]}
        trial_to_split.update({trial : "validation" for trial in shuffled_trials[n_test : n_test + n_validation]})
        split[recording_metadata.index] = recording_metadata["trial"].map(trial_to_split).fillna("train").values
    return split

def select_windows(metadata : pd.DataFrame, query : str) -> pd.DataFrame :
    """
    Select windows with a pandas query (e.g. ``"window == 'post' and rating <= 10"``). An empty query keeps every window.

    Note that a comparison with a missing value is False, so e.g. ``rating <= 10`` excludes the windows without a rating.

    Parameters
    ----------
    metadata : pandas.DataFrame
        The windows.
    query : str
        The pandas query (see :meth:`pandas.DataFrame.query`).

    Returns
    -------
    pandas.DataFrame
        The selected windows.
    """

    if query.strip() == "" : return metadata
    try :
        return metadata.query(query)
    except Exception as error :
        raise ValueError(f"Invalid selection query {repr(query)}: {error}. Available columns: {list(metadata.columns)}.") from error

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Normalization

def get_normalization_group(metadata : pd.DataFrame, group : str) -> pd.Series :
    """
    Get the normalization group of every window (``'sub-001_ses-1'`` for ``session``, ``'sub-001'`` for ``subject``, ``'global'`` for ``global``).

    Parameters
    ----------
    metadata : pandas.DataFrame
        The windows.
    group : str
        One of ``NORMALIZATION_GROUPS``.

    Returns
    -------
    pandas.Series
        The group of every window.
    """

    if group == "session" : return metadata["subject"] + "_" + metadata["session"]
    if group == "subject" : return metadata["subject"].copy()
    return pd.Series(["global"] * len(metadata), index = metadata.index)

def compute_normalization_stats(metadata_all : pd.DataFrame, saved_groups : list, normalization_config : dict, path_session_files : str, seed : int) -> pd.DataFrame :
    """
    Compute the per-channel center and scale of every normalization group.

    The statistics of a group are computed on its **reference windows** (``normalization.reference``) of the **training split**.
    When a group has no reference window in the training split (e.g. a test subject in the split by subject, with ``group = 'session'``) its statistics are computed on its own reference windows, whatever their split (``source = 'calibration'``): no information about the rating is used, only the windows defined as normal.

    Parameters
    ----------
    metadata_all : pandas.DataFrame
        All the windows (after the split and the rejection), with the columns ``split`` and ``normalization_group``.
    saved_groups : list of str
        The groups of the windows that are saved (the statistics are computed only for them).
    normalization_config : dict
        The ``normalization`` section of the checked config.
    path_session_files : str
        Folder with the windows of every recording.
    seed : int
        Seed used to draw the windows for the robust statistics.

    Returns
    -------
    pandas.DataFrame
        One row per group, with the columns ``group``, ``source`` (``'train'`` or ``'calibration'``), ``n_windows``, ``center`` and ``scale`` (two arrays of length n_channels).
    """

    reference_windows = select_windows(metadata_all, normalization_config["reference"])
    rng = np.random.default_rng(seed)
    rows = []
    for group in saved_groups :
        group_windows = reference_windows[reference_windows["normalization_group"] == group]
        group_windows_train = group_windows[group_windows["split"] == "train"]
        source = "train" if len(group_windows_train) > 0 else "calibration"
        if source == "train" : group_windows = group_windows_train
        if len(group_windows) == 0 :
            raise ValueError(f"The normalization group {group} has no reference window (normalization.reference = {repr(normalization_config['reference'])}), so its statistics cannot be computed.")

        if normalization_config["method"] == "zscore" :
            center, scale = _compute_mean_std(group_windows, path_session_files)
        else :
            if len(group_windows) > MAX_WINDOWS_ROBUST_STATS : group_windows = group_windows.iloc[np.sort(rng.choice(len(group_windows), MAX_WINDOWS_ROBUST_STATS, replace = False))]
            values = np.concatenate([batch for batch in _iterate_windows(group_windows, path_session_files)])   # [windows, 1, channels, time]
            values = values[:, 0].transpose(1, 0, 2).reshape(values.shape[2], -1)                            # [channels, windows * time]
            center = np.median(values, axis = 1)
            scale  = (np.percentile(values, 75, axis = 1) - np.percentile(values, 25, axis = 1)) / IQR_TO_STD

        # A flat channel (e.g. a channel equal to the reference) would give a division by zero: leave it unscaled.
        if np.any(scale < 1e-12) :
            warnings.warn(f"Normalization group {group}: {int(np.sum(scale < 1e-12))} channel(s) with zero spread, left unscaled.")
            scale = np.where(scale < 1e-12, 1.0, scale)
        rows.append(dict(group = group, source = source, n_windows = len(group_windows), center = center, scale = scale))

    return pd.DataFrame(rows)

def _compute_mean_std(windows_metadata : pd.DataFrame, path_session_files : str) -> tuple :
    """
    Compute the per-channel mean and standard deviation of a set of windows, reading them in batches (exact, with running sums in float64).
    """

    total, total_squared, n_values = 0.0, 0.0, 0
    for batch in _iterate_windows(windows_metadata, path_session_files) :
        batch = batch[:, 0].astype(np.float64)    # [windows, channels, time]
        total         = total + batch.sum(axis = (0, 2))
        total_squared = total_squared + (batch ** 2).sum(axis = (0, 2))
        n_values     += batch.shape[0] * batch.shape[2]
    mean = total / n_values
    std  = np.sqrt(np.maximum(total_squared / n_values - mean ** 2, 0))
    return mean, std

def _iterate_windows(windows_metadata : pd.DataFrame, path_session_files : str) :
    """
    Yield the windows of a metadata table, one recording at a time (each batch has shape ``[windows, 1, channels, time]``).
    """

    for session_file, file_metadata in windows_metadata.groupby("session_file", sort = False) :
        session_windows = np.load(os.path.join(path_session_files, session_file), mmap_mode = "r")
        yield np.asarray(session_windows[np.sort(file_metadata["index_in_session_file"].values)])

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Main function: create the dataset

def prepare_dataset(config : dict, path_raw_data : Union[str, os.PathLike], path_output : Union[str, os.PathLike], n_jobs : int = 1,
                    overwrite : bool = False, keep_session_files : bool = False) -> str :
    """
    Create the dataset described by the config (or reuse it if it already exists) and return its folder.

    The folder is ``{path_output}/pain_dataset_{hash}``, where the hash identifies the config (see :func:`compute_config_hash`): a second call with the same config finds the complete dataset and returns immediately.
    Inside the folder, for every split that contains at least one window:

    - ``{split}.npy``: the windows, ``[windows, 1, channels, time samples]``, float32 (µV, or normalized units when the normalization is enabled), ready for ``EEG_Dataset(..., lazy_load = True)``;
    - ``{split}_metadata.csv``: one row per window (same order), the column ``row`` is the index of the window in the ``.npy`` file.

    Plus ``config.toml`` (the checked config), ``normalization_stats.npz`` / ``normalization_stats.csv`` (when the normalization is enabled), ``skipped.csv`` (trials and recordings not used, with the reason), ``dataset_info.json`` and ``README.md``.

    Parameters
    ----------
    config : dict
        The config, already checked (see :func:`load_config` / :func:`check_config`).
    path_raw_data : str or os.PathLike
        Root folder of the raw dataset (the one containing the ``sub-*`` folders).
    path_output : str or os.PathLike
        Folder where the dataset folder is created (e.g. on the scratch partition of the HPC).
    n_jobs : int, default 1
        Number of recordings processed at the same time (one CPU core each). The result does not depend on it.
    overwrite : bool, default False
        If True an existing dataset with the same config is deleted and created again.
    keep_session_files : bool, default False
        If True the intermediate files (the windows of every recording, before the split and the normalization) are kept in the subfolder ``session_files``.

    Returns
    -------
    str
        The folder of the dataset.
    """

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Cache

    config_hash  = compute_config_hash(config)
    path_dataset = os.path.join(path_output, f"pain_dataset_{config_hash}")
    if os.path.isfile(os.path.join(path_dataset, DATASET_INFO_FILE)) and not overwrite :
        logger.info(f"Dataset already created, reused: {path_dataset}")
        return path_dataset
    if os.path.isdir(path_dataset) : shutil.rmtree(path_dataset)   # Incomplete (or to overwrite)
    path_session_files = os.path.join(path_dataset, "session_files")
    os.makedirs(path_session_files)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Epoching of every recording (in parallel when n_jobs > 1)

    recordings, missing = find_recordings(path_raw_data, config)
    if len(recordings) == 0 : raise FileNotFoundError(f"None of the requested recordings exists in {path_raw_data}.")
    logger.info(f"{len(recordings)} recordings to process ({len(missing)} requested recordings not found), n_jobs = {n_jobs}")
    arguments = [(recording, config, path_session_files) for recording in recordings]
    if n_jobs > 1 :
        with ProcessPoolExecutor(max_workers = n_jobs) as executor :
            results = list(executor.map(_epoch_recording_star, arguments))
    else :
        results = []
        for index_recording, single_arguments in enumerate(arguments) :
            logger.info(f"Recording {index_recording + 1}/{len(arguments)}: {os.path.basename(single_arguments[0]['path'])}")
            results.append(_epoch_recording_star(single_arguments))

    # Every recording must give the same channels (in the same order) and sampling frequency, otherwise the windows cannot be stacked.
    ch_names, fs = results[0]["ch_names"], results[0]["fs"]
    for recording, result in zip(recordings, results) :
        if result["ch_names"] != ch_names or result["fs"] != fs :
            raise ValueError(f"{recording['path']} has different channels or sampling frequency from {recordings[0]['path']}.")

    if all(len(result["metadata"]) == 0 for result in results) : raise ValueError("No window could be cut from the recordings (see the windows in the config).")
    metadata_all = pd.concat([result["metadata"] for result in results if len(result["metadata"]) > 0], ignore_index = True)
    skipped = pd.concat([result["skipped"] for result in results] + [pd.DataFrame(missing).assign(reason = "recording not found")], ignore_index = True)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Split, rejection, selection

    metadata_all["split"] = assign_splits(metadata_all, config["split"])
    metadata_all = metadata_all[metadata_all["split"].notna()]

    threshold = config["rejection"]["ptp_threshold_uV"]
    if threshold > 0 :
        is_rejected = (metadata_all["ptp_max_uV"] > threshold) & metadata_all["split"].isin(config["rejection"]["splits"])
        rejected = metadata_all[is_rejected]
        skipped = pd.concat([skipped, rejected[["subject", "session", "task", "trial"]].assign(reason = rejected["window"] + f" window rejected (ptp > {threshold} uV)")], ignore_index = True)
        metadata_all = metadata_all[~is_rejected]

    metadata_all = metadata_all.assign(normalization_group = get_normalization_group(metadata_all, config["normalization"]["group"]))
    metadata_per_split = dict()
    for split_name in SPLIT_NAMES :
        split_metadata = select_windows(metadata_all[metadata_all["split"] == split_name], config["selection"][split_name])
        if len(split_metadata) > 0 : metadata_per_split[split_name] = split_metadata
    if "train" not in metadata_per_split : raise ValueError("The training split is empty: check selection.train and the split options.")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Normalization statistics

    normalization_stats = None
    if config["normalization"]["method"] != "none" :
        saved_groups = sorted(set().union(*[set(split_metadata["normalization_group"]) for split_metadata in metadata_per_split.values()]))
        normalization_stats = compute_normalization_stats(metadata_all, saved_groups, config["normalization"], path_session_files, config["split"]["seed"])
        np.savez(os.path.join(path_dataset, "normalization_stats.npz"), group = normalization_stats["group"].to_numpy(dtype = str), ch_names = np.array(ch_names),
                 center = np.stack(normalization_stats["center"].values), scale = np.stack(normalization_stats["scale"].values))
        normalization_stats[["group", "source", "n_windows"]].to_csv(os.path.join(path_dataset, "normalization_stats.csv"), index = False)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Write the splits

    n_times = int(round(get_window_length(config) * fs))
    for split_name, split_metadata in metadata_per_split.items() :
        split_metadata = split_metadata.sort_values(["subject", "session", "task", "trial", "window"]).reset_index(drop = True)
        split_metadata.insert(0, "row", np.arange(len(split_metadata)))
        _write_split(split_metadata, normalization_stats, path_session_files, os.path.join(path_dataset, f"{split_name}.npy"), len(ch_names), n_times)
        split_metadata.drop(columns = ["session_file", "index_in_session_file"]).to_csv(os.path.join(path_dataset, f"{split_name}_metadata.csv"), index = False)
        metadata_per_split[split_name] = split_metadata

    skipped.to_csv(os.path.join(path_dataset, "skipped.csv"), index = False)
    with open(os.path.join(path_dataset, "config.toml"), "w") as config_file : toml.dump(config, config_file)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Description of the dataset (the info file is written last: it marks the dataset as complete)

    dataset_info = dict(
        config_hash     = config_hash,
        created         = datetime.datetime.now().isoformat(timespec = "seconds"),
        path_raw_data   = os.path.abspath(path_raw_data),
        ch_names        = ch_names,
        fs              = fs,
        n_times         = n_times,
        window_length_s = n_times / fs,
        units           = "uV" if normalization_stats is None else f"normalized ({config['normalization']['method']} per {config['normalization']['group']})",
        n_windows       = {split_name : len(split_metadata) for split_name, split_metadata in metadata_per_split.items()},
        n_skipped       = len(skipped),
    )
    write_readme(path_dataset, config, dataset_info, metadata_per_split, normalization_stats, skipped)
    if not keep_session_files : shutil.rmtree(path_session_files)
    with open(os.path.join(path_dataset, DATASET_INFO_FILE), "w") as info_file : json.dump(dataset_info, info_file, indent = 4)

    logger.info(f"Dataset created: {path_dataset}")
    return path_dataset

def _write_split(split_metadata : pd.DataFrame, normalization_stats : Optional[pd.DataFrame], path_session_files : str, path_npy : str, n_channels : int, n_times : int) -> None :
    """
    Write the windows of one split in a ``.npy`` file (row ``i`` = row ``i`` of the metadata), normalizing them if requested.

    The file is filled one recording at a time through a memory map, so the whole split never needs to be in memory.
    """

    output = np.lib.format.open_memmap(path_npy, mode = "w+", dtype = np.float32, shape = (len(split_metadata), 1, n_channels, n_times))
    if normalization_stats is not None : normalization_stats = normalization_stats.set_index("group")

    for session_file, file_metadata in split_metadata.groupby("session_file", sort = False) :
        session_windows = np.load(os.path.join(path_session_files, session_file), mmap_mode = "r")
        windows = np.asarray(session_windows[file_metadata["index_in_session_file"].values], dtype = np.float32)
        if normalization_stats is not None :
            # All the windows of a recording belong to the same normalization group (session, subject or global).
            group_stats = normalization_stats.loc[file_metadata["normalization_group"].iloc[0]]
            windows = (windows - group_stats["center"][None, None, :, None]) / group_stats["scale"][None, None, :, None]
        output[file_metadata["row"].values] = windows.astype(np.float32)

    output.flush()
    del output

def write_readme(path_dataset : str, config : dict, dataset_info : dict, metadata_per_split : dict, normalization_stats : Optional[pd.DataFrame], skipped : pd.DataFrame) -> None :
    """
    Write ``README.md`` inside the dataset folder: a human readable summary of the content of the dataset.
    """

    lines = [
        f"# Pain dataset `{dataset_info['config_hash']}`",
        "",
        f"Created on {dataset_info['created']} from `{dataset_info['path_raw_data']}` by `other/pain_dataset_scripts/pain_dataset.py`.",
        "",
        "## Content",
        "",
        f"- Channels ({len(dataset_info['ch_names'])}): {', '.join(dataset_info['ch_names'])}",
        f"- Sampling frequency: {dataset_info['fs']:g} Hz, window length: {dataset_info['window_length_s']:g} s ({dataset_info['n_times']} samples)",
        f"- Units: {dataset_info['units']}",
        f"- Windows: {', '.join(f'`{name}` = {list(PREDEFINED_WINDOWS.get(name, config['windows'].get(name, [])))} s' for name in config['windows']['use'])}"
        + (f", `rest` (step {config['windows']['rest']['step']} s)" if config["windows"]["rest"]["use"] else ""),
        f"- Preprocessing: reference `{config['preprocess']['reference']}`"
        + (f" (with `{config['preprocess']['add_reference_channel']}` added back)" if config["preprocess"]["add_reference_channel"] else "")
        + f", filters {[_describe_filter(filter_dict) for filter_dict in config['preprocess']['filters']] or 'none'}"
        + f", resampling {config['preprocess']['resample_freq'] or 'none'}",
        f"- Split: mode `{config['split']['mode']}`, seed {config['split']['seed']}",
        f"- Amplitude rejection: " + (f"peak-to-peak > {config['rejection']['ptp_threshold_uV']} uV in {config['rejection']['splits']}" if config["rejection"]["ptp_threshold_uV"] > 0 else "none"),
        f"- Normalization: `{config['normalization']['method']}`" + (f" per `{config['normalization']['group']}`, statistics from `{config['normalization']['reference']}`" if config["normalization"]["method"] != "none" else ""),
        "",
        "## Splits",
        "",
        "| split | selection | windows | subjects | windows per type | rating (median, missing) |",
        "|---|---|---|---|---|---|",
    ]
    for split_name, split_metadata in metadata_per_split.items() :
        windows_per_type = ", ".join(f"{name}: {count}" for name, count in split_metadata["window"].value_counts().sort_index().items())
        lines.append(f"| {split_name} | `{config['selection'][split_name] or 'all'}` | {len(split_metadata)} | {split_metadata['subject'].nunique()} | {windows_per_type} | "
                     f"{split_metadata['rating'].median():g}, {int(split_metadata['rating'].isna().sum())} |")
    lines += ["", "Subjects per split:", ""]
    for split_name, split_metadata in metadata_per_split.items() :
        lines.append(f"- {split_name}: {', '.join(sorted(split_metadata['subject'].unique()))}")
    if normalization_stats is not None :
        n_calibration = int((normalization_stats["source"] == "calibration").sum())
        lines += ["", f"Normalization groups: {len(normalization_stats)} ({n_calibration} with statistics from their own reference windows, see `normalization_stats.csv`)."]
    lines += [
        "",
        f"Skipped (see `skipped.csv`): {len(skipped)}" + (" (" + ", ".join(f"{reason}: {count}" for reason, count in skipped["reason"].value_counts().items()) + ")" if len(skipped) > 0 else ""),
        "",
        "## Files",
        "",
        "- `{split}.npy`: windows `[n, 1, channels, time]`, float32. Load with `load_split` (or `EEG_Dataset(path, labels, ch_list, lazy_load = True)`).",
        "- `{split}_metadata.csv`: one row per window, in the same order. The column `row` is the index in the `.npy` file (and the label of `EEG_Dataset`).",
        "- `config.toml`: the full config used to create the dataset.",
        "- `normalization_stats.npz` / `.csv`: per-channel center and scale of every normalization group (when the normalization is enabled).",
        "- `skipped.csv`: trials, windows and recordings not used, with the reason.",
        "- `dataset_info.json`: machine readable summary.",
        "",
    ]
    with open(os.path.join(path_dataset, "README.md"), "w") as readme_file : readme_file.write("\n".join(lines))

def _describe_filter(filter_dict : dict) -> str :
    """
    Short description of a filter for the README (e.g. ``'highpass 0.5 Hz (fir)'``).
    """

    if filter_dict["filter_type"] == "notch" : return f"notch {filter_dict['freqs']} Hz ({filter_dict['method']})"
    cutoffs = [f"{value:g}" for value in (filter_dict["l_freq"], filter_dict["h_freq"]) if value is not None]
    return f"{filter_dict['filter_type']} {'-'.join(cutoffs)} Hz ({filter_dict['method']})"

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Read a dataset created by prepare_dataset

def load_split(path_dataset : Union[str, os.PathLike], split_name : str, lazy_load : bool = True) -> tuple :
    """
    Read one split of a dataset created by :func:`prepare_dataset`.

    Parameters
    ----------
    path_dataset : str or os.PathLike
        The folder of the dataset (returned by :func:`prepare_dataset`).
    split_name : str
        One of ``'train'``, ``'validation'``, ``'test'``.
    lazy_load : bool, default True
        Forwarded to :class:`~jade.dataset.dataset_time.EEG_Dataset`: if True the windows are read from disk only when needed.

    Returns
    -------
    dataset : jade.dataset.dataset_time.EEG_Dataset
        The windows. The label of every window is its row in the metadata table (column ``row``).
    metadata : pandas.DataFrame
        One row per window (subject, session, trial, intensity, rating, window, ...).
    """

    from jade.dataset.dataset_time import EEG_Dataset

    path_npy = os.path.join(path_dataset, f"{split_name}.npy")
    if not os.path.isfile(path_npy) : raise FileNotFoundError(f"The split {repr(split_name)} does not exist in {path_dataset} (it is created only when it contains at least one window).")
    with open(os.path.join(path_dataset, DATASET_INFO_FILE)) as info_file : dataset_info = json.load(info_file)

    metadata = pd.read_csv(os.path.join(path_dataset, f"{split_name}_metadata.csv"))
    dataset  = EEG_Dataset(path_npy, metadata["row"].to_numpy(copy = True), dataset_info["ch_names"], fs = dataset_info["fs"], lazy_load = lazy_load)
    return dataset, metadata
