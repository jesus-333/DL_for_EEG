"""
Checks of the pain dataset pipeline (pain_dataset.py) on real data.

The script creates several small datasets (a few subjects) in a temporary folder and checks that:

- every saved window is equal to the same window recomputed independently (laser onset read from the BIDS events.tsv file instead of the markers of the .vmrk file, same preprocessing, same normalization);
- the splits are correct for every mode (subject, session, trial, none) and the two windows of a trial are always in the same split;
- the normalization statistics are computed on the right windows (the reference windows of the training split have mean 0 and std 1 per channel and group);
- the cache works (same config -> same folder, equivalent configs -> same hash);
- the selection filters, the rest windows, the custom windows, the amplitude rejection and the robust z-score work;
- the invalid configs are rejected.

Example (from the root of the repository)::

    python other/pain_dataset_scripts/check_pain_dataset.py --path_raw_data data/pain_EEG/raw_data_part1

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

import argparse
import copy
import os
import shutil
import sys
import tempfile
import time
import warnings

import mne
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pain_dataset

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore", category = RuntimeWarning)

parser = argparse.ArgumentParser(description = 'Check the pain dataset pipeline on real data.')
parser.add_argument('--path_raw_data', type = str, required = True, help = 'Root folder of the raw dataset (the one with the sub-* folders). Required.')
parser.add_argument('--n_jobs'       , type = int, default = 2   , help = 'Number of recordings processed at the same time. Default: 2.')
args = parser.parse_args()

# Small set of subjects, given in the different accepted formats.
SUBJECTS = [1, "sub-005", "10", 20]

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Support functions

def build_config(**sections) -> dict :
    """
    Build a checked config from the default one, overriding the given sections (e.g. split = {"mode" : "trial"}).
    """

    config = {"data" : {"subjects" : SUBJECTS}, "preprocess" : {"filters" : [{"filter_type" : "highpass", "l_freq" : 0.5, "method" : "fir"}]}}
    for section, values in sections.items() :
        config.setdefault(section, {}).update(values)
    return pain_dataset.check_config(config)

def check_raises(exception_type, function, description : str) -> None :
    """
    Check that ``function()`` raises ``exception_type``.
    """

    try :
        function()
    except exception_type :
        print(f"OK - rejected: {description}")
        return
    raise AssertionError(f"Not rejected: {description}")

def recompute_windows(config : dict, metadata : pd.DataFrame, path_dataset : str, split_name : str, n_check : int = 25) -> None :
    """
    Recompute ``n_check`` random windows of a split independently and compare them with the saved ones.
    The laser onset is read from the BIDS events.tsv file (not from the .vmrk markers used by the pipeline).
    """

    saved = np.load(os.path.join(path_dataset, f"{split_name}.npy"), mmap_mode = "r")
    stats = np.load(os.path.join(path_dataset, "normalization_stats.npz")) if config["normalization"]["method"] != "none" else None
    window_definitions = pain_dataset.get_window_definitions(config)
    rows = metadata.sample(min(n_check, len(metadata)), random_state = 0)
    cache = {}
    max_difference = 0
    for _, row in rows.iterrows() :
        key = (row["subject"], row["session"], row["task"])
        if key not in cache :
            path_recording = os.path.join(args.path_raw_data, row["subject"], row["session"], "eeg", f"{row['subject']}_{row['session']}_task-{row['task']}_eeg.vhdr")
            raw = mne.io.read_raw_brainvision(path_recording, preload = True)
            raw.drop_channels(["GSR_MR_100_finger"])
            raw = mne.add_reference_channels(raw, "FCz")
            raw.set_eeg_reference("average", projection = False)
            raw.filter(l_freq = 0.5, h_freq = None, method = "fir")
            events = pd.read_csv(path_recording.replace("_eeg.vhdr", "_events.tsv"), sep = "\t")
            cache[key] = (raw.get_data() * 1e6, raw.info["sfreq"], events)
        data, fs, events = cache[key]

        if row["window"] == pain_dataset.REST_WINDOW_NAME :
            # The resting state files contain only the rest period (see pain_dataset.get_rest_interval): the windows start from the beginning of the file.
            first_sample = int(round(row["window_start_s"] * fs))
        else :
            # The laser of trial k is the k-th laser among the trials (all the trials of the checked subjects have a laser).
            laser_onsets = events[events["type"] == "Laser"]["onset"].values
            first_sample = int(round((laser_onsets[int(row["trial"]) - 1] + window_definitions[row["window"]][0]) * fs))
        expected = data[:, first_sample : first_sample + saved.shape[-1]]
        if stats is not None :
            group = row["subject"] + "_" + row["session"] if config["normalization"]["group"] == "session" else (row["subject"] if config["normalization"]["group"] == "subject" else "global")
            index_group = list(stats["group"]).index(group)
            expected = (expected - stats["center"][index_group][:, None]) / stats["scale"][index_group][:, None]
        max_difference = max(max_difference, np.abs(saved[int(row["row"]), 0] - expected).max())
    assert max_difference < 1e-3, f"Saved windows differ from the recomputed ones (max difference {max_difference})"
    print(f"OK - {len(rows)} windows of {split_name} equal to the independent recomputation (max difference {max_difference:.2e})")

def check_normalization(path_dataset : str, config : dict) -> None :
    """
    Check that the reference windows have mean 0 and std 1 per channel in every group (train groups, and calibration groups in their own split).
    """

    stats_table = pd.read_csv(os.path.join(path_dataset, "normalization_stats.csv"))
    worst_mean, worst_std = 0, 0
    for split_name in pain_dataset.SPLIT_NAMES :
        if not os.path.isfile(os.path.join(path_dataset, f"{split_name}.npy")) : continue
        data, metadata = np.load(os.path.join(path_dataset, f"{split_name}.npy")), pd.read_csv(os.path.join(path_dataset, f"{split_name}_metadata.csv"))
        metadata = pain_dataset.select_windows(metadata, config["normalization"]["reference"])
        groups = pain_dataset.get_normalization_group(metadata, config["normalization"]["group"])
        for group in groups.unique() :
            source = stats_table.set_index("group").loc[group, "source"]
            # Train groups: check on the train split. Calibration groups: check on the split that contains them.
            if (source == "train") != (split_name == "train") : continue
            values = data[metadata["row"].values[groups.values == group], 0]
            worst_mean = max(worst_mean, np.abs(values.mean(axis = (0, 2))).max())
            worst_std  = max(worst_std, np.abs(values.std(axis = (0, 2)) - 1).max())
    assert worst_mean < 1e-3 and worst_std < 1e-3, f"Reference windows not normalized (max |mean| {worst_mean}, max |std - 1| {worst_std})"
    print(f"OK - reference windows have mean 0 and std 1 in every group (max |mean| {worst_mean:.1e}, max |std - 1| {worst_std:.1e})")

def load_all_metadata(path_dataset : str) -> pd.DataFrame :
    """
    Read the metadata of every split of a dataset in a single table.
    """

    tables = []
    for split_name in pain_dataset.SPLIT_NAMES :
        path_metadata = os.path.join(path_dataset, f"{split_name}_metadata.csv")
        if os.path.isfile(path_metadata) : tables.append(pd.read_csv(path_metadata))
    return pd.concat(tables, ignore_index = True)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Checks

if __name__ == "__main__" :
    path_output = tempfile.mkdtemp(prefix = "pain_dataset_check_")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Split by subject (cross-subject), z-score per session

    config = build_config(split = {"mode" : "subject", "validation_fraction" : 0.25, "test_fraction" : 0.25}, selection = {"test" : ""})
    path_dataset = pain_dataset.prepare_dataset(config, args.path_raw_data, path_output, n_jobs = args.n_jobs)
    metadata = load_all_metadata(path_dataset)
    subjects_per_split = metadata.groupby("split")["subject"].apply(set)
    assert all(len(subjects_per_split[a] & subjects_per_split[b]) == 0 for a in subjects_per_split.index for b in subjects_per_split.index if a != b)
    assert set(metadata[metadata["split"] != "test"]["window"]) == {"pre"} and set(metadata[metadata["split"] == "test"]["window"]) == {"pre", "post"}
    print("OK - split by subject: no subject in two splits, selection applied")
    recompute_windows(config, pd.read_csv(os.path.join(path_dataset, "test_metadata.csv")), path_dataset, "test")
    recompute_windows(config, pd.read_csv(os.path.join(path_dataset, "train_metadata.csv")), path_dataset, "train")
    check_normalization(path_dataset, config)

    # Dataset read through EEG_Dataset (lazy), labels = rows
    dataset, metadata_train = pain_dataset.load_split(path_dataset, "train", lazy_load = True)
    x, label = dataset[5]
    assert x.shape == (1, 65, 1000) and int(label) == 5 and len(dataset) == len(metadata_train)
    assert torch.equal(x, torch.from_numpy(np.load(os.path.join(path_dataset, "train.npy"))[5]))
    print("OK - load_split returns an EEG_Dataset with label = row of the metadata")

    # Cache: same config -> reused immediately; equivalent config (subjects written differently) -> same hash
    start = time.time()
    assert pain_dataset.prepare_dataset(config, args.path_raw_data, path_output) == path_dataset and time.time() - start < 2
    equivalent_config = copy.deepcopy(config)
    equivalent_config["data"]["subjects"] = ["sub-001", "sub-005", "sub-010", "sub-020"]
    assert pain_dataset.compute_config_hash(pain_dataset.check_config(equivalent_config)) == pain_dataset.compute_config_hash(config)
    print("OK - cache reused, equivalent configs have the same hash")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Single subject, split by trial

    config = build_config(data = {"subjects" : [1]}, split = {"mode" : "trial", "validation_fraction" : 0.1, "test_fraction" : 0.2}, selection = {"test" : ""})
    path_dataset = pain_dataset.prepare_dataset(config, args.path_raw_data, path_output, n_jobs = args.n_jobs)
    metadata = load_all_metadata(path_dataset)
    trial_splits = metadata.groupby(["session", "trial"])["split"].nunique()
    test_trials = metadata[metadata["split"] == "test"].groupby("session")["trial"].nunique()
    assert trial_splits.max() == 1 and (test_trials == 16).all(), (trial_splits.max(), test_trials)
    print(f"OK - single subject split by trial: 16 test trials per session (20 %), the windows of a trial never in two splits")
    check_normalization(path_dataset, config)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Split by session, setup 2 (normal = post-laser windows of no-pain trials), robust z-score per subject, rejection

    config = build_config(split = {"mode" : "session", "train_sessions" : [1], "test_sessions" : ["ses-2"]},
                          selection = {"train" : "window == 'post' and rating <= 10", "validation" : "window == 'post' and rating <= 10", "test" : "window == 'post'"},
                          normalization = {"method" : "robust_zscore", "group" : "subject", "reference" : "window == 'post' and rating <= 10"},
                          rejection = {"ptp_threshold_uV" : 150})
    path_dataset = pain_dataset.prepare_dataset(config, args.path_raw_data, path_output, n_jobs = args.n_jobs)
    metadata = load_all_metadata(path_dataset)
    assert set(metadata[metadata["split"] != "test"]["session"]) == {"ses-1"} and set(metadata[metadata["split"] == "test"]["session"]) == {"ses-2"}
    assert (metadata[metadata["split"] != "test"]["rating"] <= 10).all() and (metadata[metadata["split"] != "test"]["ptp_max_uV"] <= 150).all()
    assert (metadata[metadata["split"] == "test"]["ptp_max_uV"] > 150).any(), "The test split should keep the windows above the threshold"
    print("OK - split by session, selection of setup 2, rejection only in train/validation")
    recompute_windows(config, pd.read_csv(os.path.join(path_dataset, "test_metadata.csv")), path_dataset, "test")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Rest windows + custom windows, no normalization

    config = build_config(data = {"subjects" : [1, 5]}, windows = {"use" : ["custom_normal", "post"], "custom_normal" : [-2.0, -1.0], "rest" : {"use" : True, "length" : 1.0, "step" : 0.5}},
                          split = {"mode" : "none"}, selection = {"train" : ""}, normalization = {"method" : "none"})
    path_dataset = pain_dataset.prepare_dataset(config, args.path_raw_data, path_output, n_jobs = args.n_jobs)
    metadata = load_all_metadata(path_dataset)
    n_rest = metadata[metadata["window"] == "rest"].groupby(["subject", "session"]).size()
    assert set(metadata["window"]) == {"custom_normal", "post", "rest"} and n_rest.min() >= 599, n_rest
    print(f"OK - rest windows (step 0.5 s: {n_rest.min()}-{n_rest.max()} per recording) and custom windows")
    recompute_windows(config, metadata, path_dataset, "train")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Invalid configs

    check_raises(ValueError, lambda : build_config(windows = {"use" : ["pre", "custom_test"], "custom_test" : [0.0, 2.0]}), "windows of different length")
    check_raises(ValueError, lambda : build_config(windows = {"use" : ["custom_test"], "custom_test" : [2.5, 3.5]}), "window after the cue")
    check_raises(ValueError, lambda : build_config(windows = {"use" : ["custom_normal"]}), "custom window without start / end")
    check_raises(ValueError, lambda : build_config(windows = {"use" : ["middle"]}), "unknown window")
    check_raises(ValueError, lambda : build_config(split = {"mode" : "random"}), "unknown split mode")
    check_raises(ValueError, lambda : build_config(data = {"subjects" : ["s1"]}), "invalid subject name")
    check_raises(ValueError, lambda : build_config(preprocess = {"filters" : [{"filter_type" : "highpass"}]}), "high-pass without cutoff (jade filter_config)")
    check_raises(ValueError, lambda : build_config(normalisation = {}), "unknown section")
    check_raises(ValueError, lambda : pain_dataset.assign_splits(pd.DataFrame(dict(subject = ["sub-001"], session = ["ses-1"], task = ["varPain"], trial = [1])),
                                                                 dict(build_config()["split"])), "split by subject with a single subject")
    with warnings.catch_warnings(record = True) :
        warnings.simplefilter("always")
        build_config(windows = {"use" : ["custom_test"], "custom_test" : [2.5, 3.5], "allow_outside_trial_limits" : True})
    print("OK - window outside the limits accepted with a warning when allow_outside_trial_limits = true")

    shutil.rmtree(path_output)
    print("\nAll checks passed")
