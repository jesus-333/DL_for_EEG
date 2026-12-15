"""
Prepare the multi config files of a multi-training of the hvEEGNet_V2 model.

The script has no CLI arguments : all the parameters are in the settings sections below. Run it from the root of the repository :

    python ./training/hvEEGNet_V2/prepapare_multitraining_config.py

It writes the multi config files read by `training/0_launch_sbatch_multi_training.sh` inside training/config/multi_config/<experiment_name>/ :
- model.toml    : the hyperparameters of the model ([acm] and, optionally, [hveegnet]). Written only if model_search_space is not empty.
- training.toml : the training hyperparameters (e.g. epochs, batch_size). Written only if training_search_space is not empty.
- dataset.toml  : the datasets and subjects of each run (the list of datasets of the multi-dataset config).
- summary.json  : the content of every run (hyperparameters and datasets), to know what run rNN was. Not read by the launcher.
At the end, the script prints the settings to copy in 0_launch_sbatch_multi_training.sh.

How the runs are built
----------------------
1. Hyperparameter settings. A search space is a dict with the same structure of the toml config, where each value is the LIST of the candidate values,
   e.g. {"acm" : {"n_heads" : [1, 2], "use_learned_score" : [False, True]}}. A candidate can be a list itself (e.g. one width per head : [[10.0, 30.0]]).
   - search_mode = "grid"   : one setting for every combination of the candidate values (model and training spaces together).
   - search_mode = "random" : n_random_settings settings, each picking one candidate value per hyperparameter at random (without repeating a combination).
   Every model setting is merged over the starting model config and validated with hvEEGNet_V2_config. Invalid combinations (e.g. kernel_width_range_deg
   together with a list of widths) are skipped, with a message.
2. Dataset draws. A draw is a selection of datasets, each one with its subjects.
   - dataset_selection = "random" : n_dataset_draws random draws, with n_datasets datasets taken from dataset_pool (required_datasets are always included)
                                    and n_subjects_per_dataset subjects taken from each dataset.
   - dataset_selection = "fixed"  : the draws written in fixed_dataset_draws.
3. Runs = every setting trained on every draw (paired draws : all the settings see the same data). So n_runs = n_settings * n_draws,
   in the order (setting 0, draw 0), (setting 0, draw 1), ..., (setting 1, draw 0), ...

The train/test split of each dataset is given by DATASET_SPLIT (see below), since every moabb dataset names its sessions in its own way.
See other/analysis/hvEEGNet/moabb_sessions_runs_map.json for the session and run names of the moabb datasets.

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

import copy
import itertools
import json
import os

import moabb.datasets as mdb
import numpy as np
import toml

from jade.config import hvEEGNet_V2_config

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Settings (General)

experiment_name = "test_1"

# Seed of the random choices of this script (random settings, datasets and subjects). Same seed and settings -> same config files.
# The datasets and subjects drawn depend only on this seed and on the dataset settings, not on the hyperparameter search.
generator_seed = 42

# If False, the script stops when the experiment folder already contains config files.
overwrite = True

# Starting config of the model. Used to validate the model settings (the launcher merges the model multi config over the same file).
path_starting_model_config = "./training/config/starting_config/model/hvEEGNet_V2.toml"

# Name of the starting dataset config used by the launcher (only printed at the end, as a reminder).
starting_dataset_config_name = "dataset_hvEEGNet_V2"

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Settings (Hyperparameter search)

search_mode = "grid"     # "grid" or "random"
n_random_settings = 10   # Number of settings with search_mode = "random"

# Model hyperparameters. Same structure of the model toml config ([acm] and [hveegnet] sections), each value is the list of candidate values.
# Hyperparameters not written here keep the value of the starting model config. Uncomment the ones to explore.
model_search_space = {
    "acm" : {
        # "virtual_channel_names"            : [["Fp1", "Fp2", ...]],   # One candidate = a whole list of channel names
        # "learn_virtual_positions"          : [False, True],
        # "template"                         : ["colin27_1005"],
        "n_heads"                          : [1],
        # "initial_kernel_width_deg"         : [20.0, 30.0],            # Or one width per head, e.g. [[10.0, 30.0]]
        # "kernel_width_range_deg"           : [[10.0, 40.0]],          # Not together with a list of widths in initial_kernel_width_deg
        # "use_null_logit"                   : [True, False],
        # "coverage_angle_deg"               : [45.0, 60.0],
        # "use_learned_score"                : [False, True],
        # "spherical_harmonics_degree"       : [2, 4],
        # "attention_dimension"              : [16, 32],
        # "decoder_type"                     : ["separate", "tied"],
        # "decoder_initial_kernel_width_deg" : [20.0],
    },
    # "hveegnet" : {
    #     "D" : [2, 4],
    # },
}

# Training hyperparameters (top-level keys of the training config). Same rules of model_search_space.
training_search_space = {
    # "epochs"     : [80],
    # "batch_size" : [30],
}

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Settings (Datasets)

# Train/test split of each dataset, i.e. the keys added to its entry in the dataset config (see training/config/starting_config/dataset/dataset.toml).
# The session names are the moabb ones (see other/analysis/hvEEGNet/moabb_sessions_runs_map.json, made with subject 1 only : other subjects may have
# fewer sessions, e.g. Zuo2025 and Chang2025. A subject without a listed session simply gives no trials for it).
# A dataset can be used only if it is in this dict.
DATASET_SPLIT = {
    "BNCI2014_001"      : {"use_original_split" : True},                                            # Sessions "0train" / "1test"
    "BNCI2015_004"      : {"train_sessions" : ["0"], "test_sessions" : ["1"]},                      # Two days
    "Yang2025"          : {"train_sessions" : ["0", "1"], "test_sessions" : ["2"]},                 # Three days
    "Zhou2020"          : {"train_sessions" : ["0", "1", "2", "3", "4"], "test_sessions" : ["5", "6"]}, # Seven days
    "Lee2019_MI"        : {"train_sessions" : ["1"], "test_sessions" : ["2"]},                      # Two days (check that the HPC moabb loads session "2")
    "Chang2025"         : {"train_sessions" : ["0", "1"], "test_sessions" : ["2"]},                 # MI sessions (3 for subject 1, 4 in the paper)
    "Zuo2025"           : {"train_sessions" : ["01", "02", "03"], "test_sessions" : ["04", "05"]},  # Five days, some sessions missing for 12 subjects
    "Schirrmeister2017" : {"use_original_split" : True},                                            # One session, runs "0train" / "1test"
}

dataset_selection = "random"  # "random" or "fixed"

# --- dataset_selection = "random" ---
# Number of different draws. Every hyperparameter setting is trained on each draw.
n_dataset_draws = 10
# Datasets that can be drawn, and datasets always included in every draw (they must also be in dataset_pool).
dataset_pool      = ["BNCI2014_001", "BNCI2015_004", "Yang2025", "Zhou2020", "Lee2019_MI", "Chang2025", "Zuo2025", "Schirrmeister2017"]
required_datasets = ["BNCI2014_001", "Zuo2025", "BNCI2015_004"]
# Number of datasets of each draw (required ones included) : an int, [min, max] (random in the range, extremes included) or None (all the pool).
# With None every draw has all the datasets of dataset_pool and only the subjects are random.
n_datasets = [2, 4]
# Number of subjects taken from each dataset : an int, [min, max] or None (all the subjects). Capped at the number of subjects of the dataset.
n_subjects_per_dataset = 2

# --- dataset_selection = "fixed" ---
# One dict for each draw : {dataset name : list of subjects}. None instead of the list means all the subjects of the dataset.
fixed_dataset_draws = [
    {"BNCI2014_001" : [1, 2, 3], "BNCI2015_004" : [1, 2, 3], "Yang2025" : [1, 2, 3]},
]

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Functions

def flatten_search_space(search_space : dict, prefix : tuple = ()) -> list :
    """
    Convert a nested search space in a list of (path, candidate values), e.g. ({"acm" : {"n_heads" : [1, 2]}}) -> [(("acm", "n_heads"), [1, 2])].
    A dict is a section of the config, any other value must be the list of the candidate values.
    """
    flat_list = []
    for key, value in search_space.items() :
        path = prefix + (key,)
        if isinstance(value, dict) :
            flat_list += flatten_search_space(value, path)
        elif isinstance(value, list) and len(value) > 0 :
            flat_list.append((path, value))
        else :
            raise ValueError(f"The search space value of {'.'.join(path)} must be a non-empty list of candidate values (or a dict for a section), got {value!r}")
    return flat_list

def set_nested(config_dict : dict, path : tuple, value) -> None :
    """Set config_dict[path[0]][path[1]]...[path[-1]] = value, creating the intermediate sections."""
    for key in path[:-1] :
        config_dict = config_dict.setdefault(key, {})
    config_dict[path[-1]] = copy.deepcopy(value)

def merge_config(starting_config : dict, override_config : dict) -> dict :
    """Merge override_config over starting_config as 0_prepare_multi_config.py does (tables merged key by key, every other value replaced)."""
    merged = copy.deepcopy(starting_config)
    for key, value in override_config.items() :
        if isinstance(value, dict) and isinstance(merged.get(key), dict) :
            merged[key] = merge_config(merged[key], value)
        else :
            merged[key] = copy.deepcopy(value)
    return merged

def combination_to_setting(flat_space : list, combination : tuple) -> dict :
    """Build the setting dict {"model" : {...}, "training" : {...}} from the chosen indices (one for each hyperparameter of flat_space)."""
    setting = {"model" : {}, "training" : {}}
    for (path, candidates), idx_candidate in zip(flat_space, combination) :
        set_nested(setting, path, candidates[idx_candidate])
    return setting

def check_model_setting(starting_model_config : dict, model_setting : dict) -> str :
    """Return an empty string if the model setting merged over the starting model config is a valid hvEEGNet_V2_config, otherwise the error message."""
    try :
        hvEEGNet_V2_config.from_dict(merge_config(starting_model_config, model_setting))
    except Exception as e :
        return f"{type(e).__name__}: {e}"
    return ""

def get_settings(flat_space : list, starting_model_config : dict, rng : np.random.Generator) -> list :
    """Create the list of the valid hyperparameter settings (grid or random)."""
    n_candidates_list = [len(candidates) for _, candidates in flat_space]
    n_combinations = int(np.prod(n_candidates_list)) if len(n_candidates_list) > 0 else 1

    # Order in which the combinations are tried : all of them (grid), or in a random order (random)
    if search_mode == "grid" :
        combination_iterator = itertools.product(*[range(n) for n in n_candidates_list])
        n_wanted = n_combinations
    elif search_mode == "random" :
        if n_random_settings > n_combinations :
            print(f"WARNING : n_random_settings = {n_random_settings} but the search space has only {n_combinations} combinations. All of them are used.")
        n_wanted = min(n_random_settings, n_combinations)
        # A random permutation of the combinations (decoded from their index), so no combination is repeated
        def random_combinations() :
            for idx in rng.permutation(n_combinations) :
                yield tuple(int(i) for i in np.unravel_index(int(idx), n_candidates_list)) if len(n_candidates_list) > 0 else ()
        combination_iterator = random_combinations()
    else :
        raise ValueError(f"search_mode must be 'grid' or 'random', got {search_mode!r}")

    settings_list = []
    checked_model_settings = {}  # Validation result of each model setting (the same model setting appears once for every training combination)
    n_skipped = 0
    for combination in combination_iterator :
        setting = combination_to_setting(flat_space, combination)
        model_key = json.dumps(setting["model"], sort_keys = True)
        if model_key not in checked_model_settings :
            checked_model_settings[model_key] = check_model_setting(starting_model_config, setting["model"])
            if checked_model_settings[model_key] : print(f"Skipped invalid model setting {setting['model']} -> {checked_model_settings[model_key]}")
        if checked_model_settings[model_key] :
            n_skipped += 1
            continue
        settings_list.append(setting)
        if len(settings_list) == n_wanted : break

    if len(settings_list) == 0 : raise ValueError("No valid hyperparameter setting : every combination was rejected by hvEEGNet_V2_config (see the messages above).")
    if n_skipped > 0 : print(f"{n_skipped} combinations skipped because their model setting is invalid.")
    if search_mode == "random" and len(settings_list) < n_wanted : print(f"WARNING : only {len(settings_list)} valid settings (of {n_wanted} requested) : the search space has no more valid combinations.")

    return settings_list

def draw_count(count, max_value : int, rng : np.random.Generator, name : str) -> int :
    """Resolve a count given as int, [min, max] or None (= max_value). The result is capped at max_value."""
    if count is None : return max_value
    if isinstance(count, int) and not isinstance(count, bool) :
        value = count
    elif isinstance(count, (list, tuple)) and len(count) == 2 and count[0] <= count[1] :
        value = int(rng.integers(count[0], count[1], endpoint = True))
    else :
        raise ValueError(f"{name} must be an int, a [min, max] pair or None, got {count!r}")
    if value < 1 : raise ValueError(f"{name} must be at least 1, got {value}")
    return min(value, max_value)

def get_subject_list(dataset_name : str) -> list :
    """List of the subjects of a moabb dataset (no download)."""
    return list(getattr(mdb, dataset_name)().subject_list)

def check_dataset_name(dataset_name : str) -> None :
    if dataset_name not in DATASET_SPLIT : raise ValueError(f"Dataset {dataset_name} has no train/test split in DATASET_SPLIT. Add it there first.")
    if not hasattr(mdb, dataset_name)    : raise ValueError(f"Dataset {dataset_name} not found in moabb.datasets.")

def get_dataset_draws(rng : np.random.Generator) -> list :
    """Create the list of the dataset draws. Each draw is a dict {dataset name : sorted list of subjects}."""
    draw_list = []
    if dataset_selection == "random" :
        for dataset_name in dataset_pool : check_dataset_name(dataset_name)
        missing_required = [name for name in required_datasets if name not in dataset_pool]
        if missing_required : raise ValueError(f"The required datasets {missing_required} must also be in dataset_pool.")

        subject_list_per_dataset = {name : get_subject_list(name) for name in dataset_pool}
        optional_datasets = [name for name in dataset_pool if name not in required_datasets]

        for _ in range(n_dataset_draws) :
            n_datasets_draw = max(draw_count(n_datasets, len(dataset_pool), rng, "n_datasets"), len(required_datasets))
            chosen_optional = rng.choice(optional_datasets, size = n_datasets_draw - len(required_datasets), replace = False).tolist() if n_datasets_draw > len(required_datasets) else []
            draw = {}
            # Datasets in the order of dataset_pool, so the same dataset has the same position in every draw
            for dataset_name in [name for name in dataset_pool if name in required_datasets or name in chosen_optional] :
                all_subjects = subject_list_per_dataset[dataset_name]
                n_subjects = draw_count(n_subjects_per_dataset, len(all_subjects), rng, "n_subjects_per_dataset")
                draw[dataset_name] = sorted(int(s) for s in rng.choice(all_subjects, size = n_subjects, replace = False))
            draw_list.append(draw)
    elif dataset_selection == "fixed" :
        if len(fixed_dataset_draws) == 0 : raise ValueError("fixed_dataset_draws is empty.")
        for draw_fixed in fixed_dataset_draws :
            draw = {}
            for dataset_name, subjects in draw_fixed.items() :
                check_dataset_name(dataset_name)
                all_subjects = get_subject_list(dataset_name)
                if subjects is None : subjects = all_subjects
                unknown_subjects = [s for s in subjects if s not in all_subjects]
                if unknown_subjects : raise ValueError(f"Subjects {unknown_subjects} are not in dataset {dataset_name} (subjects : {all_subjects}).")
                draw[dataset_name] = sorted(int(s) for s in subjects)
            draw_list.append(draw)
    else :
        raise ValueError(f"dataset_selection must be 'random' or 'fixed', got {dataset_selection!r}")

    return draw_list

def draw_to_dataset_entry(draw : dict) -> dict :
    """Dataset multi config entry of a draw : the whole list of datasets (it replaces the [[datasets]] list of the starting dataset config)."""
    dataset_list = []
    for dataset_name, subjects in draw.items() :
        dataset_dict = {"dataset_name" : dataset_name, "subjects" : subjects}
        dataset_dict.update(copy.deepcopy(DATASET_SPLIT[dataset_name]))
        dataset_list.append(dataset_dict)
    return {"datasets" : dataset_list}

def write_multi_config(path_file : str, array_name : str, entry_list : list) -> None :
    """Write a multi config file (a single array of tables, one entry per run) and check that it reads back the same."""
    with open(path_file, "w") as f :
        f.write(f"# Generated by training/hvEEGNet_V2/prepapare_multitraining_config.py (experiment {experiment_name}). One entry for each run.\n\n")
        toml.dump({array_name : entry_list}, f)
    if toml.load(path_file)[array_name] != entry_list : raise RuntimeError(f"The file {path_file} does not read back the same entries that were written.")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Check the settings and the output folder

if not os.path.isdir("./training/config/multi_config") : raise RuntimeError("Run the script from the root of the repository (./training/config/multi_config not found).")

path_to_save_configs = f"./training/config/multi_config/{experiment_name}"
output_file_names = ["model.toml", "training.toml", "dataset.toml", "summary.json"]
existing_files = [name for name in output_file_names if os.path.exists(os.path.join(path_to_save_configs, name))]
if existing_files and not overwrite : raise RuntimeError(f"{path_to_save_configs} already contains {existing_files}. Change experiment_name or set overwrite = True.")

# Two independent generators : the dataset draws do not change when the hyperparameter search changes (same generator_seed -> same data)
rng_settings = np.random.default_rng([generator_seed, 0])
rng_datasets = np.random.default_rng([generator_seed, 1])
starting_model_config = toml.load(path_starting_model_config)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Hyperparameter settings and dataset draws

flat_space = [(("model",) + path, candidates) for path, candidates in flatten_search_space(model_search_space)]
flat_space += [(("training",) + path, candidates) for path, candidates in flatten_search_space(training_search_space)]

settings_list = get_settings(flat_space, starting_model_config, rng_settings)
draw_list     = get_dataset_draws(rng_datasets)

# Runs = every setting on every draw
run_list = [(idx_setting, idx_draw) for idx_setting in range(len(settings_list)) for idx_draw in range(len(draw_list))]

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Write the multi config files

# Remove the files of a previous generation (overwrite = True), so that an old model.toml or training.toml is not used by mistake
for name in existing_files : os.remove(os.path.join(path_to_save_configs, name))
os.makedirs(path_to_save_configs, exist_ok = True)

written_files = []
if len(flatten_search_space(model_search_space)) > 0 :
    write_multi_config(os.path.join(path_to_save_configs, "model.toml"), "model", [settings_list[idx_setting]["model"] for idx_setting, _ in run_list])
    written_files.append("model")
if len(flatten_search_space(training_search_space)) > 0 :
    write_multi_config(os.path.join(path_to_save_configs, "training.toml"), "training_config", [settings_list[idx_setting]["training"] for idx_setting, _ in run_list])
    written_files.append("training")
write_multi_config(os.path.join(path_to_save_configs, "dataset.toml"), "dataset", [draw_to_dataset_entry(draw_list[idx_draw]) for _, idx_draw in run_list])
written_files.append("dataset")

summary = {
    "experiment_name"   : experiment_name,
    "generator_seed"    : generator_seed,
    "search_mode"       : search_mode,
    "dataset_selection" : dataset_selection,
    "n_settings"        : len(settings_list),
    "n_dataset_draws"   : len(draw_list),
    "n_runs"            : len(run_list),
    "runs"              : [
        {"run" : f"r{idx_run:02d}", "setting" : idx_setting, "draw" : idx_draw, "model" : settings_list[idx_setting]["model"], "training" : settings_list[idx_setting]["training"], "datasets" : draw_list[idx_draw]}
        for idx_run, (idx_setting, idx_draw) in enumerate(run_list)
    ],
}
with open(os.path.join(path_to_save_configs, "summary.json"), "w") as f : json.dump(summary, f, indent = 4)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Print the summary and the settings for the launcher

print(f"\n{len(settings_list)} settings x {len(draw_list)} dataset draws = {len(run_list)} runs. Files saved in {path_to_save_configs}/")
for idx_draw, draw in enumerate(draw_list) : print(f"  draw {idx_draw} : {draw}")

print("\nSettings for training/0_launch_sbatch_multi_training.sh :")
print(f'dataset_config_name="{starting_dataset_config_name}"')
for config_name in ["dataset", "model", "training"] :
    value = f"{experiment_name}/{config_name}" if config_name in written_files else ""
    print(f'multi_{config_name}_config_name="{value}"')
print(f'multi_group_name="{experiment_name}"   # optional')
