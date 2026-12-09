"""
Prepare the starting config files of every run of a multi-training (used by 0_launch_sbatch_multi_training.sh).

A multi-training launches N training runs, each one with its own set of hyperparameters.
The hyperparameters that change between the runs are written in the multi config files (./config/multi_config/).
Each multi config file contains a single array of tables (the name of the array does not matter), with one entry for each run, e.g.

    [[model]]
    attention_dimension = 16
    [model.hveegnet]
    D = 2

    [[model]]
    attention_dimension = 32
    [model.hveegnet]
    D = 4

For each run i, the entry i of every multi config file is merged over the corresponding starting config (./config/starting_config/) :
- only the keys written in the entry are changed, the others keep the value of the starting config.
- nested tables (e.g. [model.hveegnet]) are merged in the same way, key by key.
- every other value (numbers, strings, arrays, arrays of tables) is replaced as a whole. E.g. subjects = [1, 5, 7] replaces the whole list of subjects,
  and a [[dataset.datasets]] list in an entry replaces the whole list of datasets of a multi-dataset config (so every dataset of the list must be complete).
- keys that are not in the starting config are added. As for a single training, they are checked later by 0_prepare_config.py (jade config validation).
This is NOT a grid search : the runs are the N entries, not the combinations of the values.

Every multi config file used must have the same number of entries, otherwise an error is thrown.

The merged config files of run i are saved inside <path_output_folder>/run_<ii>/ (e.g. run_00/model.toml), with the same names used for the arguments
(dataset.toml, filter.toml, model.toml, training.toml, loss.toml, optimizer.toml, dataloader.toml, lr_scheduler.toml, wandb.toml).
A file is created only if the corresponding starting config is provided. These files are the input of 0_prepare_config.py, that creates the final config of the run.

Two extra settings are handled :
- slurm : if a multi slurm config is provided, the entries contain the SLURM parameters to change for each run (time, mem, partition, qos).
  The keys of entry i are saved in run_<ii>/slurm.toml (flat, only the keys written in the entry). The other parameters use the values of the shell script.
- wandb group : if wandb is used, the group of every run is set to --wandb_group, so the runs of a multi-training are shown together in the wandb UI.
  A group written in the multi wandb config has the priority.

Arguments :
- --path_<name>_config       : path to the starting config files, as for 0_prepare_config.py (empty string or not given = config not used)
- --path_multi_<name>_config : path to the multi config files (empty string or not given = the config does not change between runs)
                               <name> is one of dataset, filter, model, training, loss, optimizer, lr_scheduler, wandb, slurm (multi only)
- --wandb_group              : name of the wandb group of the runs (optional)
- --path_output_folder       : folder where the run_<ii>/ folders are created (required)

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# CLI Arguments

import argparse

# Configs that can be changed by a multi config file. The dataloader is also accepted as starting config, to pass it to 0_prepare_config.py, but it has no multi config.
config_name_list = ['dataset', 'filter', 'model', 'training', 'loss', 'optimizer', 'lr_scheduler', 'wandb']
starting_config_name_list = config_name_list + ['dataloader']

parser = argparse.ArgumentParser(description = 'Create the starting config files (in toml format) of every run of a multi-training')
for config_name in starting_config_name_list :
    parser.add_argument(f'--path_{config_name}_config', type = str, default = None, help = f'Path to the starting {config_name} toml config file.')
for config_name in config_name_list + ['slurm'] :
    parser.add_argument(f'--path_multi_{config_name}_config', type = str, default = None, help = f'Path to the multi {config_name} toml config file (one entry for each run).')
parser.add_argument('--wandb_group'       , type = str, default = None, help = 'Name of the wandb group of the runs. Used only if wandb is used. A group written in the multi wandb config has the priority.')
parser.add_argument('--path_output_folder', type = str, default = None, help = 'Folder where the run_<ii>/ folders with the merged config files are created. Required.')

args = parser.parse_args()

# Convert to None empty strings (the shell script passes the unused configs as empty strings)
for arg in vars(args) :
    if getattr(args, arg) == '' :
        setattr(args, arg, None)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

import copy
import os
import toml

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Functions

def read_toml_file(path_toml_file : str) -> dict :
    """
    Read a toml file and return it as a dictionary. An error is thrown if the file does not exist.
    """
    if not os.path.isfile(path_toml_file) :
        raise FileNotFoundError(f'The toml config file {path_toml_file} does not exist.')
    return toml.load(path_toml_file)


def read_multi_config(path_multi_config : str) -> list :
    """
    Read a multi config file and return the list of its entries (one dictionary for each run).

    The file must contain a single top-level key, an array of tables. Its name does not matter.

    Parameters
    ----------
    path_multi_config : str
        Path to the multi config file.

    Returns
    -------
    list of dict
        The entries of the file, in the order they are written.
    """
    multi_config_dict = read_toml_file(path_multi_config)

    if len(multi_config_dict) != 1 :
        raise ValueError(f'The multi config file {path_multi_config} must contain a single array of tables ([[name]] entries), found the top-level keys {list(multi_config_dict.keys())}.')

    array_name, entry_list = next(iter(multi_config_dict.items()))
    if not isinstance(entry_list, list) or len(entry_list) == 0 or not all(isinstance(entry, dict) for entry in entry_list) :
        raise ValueError(f'In the multi config file {path_multi_config}, "{array_name}" must be a non-empty array of tables ([[{array_name}]] entries).')

    return entry_list


def merge_config(starting_config : dict, override_config : dict) -> dict :
    """
    Merge override_config over starting_config and return the result (the inputs are not modified).

    Nested tables are merged key by key (recursively). Every other value, arrays included, is replaced as a whole.
    Keys that are not in starting_config are added.
    """
    merged_config = copy.deepcopy(starting_config)
    for key, value in override_config.items() :
        if isinstance(value, dict) and isinstance(merged_config.get(key), dict) :
            merged_config[key] = merge_config(merged_config[key], value)
        else :
            merged_config[key] = copy.deepcopy(value)
    return merged_config


def find_new_keys(starting_config : dict, override_config : dict, prefix : str = '') -> list :
    """
    Return the keys of override_config that are not in starting_config, as dotted paths (e.g. "hveegnet.D").
    Nested tables are checked recursively. Used to warn about keys written in the wrong table (e.g. a missing [model.acm] header).
    """
    new_key_list = []
    for key, value in override_config.items() :
        if key not in starting_config :
            new_key_list.append(prefix + key)
        elif isinstance(value, dict) and isinstance(starting_config[key], dict) :
            new_key_list += find_new_keys(starting_config[key], value, prefix + key + '.')
    return new_key_list

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Read the config files and check them

if args.path_output_folder is None :
    raise ValueError('--path_output_folder is required.')

# Starting configs (None = config not used)
starting_config_dict = {}
for config_name in starting_config_name_list :
    path_config = getattr(args, f'path_{config_name}_config')
    starting_config_dict[config_name] = read_toml_file(path_config) if path_config is not None else None

# Multi configs (only the provided ones)
multi_config_dict = {}
for config_name in config_name_list + ['slurm'] :
    path_multi_config = getattr(args, f'path_multi_{config_name}_config')
    if path_multi_config is None : continue

    # A multi config needs the starting config it changes (e.g. a multi filter config with no filter selected in the shell script)
    if config_name != 'slurm' and starting_config_dict[config_name] is None :
        raise ValueError(f'The multi {config_name} config {path_multi_config} is provided, but no starting {config_name} config is used. Select a starting {config_name} config in the shell script, or do not use the multi {config_name} config.')

    multi_config_dict[config_name] = read_multi_config(path_multi_config)

if len(multi_config_dict) == 0 :
    raise ValueError('No multi config file provided. For a single training use 0_launch_sbatch_single_training.sh.')

# Every multi config must have the same number of entries (entry i of every file = run i)
n_entries_dict = {config_name : len(entry_list) for config_name, entry_list in multi_config_dict.items()}
if len(set(n_entries_dict.values())) != 1 :
    raise ValueError('The multi config files must have the same number of entries (one for each run). Found : ' + ', '.join(f'{config_name} = {n_entries}' for config_name, n_entries in n_entries_dict.items()))
n_runs = next(iter(n_entries_dict.values()))

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Create the merged config files of every run

print(f"\nPreparing the starting config files of {n_runs} runs... (python script {__file__})")
print("Multi config used :")
for config_name in multi_config_dict :
    print(f"    {config_name:<13}: {getattr(args, 'path_multi_' + config_name + '_config')}")
print("")

for idx_run in range(n_runs) :
    path_run_folder = os.path.join(args.path_output_folder, f'run_{idx_run:02d}')
    os.makedirs(path_run_folder, exist_ok = True)

    for config_name in starting_config_name_list :
        if starting_config_dict[config_name] is None : continue

        # Merge the entry of this run (if the config changes between runs)
        if config_name in multi_config_dict :
            run_config = merge_config(starting_config_dict[config_name], multi_config_dict[config_name][idx_run])
        else :
            run_config = copy.deepcopy(starting_config_dict[config_name])

        # Same wandb group for every run (unless the multi wandb config sets it)
        if config_name == 'wandb' and args.wandb_group is not None :
            if not ('wandb' in multi_config_dict and 'group' in multi_config_dict['wandb'][idx_run]) :
                run_config['group'] = args.wandb_group

        with open(os.path.join(path_run_folder, f'{config_name}.toml'), 'w', encoding = 'utf-8') as file_handler :
            toml.dump(run_config, file_handler)

    # SLURM parameters of this run (only the keys written in the entry, read by the shell script)
    if 'slurm' in multi_config_dict :
        with open(os.path.join(path_run_folder, 'slurm.toml'), 'w', encoding = 'utf-8') as file_handler :
            toml.dump(multi_config_dict['slurm'][idx_run], file_handler)

    # Print what changes in this run
    print(f"Run {idx_run:02d} :")
    for config_name, entry_list in multi_config_dict.items() :
        print(f"    {config_name:<13}: {entry_list[idx_run]}")

    # Warn about the keys that are not in the starting config. They are added as new keys, but jade may ignore them without errors,
    # e.g. if a key is written in the wrong table (attention_dimension of hvEEGNet_V2 is inside [acm], so it must be written in [model.acm], not in [model]).
    for config_name, entry_list in multi_config_dict.items() :
        if config_name == 'slurm' : continue
        for new_key in find_new_keys(starting_config_dict[config_name], entry_list[idx_run]) :
            if config_name == 'wandb' and new_key == 'group' : continue  # Valid key, usually not written in the starting wandb config
            print(f"    WARNING : the key '{new_key}' of the multi {config_name} config is not in the starting {config_name} config. "
                  f"It is added as a new key, but it may be ignored without errors. Check that it is written in the right table (e.g. [{config_name}.<table>]).")

print(f"\nStarting config files saved in {args.path_output_folder}")
