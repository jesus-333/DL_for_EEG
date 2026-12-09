This folder contains scripts used to launch model training.

# List of files and folder
A graphical representation of the folder structure is shown below, in section [Folder structure](#folder-structure). The files and folders are described below.

- `0_launch_local.sh`: A shell script to launch training on a local machine.
- `0_launch_sbatch_single_training.sh`: A shell script to launch a single training on a hpc machine (or similar setup) that use the SLURM workload manager.
- `0_launch_sbatch_multi_training.sh`: A shell script to launch a multi-training on SLURM, i.e. N training runs, each one with its own hyperparameters, submitted as N separate jobs. See [Multi-training](#multi-training).
- `0_prepare_config.py`: A Python script to prepare the configuration files for a training run
- `0_prepare_multi_config.py`: A Python script, used by `0_launch_sbatch_multi_training.sh`, that merges the multi config files over the starting config files, creating the starting config of every run.
- `README.md`: This file, which provides an overview of the training folder and its contents.
- `config/`: A folder containing configuration files for training runs. It contains three subfolders:
  - `starting_config`: This folder contains the starting configuration files for training runs. These files are readed by the `0_prepare_config.py` script to generate the final configuration files for a training run.
  - `training_config`: This folder contains the training configuration files for training runs. Each time a training run is launched, the `0_prepare_config.py` script generates a new configuration file in this folder, based on the starting configuration files and the parameters specified in the `0_launch_local.sh` or `0_launch_sbatch_*.sh` scripts. The reason for having a separate folder for training configuration files is to keep track of the different configurations used for different training runs, and to avoid overwriting the starting configuration files each time a new training run is launched.
  - `multi_config`: This folder contains the multi config files used by `0_launch_sbatch_multi_training.sh`, with the hyperparameters that change between the runs of a multi-training.
- `{MODEL_NAME}/`: A folder containing the training scripts for a specific model. The name of the folder is a placeholder for the name of the model being trained. It will always contain at least two files:
  - `train_{MODEL_NAME}.py`: The main training script for the model. This script contains the code that defines the model architecture, loads the training data, and performs the training process.
  - `train_{MODEL_NAME}.sh`: A shell script that execute the python script. Initially developed to provide a shell script that can be launched with the `sbatch` command. Then, to keep `0_launch_sbatch_*.sh` and `0_launch_local.sh` scripts as simple as possible, this script is also used to launch the training on a local machine.
  - Other training files, specific to the model being trained, may be added to this folder as needed.

The `model_name` variable inside `0_launch_local.sh` and `0_launch_sbatch_*.sh` (and the other config names, e.g. `loss`, `optimizer`) is case insensitive : `model_name="eegnet"` finds the folder `EEGNet/`, the script `EEGNet/train_EEGNet.sh` and the config `config/starting_config/model/EEGNet.toml`, also on case-sensitive filesystems (e.g. Linux). The name written on disk is then used for the job name and the logs folder (`logs/{MODEL_NAME}/`).

# Folder structure

Summary of the folder structure. `{MODEL_NAME}` is a placeholder for the name of the model being trained. 

```
./
    0_launch_local.sh
    0_launch_sbatch_single_training.sh
    0_launch_sbatch_multi_training.sh
    0_prepare_config.py
    0_prepare_multi_config.py
    README.md
    config/
        ├── starting_config
        ├── multi_config
        └── training_config
    {MODEL_NAME}/
        ├── train_{MODEL_NAME}.py
        └── train_{MODEL_NAME}.sh
```

# Multi-training

`0_launch_sbatch_multi_training.sh` launches N training runs, each one with its own hyperparameters, as N separate SLURM jobs (they can run at the same time).

- The starting config files are selected as in `0_launch_sbatch_single_training.sh`.
- The hyperparameters that change between the runs are written in the multi config files (`config/multi_config/`), selected with the `multi_*_config_name` variables (empty = that config is the same for every run). Each file contains a single array of tables (its name does not matter), with one entry for each run. Entry `i` of every file is merged over the starting config of run `i` :
  - only the keys written in the entry change, the others keep the value of the starting config.
  - nested tables (e.g. `[model.hveegnet]`) are merged key by key. Write the keys at the same position they have in the starting config (e.g. `attention_dimension` of hvEEGNet_V2 is inside `[acm]`, so it goes in `[model.acm]`) : a key in the wrong table is added as a new key, and it may be ignored without errors.
  - every other value, arrays included, is replaced as a whole. E.g. `subjects = [1, 5, 7]` replaces the whole list. For a multi-dataset config, a `[[dataset.datasets]]` list in an entry replaces the whole list of datasets, so every dataset of the list must be complete.
  - this is NOT a grid search : the runs are the N entries, not the combinations of the values.
- Every multi config file used must have the same number of entries.
- The optional multi slurm config changes the SLURM parameters (`time`, `mem`, `partition`, `qos`) of each run. The parameters not written in an entry use the values of the shell script. It is read with [toml-cli](https://github.com/gnprice/toml-cli).
- The config files of all the runs are created and validated (`0_prepare_config.py`) before submitting any job. If one run is not valid, no job is submitted.
- Every run has its own random seed. The runs share the same wandb group.

Example of multi config files for 2 runs :

```toml
# config/multi_config/model.toml
[[model]]
[model.hveegnet]
D = 2

[[model]]
[model.hveegnet]
D = 4
```

```toml
# config/multi_config/slurm.toml
[[slurm]]
time = "02:00:00"

[[slurm]]
time = "04:00:00"
mem = "40G"
```

The config files of the runs are saved in :

```
config/training_config/hpc/
    {MODEL_NAME}_multi_{ID}/                 one multi-training (= wandb group)
        ├── {MODEL_NAME}_{SEED}_r00/         one run (= job name), with dataset.toml, model.toml, training.toml
        └── {MODEL_NAME}_{SEED}_r01/
```
