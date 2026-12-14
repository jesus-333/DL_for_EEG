# Project Summary

## Overview

`DL_for_EEG` is a personal research/development repository for deep learning experiments on EEG data. It has two main purposes:

1. Develop the Python package **Jade** (`jade`), short for **Just Another Deep-learning EEG package**.
2. Use Jade to run and analyze EEG deep-learning experiments, especially model training and pooling-related experiments.

The package uses a `src/` layout and is configured as a Python project in `pyproject.toml`.

## Package: `jade`

Main source code is under `src/jade/` and is organized into modules:

- `cli/`: command-line entry points.
  - `download-dataset-moabb`
  - `create-default-config`
  - `download-project-runs-metrics`
- `config/`: dataclass-based configuration system with TOML/JSON support.
  - Includes configs for datasets, filters, models, optimizers, losses, LR schedulers, training, and wandb.
  - Ships commented default TOML configs in `src/jade/config/default_config/`.
- `dataset/`: EEG dataset utilities, especially MOABB dataset download/loading support.
- `model/`: neural network model implementations and support code.
  - Includes EEGNet, vEEGNet, EEGConformer, Deep4Net, ShallowFBCSPNet, TIDNet, and pooling extensions.
  - Includes custom 1D pooling modules such as avg, max, blur, sinc, and DWT pooling.
- `training/`: classifier and VAE training loops, metrics, logging, checkpointing, wandb integration, and custom losses.

## Dependencies and packaging

The package is named `jade`, version `0.0.1`, licensed under Apache-2.0. Core dependencies include:

- `numpy`
- `matplotlib`
- `pandas`
- `toml`
- `torch`
- `torchvision`
- `torchmetrics`

Optional dependency groups include:

- `extra`: `dtw-loss-functions`, `wandb`
- `dataset`: `mne`, `moabb`
- `braindecode`: `braindecode`

Built distributions are present in `dist/`.

## Training and experiments

The `training/` folder contains launch scripts and experiment setup utilities:

- `0_launch_local.sh`: launch training locally.
- `0_launch_sbatch_single_training.sh`: launch a single training through SLURM.
- `0_launch_sbatch_multi_training.sh`: launch N training runs (hyperparameters from `config/multi_config/`) through SLURM.
- `0_prepare_config.py`: generate run-specific configs.
- `training/config/starting_config/`: starting TOML configs.
- `training/config/training_config/`: generated run configs.
- `training/EEGNet/`: EEGNet-specific training scripts, including pooling experiments.

Model checkpoints are stored in `model_weights/` and some test-specific checkpoints are under `test/custom/model_weights/`.

## Analysis and results

The `analysis/` folder contains scripts and stored metrics for experiment analysis:

- `download_metrics.sh`: likely retrieves experiment metrics.
- `plot_accuracy_per_subject.py`: plotting utility.
- `analysis/metrics_paper/`: JSON metric files for EEGNet pooling experiments on multiple datasets, plus plots.

There are also many `wandb/` run directories, indicating experiments were tracked with Weights & Biases.

## Tests, prototypes, and reference material

- `test/custom/`: ad hoc scripts for trying models, datasets, pooling, and training.
- `other/aliasing_experiment/`: scripts and material for anti-aliased pooling / aliasing analysis.
- `other/material/`: reference papers and model source material.
- `other/instructions/`: development notes/instructions for past feature work.
- `llm_wiki_jade/`: project documentation or notes intended for LLM-assisted development.

## Overall impression

This repository is a research-oriented EEG deep-learning codebase centered around the custom `jade` package. Its strongest structural feature is the dataclass-based configuration system, which supports reproducible training through TOML configs. The codebase includes model implementations, training utilities, dataset support, CLI tools, experiment launch scripts, saved metrics, wandb logs, and exploratory experiments around EEGNet and pooling methods.
