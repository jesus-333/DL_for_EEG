"""
Train hvEEGNet V2 (hvEEGNet + Attention-Channel Map) on one or more moabb datasets.

With a single dataset config the run is directly comparable with ``training/hvEEGNet/train_hvEEGNet.py`` (same data handling, same training config).
With several dataset configs the datasets are concatenated (see :class:`multi_montage_dataset.multi_montage_dataset`): their trials are zero-padded to the largest montage and carry their electrode positions and channel mask.
All the datasets must have the same number of time samples (same sampling frequency and trial length).

hvEEGNet V2 is experimental, so it is not trained by jade.training but by the cycle in ``training_cycle.py`` (same training config, masked ELBO).

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# CLI Arguments

print("\nStarting training script...")

import argparse

parser = argparse.ArgumentParser(description = 'Train hvEEGNet V2 (hvEEGNet + Attention-Channel Map) on one or more datasets.')
parser.add_argument('--path_dataset_config'   , type = str  , nargs = '+', default = None, help = 'Path(s) to the dataset toml config file(s). One path trains on a single dataset; several paths train on the concatenation of the datasets (they must have the same number of time samples). If not provided, the default path (see default settings section) will be used.')
parser.add_argument('--path_model_config'     , type = str  , default = None, help = 'Path to the model toml config file (hvEEGNet_V2_config). If not provided, the default path (see default settings section) will be used.')
parser.add_argument('--path_training_config'  , type = str  , default = None, help = 'Path to the training toml config file. The [loss] section must be an elbo config. If not provided, the default path (see default settings section) will be used.')
parser.add_argument('--scale_factor'          , type = float, default = 1e6 , help = 'Factor multiplied to the EEG data after loading. The default (1e6) converts the data from volt (the unit of MNE / moabb) to microvolt, as in the original hvEEGNet code. Use 1 to keep the data unchanged.')
parser.add_argument('--percentage_validation' , type = float, default = 0.1 , help = 'Fraction of the training set of each dataset used for validation (0.1 in the hvEEGNet paper). If 0, the test set is used as validation set.')

args = parser.parse_args()

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

# Full module imports
import types

# External libraries
import toml
import torch

# Internal libraries
from jade.config import dataset_config, hvEEGNet_V2_config, training_config
from jade.dataset import moabb_dataset
from jade.model import hvEEGNet_V2
from jade.training import logging_utils, wandb_utils

# Local imports (same folder)
from multi_montage_dataset import multi_montage_dataset
import training_cycle

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Default settings. Used only if the corresponding argument is not provided when launching the script.
# The defaults are the ones of the hvEEGNet run (BCI IV-2a, one subject), so the first run can be compared with the standard hvEEGNet.

default_path_config_dataset  = ['./training/config/starting_config/dataset/dataset_hvEEGNet.toml']
default_path_config_model    = './training/config/starting_config/model/hvEEGNet_V2.toml'
default_path_config_training = './training/config/starting_config/train/training_hvEEGNet.toml'

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Load config

path_config_dataset_list = args.path_dataset_config if args.path_dataset_config is not None else default_path_config_dataset
path_config_model        = args.path_model_config if args.path_model_config is not None else default_path_config_model
path_config_training     = args.path_training_config if args.path_training_config is not None else default_path_config_training

print("Debug Python")
print(f"path_config_dataset  = {path_config_dataset_list}")
print(f"path_config_model    = {path_config_model}")
print(f"path_config_training = {path_config_training}")

model_config_obj     = hvEEGNet_V2_config.from_toml(path_config_model)
training_config_dict = toml.load(path_config_training)

if not 0 <= args.percentage_validation < 1 :
    raise ValueError(f"percentage_validation must be in [0, 1). Current value : {args.percentage_validation}")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Datasets

# Each dataset is loaded, scaled and split exactly as in the hvEEGNet training script, then the sources are concatenated.
dataset_config_list = []
source_names        = []
channel_names_list  = []
train_sources, validation_sources = [], []

for path_config_dataset in path_config_dataset_list :
    dataset_config_obj = dataset_config.from_dict(toml.load(path_config_dataset))
    dataset_config_list.append(dataset_config_obj)

    # A name for the logs: the moabb dataset name, made unique if the same dataset appears twice (e.g. two subject groups).
    source_name = str(dataset_config_obj.dataset_name)
    if source_name in source_names : source_name = f"{source_name}_{len(source_names)}"
    source_names.append(source_name)
    print(f"\nDataset {source_name} ({path_config_dataset}):\n{dataset_config_obj}")

    eeg_dataset_train, eeg_dataset_test = moabb_dataset.get_dataset(dataset_config_obj)
    channel_names_list.append(list(eeg_dataset_train.ch_list))

    # Volt -> microvolt (the SoftDTW of hvEEGNet degenerates on data in volt).
    eeg_dataset_train.data *= args.scale_factor
    eeg_dataset_test.data  *= args.scale_factor
    print(f"Data multiplied by {args.scale_factor} (std of the train data : {eeg_dataset_train.data.std().item():.4g})")
    print(f"Data shape (TRAIN) : {tuple(eeg_dataset_train.data.shape)}, (TEST) : {tuple(eeg_dataset_test.data.shape)}")

    # Train / validation split of this dataset (reproducible, seeded as in the hvEEGNet script).
    if args.percentage_validation > 0 :
        split_seed   = training_config_dict.get("seed", dataset_config_obj.seed)
        n_validation = int(len(eeg_dataset_train) * args.percentage_validation)
        n_train      = len(eeg_dataset_train) - n_validation
        eeg_dataset_train, eeg_dataset_validation = torch.utils.data.random_split(eeg_dataset_train, [n_train, n_validation], generator = torch.Generator().manual_seed(split_seed))
    else :
        eeg_dataset_validation = eeg_dataset_test

    train_sources.append(eeg_dataset_train)
    validation_sources.append(eeg_dataset_validation)

# Concatenation (padding + positions + masks). The template must be the one of the model.
template           = model_config_obj.acm.template
dataset_train      = multi_montage_dataset(train_sources, channel_names_list, template, source_names)
dataset_validation = multi_montage_dataset(validation_sources, channel_names_list, template, source_names)
print("\nTRAIN " + dataset_train.summary())
print("VALIDATION " + dataset_validation.summary())

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Model creation

# T comes from the data. The geometry of the inner hvEEGNet (C = Q, depth = H, spatial kernel, input size) is derived by the config from the [acm] section.
# Note that the temporal kernels and the pooling factors are NOT adapted to the sampling frequency (the defaults are the ones of the paper, 250 Hz).
model_config_dict = model_config_obj.to_dict()
model_config_dict["hveegnet"]["T"] = dataset_train.n_times
model_config_obj = hvEEGNet_V2_config.from_dict(model_config_dict)
print(f"\nModel config:\n{model_config_obj}")

model = hvEEGNet_V2(model_config_obj)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Training

logging_utils.setup_logging()

if torch.cuda.is_available() :
    device = "cuda"
    print("\nCUDA backend in use")
elif torch.backends.mps.is_available():
    device = "mps"
    print("\nmps backend (apple metal) in use")
else:
    device = "cpu"
    print("\nNo backend in use. Device set to cpu")

training_config_dict["device"] = device
training_config_object = training_config.from_dict(training_config_dict)
print(f"\nTraining config:\n{training_config_object}")

if training_config_object.wandb is not None :
    # The dataset configs are logged as a single entry (one per source), so a multi-dataset run is reproducible too.
    dataset_config_to_log = types.SimpleNamespace(to_dict = lambda : {name : config.to_dict() for name, config in zip(source_names, dataset_config_list)})
    with wandb_utils.wandb_run(training_config_object, model_config_obj, dataset_config_to_log) as (run, wandb_model_artifact) :
        model, _ = training_cycle.train_model(training_config_object, model, dataset_train, dataset_validation, wandb_model_artifact, source_names = source_names)
else :
    model, _ = training_cycle.train_model(training_config_object, model, dataset_train, dataset_validation, source_names = source_names)
