"""
Load the settings and the weights of a hvEEGNet_V2 training run on several datasets and plot, in the same figure, the reconstruction of one trial of each dataset.

The figure has one row per dataset shown (n x 1). For each row a trial and a channel are chosen (randomly by default) and the original signal is plotted with its reconstruction.
The settings are read from the folder created by 0_prepare_config.py for the run (e.g. ./training/config/training_config/hpc/hvEEGNet_V2_148703376_d2a/), which contains dataset.toml (multi-dataset file), model.toml and training.toml.
Each dataset is loaded, scaled, cropped and split exactly as in ./training/hvEEGNet_V2/train_hvEEGNet_V2.py (same scale factor, same crop_time_samples, same train/validation split recreated with the seed of the run).
Only the datasets shown are loaded.

Which datasets are shown :
- by default, all the datasets of the run (in the order of the file);
- with --n_datasets n, only n of them. If n is smaller than the number of datasets, they are chosen randomly;
- with --datasets, exactly the listed datasets (by name, e.g. BNCI2015_004, or by index in the file, e.g. 1). It overrides --n_datasets.

Which trial and channel :
- by default, random (the channel is chosen among the channels of the dataset that are in the template of the channel map);
- --idx_trial and --channel override the random choice. Pass one value (used for every dataset) or one value per dataset shown (in the order of the rows).

Use --seed to make the random choices reproducible.

Every argument is optional. If an argument is not passed, the value in the "Default settings" section is used.

Example (from the root of the repository) :
python ./other/analysis/hvEEGNet/reconstuct_signal_multiple_dataset.py --path_run_config ./training/config/training_config/hpc/hvEEGNet_V2_148703376_d2a --datasets BNCI2014_001 BNCI2015_004 --channel C3

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Default settings. Used only if the corresponding argument is not provided when launching the script.

# Folder with the configs of the training run (created by 0_prepare_config.py). See hvEEGNet_run_map.txt for the list of the runs.
default_path_run_config = './training/config/training_config/hpc/hvEEGNet_V2_635011393_d2a'

# Weights of the trained model. If None, the weights are taken from the folder of the run (the path_to_save_model inside training.toml) and default_weights_file is used.
default_path_weights = None
default_weights_file = 'model_END.pth' # model_END.pth or model_BEST.pth

# Datasets to show. None = all (or n_datasets of them, chosen randomly).
default_n_datasets = None
default_datasets   = None # e.g. ['BNCI2014_001', 'BNCI2015_004']

# Which set ("train", "validation" or "test")
default_split = 'test'

# Trial and channel of each row. None = random. One value for every dataset, or a list with one value per dataset shown.
default_idx_trial = [33, 42]
default_channel   = ['C3', 'C4']

# Seed of the random choices (datasets, trials, channels). None = different at every run.
default_seed = None

# Number of reconstructions. The reconstruction is stochastic (the latent variables are sampled), so with more than 1 the mean is plotted, with the band of +- one std.
default_n_reconstructions = 5

# If True, every latent variable is set to the mean of its distribution instead of being sampled (deterministic reconstruction, default_n_reconstructions is ignored).
default_use_mean = False

# Same values used by train_hvEEGNet_V2.py (the scale_factor of each dataset in the file, if any, replaces default_scale_factor)
default_scale_factor          = 1e6
default_percentage_validation = 0.1

# Plot settings. The height of the figure is height_per_row times the number of rows.
plot_settings = dict(
    width = 14,
    height_per_row = 4,
    fontsize = 12,
    save_plot = True,
    path_to_save_plot = './analysis/hvEEGNet/plots/',
    format_list = ['png'],
    show_plot = True,
)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# CLI Arguments

import argparse

parser = argparse.ArgumentParser(description = 'Reconstruct one trial of each dataset with a hvEEGNet_V2 trained on several datasets, in the same figure.')
parser.add_argument('--path_run_config'      , type = str  , default = default_path_run_config      , help = 'Folder with the configs of the training run (dataset.toml, model.toml, training.toml).')
parser.add_argument('--path_weights'         , type = str  , default = default_path_weights         , help = 'Path to the weights of the model. If not provided, the weights are taken from the path_to_save_model of the training config of the run (see --weights_file).')
parser.add_argument('--weights_file'         , type = str  , default = default_weights_file         , help = 'Weights file inside the folder of the run (e.g. model_END.pth or model_BEST.pth). Used only if --path_weights is not provided.')
parser.add_argument('--n_datasets'           , type = int  , default = default_n_datasets           , help = 'Number of datasets shown. If smaller than the number of datasets of the run, they are chosen randomly. Ignored if --datasets is given.')
parser.add_argument('--datasets'             , type = str  , default = default_datasets, nargs = '+', help = 'Datasets shown, by name (e.g. BNCI2015_004) or by index in the dataset.toml of the run (e.g. 1). Overrides --n_datasets.')
parser.add_argument('--split'                , type = str  , default = default_split                , choices = ['train', 'validation', 'test'], help = 'Set from which the trials are taken.')
parser.add_argument('--idx_trial'            , type = int  , default = default_idx_trial, nargs = '+', help = 'Index of the trial inside the selected set. One value for every dataset, or one per dataset shown. Random if not given.')
parser.add_argument('--channel'              , type = str  , default = default_channel, nargs = '+' , help = 'Channel to plot, as name (e.g. C3) or as index (e.g. 7). One value for every dataset, or one per dataset shown. Random if not given.')
parser.add_argument('--seed'                 , type = int  , default = default_seed                 , help = 'Seed of the random choices (datasets, trials, channels).')
parser.add_argument('--n_reconstructions'    , type = int  , default = default_n_reconstructions    , help = 'Number of (stochastic) reconstructions. If > 1, the mean and the std are plotted.')
parser.add_argument('--use_mean'             , action = argparse.BooleanOptionalAction, default = default_use_mean, help = 'Use the mean of the latent distributions instead of sampling them (deterministic reconstruction). If set, --n_reconstructions is ignored.')
parser.add_argument('--scale_factor'         , type = float, default = default_scale_factor         , help = 'Factor multiplied to the EEG data after loading, for the datasets without their own scale_factor in the dataset.toml. Must be the same used during training.')
parser.add_argument('--percentage_validation', type = float, default = default_percentage_validation, help = 'Fraction of the training set used for validation. Must be the same used during training.')
args = parser.parse_args()

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

import matplotlib.pyplot as plt
import numpy as np
import os
import sys
import toml
import torch

from jade.config import elbo_config, hvEEGNet_V2_config
from jade.dataset import moabb_dataset
from jade.model import hvEEGNet_V2
from jade.training.custom_loss_function import support_loss

# The dataset.toml of the run is read with the helper of the hvEEGNet_V2 training scripts
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'training', 'hvEEGNet_V2'))
import multi_dataset_config

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Support functions

def per_row_values(values, n_rows : int, name : str) -> list :
    """
    Expand the value(s) of --idx_trial / --channel to one value per row. None stays None (random choice).
    """
    if values is None    : return [None] * n_rows
    if len(values) == 1  : return list(values) * n_rows
    if len(values) == n_rows : return list(values)
    raise ValueError(f"--{name} must have 1 value or {n_rows} values (one per dataset shown), got {len(values)} : {values}")


def get_split(eeg_dataset_train, eeg_dataset_test, dataset_config_obj, training_config_dict : dict) :
    """
    The set selected by --split, with the train/validation split of the training run.
    """
    if args.split == 'test' : return eeg_dataset_test

    if args.percentage_validation > 0 :
        split_seed   = training_config_dict.get("seed", dataset_config_obj.seed)
        n_validation = int(len(eeg_dataset_train) * args.percentage_validation)
        n_train      = len(eeg_dataset_train) - n_validation
        eeg_dataset_train_split, eeg_dataset_validation = torch.utils.data.random_split(eeg_dataset_train, [n_train, n_validation], generator = torch.Generator().manual_seed(split_seed))
        return eeg_dataset_train_split if args.split == 'train' else eeg_dataset_validation

    if args.split == 'train' : return eeg_dataset_train
    raise ValueError("With percentage_validation = 0 the test set was used as validation set. Use --split test")


def get_channel_index(channel : str, ch_list : list) -> int :
    """
    Index of a channel passed by name or by index.
    """
    if channel.isdigit() :
        idx_ch = int(channel)
        if not 0 <= idx_ch < len(ch_list) : raise ValueError(f"Channel index {idx_ch} out of range [0, {len(ch_list) - 1}]")
        return idx_ch
    if channel in ch_list : return ch_list.index(channel)
    raise ValueError(f"Channel {channel} not found. Available channels : {ch_list}")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Load configs

dataset_config_dict  = toml.load(os.path.join(args.path_run_config, 'dataset.toml'))
model_config_dict    = toml.load(os.path.join(args.path_run_config, 'model.toml'))
training_config_dict = toml.load(os.path.join(args.path_run_config, 'training.toml'))

if str(model_config_dict.get("name", "")).lower() not in ("hveegnet_v2", "hveegnet_acm") :
    raise ValueError(f"This script is for hvEEGNet_V2 runs, the model of {args.path_run_config} is {model_config_dict.get('name')}. Use reconstruct_signal.py")

dataset_entry_list = multi_dataset_config.expand_dataset_config_dict(dataset_config_dict, default_scale_factor = args.scale_factor)
dataset_names      = [str(config.dataset_name) for config, _ in dataset_entry_list]

random_generator = np.random.default_rng(args.seed)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Select the datasets to show (indices inside dataset_entry_list)

if args.datasets is not None :
    # Explicit list (it overrides n_datasets). Each element is a name or an index in the file.
    idx_dataset_list = []
    for dataset in args.datasets :
        if dataset.isdigit() :
            if not 0 <= int(dataset) < len(dataset_entry_list) : raise ValueError(f"Dataset index {dataset} out of range [0, {len(dataset_entry_list) - 1}]")
            idx_dataset_list.append(int(dataset))
        elif dataset in dataset_names :
            idx_dataset_list.append(dataset_names.index(dataset))
        else :
            raise ValueError(f"Dataset {dataset} not in the run. Datasets of the run : {dataset_names}")
elif args.n_datasets is not None and args.n_datasets < len(dataset_entry_list) :
    if args.n_datasets < 1 : raise ValueError(f"n_datasets must be at least 1, got {args.n_datasets}")
    # Random subset, kept in the order of the file
    idx_dataset_list = sorted(random_generator.choice(len(dataset_entry_list), size = args.n_datasets, replace = False).tolist())
else :
    idx_dataset_list = list(range(len(dataset_entry_list)))

n_rows = len(idx_dataset_list)
print(f"Datasets of the run : {dataset_names}. Shown : {[dataset_names[idx] for idx in idx_dataset_list]}")

idx_trial_list = per_row_values(args.idx_trial, n_rows, 'idx_trial')
channel_list   = per_row_values(args.channel, n_rows, 'channel')

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Length of the trials (same crop of the training)

# A negative value means "crop to the shortest dataset" : the training script replaces it with the actual length in the config of the run.
# Here only some datasets may be loaded, so a negative value can be resolved only when the run has a single dataset (no crop).
crop_time_samples = multi_dataset_config.get_crop_time_samples(dataset_config_dict)
if crop_time_samples < 0 and len(dataset_entry_list) > 1 :
    raise ValueError(f"crop_time_samples = {crop_time_samples} in {args.path_run_config}/dataset.toml : the length used by the training is unknown (it depends on all the datasets). Set it to the number of samples of the run (printed in the training log).")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Load the data of the datasets shown (same steps of train_hvEEGNet_V2.py)

row_list = [] # One dict per row : dataset name, set, channel names, sampling frequency
for idx_dataset in idx_dataset_list :
    dataset_config_obj, scale_factor = dataset_entry_list[idx_dataset]

    eeg_dataset_train, eeg_dataset_test = moabb_dataset.get_dataset(dataset_config_obj)

    eeg_dataset_train.data *= scale_factor
    eeg_dataset_test.data  *= scale_factor

    if crop_time_samples > 0 :
        eeg_dataset_train.data = eeg_dataset_train.data[..., :crop_time_samples]
        eeg_dataset_test.data  = eeg_dataset_test.data[..., :crop_time_samples]

    row_list.append(dict(
        name        = dataset_names[idx_dataset],
        eeg_dataset = get_split(eeg_dataset_train, eeg_dataset_test, dataset_config_obj, training_config_dict),
        ch_list     = list(eeg_dataset_test.ch_list),
        fs          = eeg_dataset_test.fs,
        n_times     = eeg_dataset_test.data.shape[-1],
    ))

n_times_set = {row['n_times'] for row in row_list}
if len(n_times_set) > 1 : raise ValueError(f"the datasets shown have trials of different length {[(row['name'], row['n_times']) for row in row_list]}. Check crop_time_samples in the dataset.toml of the run.")
T = n_times_set.pop()

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Load model (same config updates of train_hvEEGNet_V2.py : only T comes from the data)

model_config_dict["hveegnet"]["T"] = T
model = hvEEGNet_V2(hvEEGNet_V2_config.from_dict(model_config_dict))
path_weights = args.path_weights if args.path_weights is not None else os.path.join(training_config_dict['path_to_save_model'], args.weights_file)
print(f"Weights loaded from : {path_weights}")
model.load_state_dict(torch.load(path_weights, map_location = 'cpu'))
model.eval()

# Reconstruction loss used during training (the [loss] section of the training config)
loss_config_obj     = elbo_config.from_dict(training_config_dict['loss'])
reconstruction_loss = support_loss.get_reconstruction_loss_function(loss_config_obj.reconstruction_type, loss_config_obj)
loss_name = loss_config_obj.reconstruction_type + (" (divergence)" if loss_config_obj.reconstruction_type in ("soft_dtw", "block_dtw") and loss_config_obj.dtw_normalize else "")

if args.use_mean : args.n_reconstructions = 1

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Reconstruction of one trial per row

for row, idx_trial, channel in zip(row_list, idx_trial_list, channel_list) :
    eeg_dataset = row['eeg_dataset']
    ch_list     = row['ch_list']

    # Positions and mask of the channels of this dataset (template of the channel map, as in multi_montage_dataset)
    channel_positions, channel_mask = model.get_channel_positions(ch_list, on_missing = "mask")

    # Trial : given or random
    if idx_trial is None : idx_trial = int(random_generator.integers(len(eeg_dataset)))
    if not 0 <= idx_trial < len(eeg_dataset) : raise ValueError(f"idx_trial must be in [0, {len(eeg_dataset) - 1}] for the {args.split} set of {row['name']}. Current value : {idx_trial}")

    # Channel : given or random among the channels in the template (the others are not reconstructed)
    if channel is None :
        idx_ch = int(random_generator.choice(np.flatnonzero(channel_mask.numpy())))
    else :
        idx_ch = get_channel_index(channel, ch_list)
        if not channel_mask[idx_ch] : raise ValueError(f"Channel {ch_list[idx_ch]} of {row['name']} is not in the template {model.config.acm.template}, so it is not reconstructed by hvEEGNet_V2. Choose another channel.")

    x, label = eeg_dataset[idx_trial]
    x = x.unsqueeze(0) # [1 x 1 x C x T]

    x_r_full = [model.reconstruct(x, channel_positions = channel_positions.unsqueeze(0), channel_mask = channel_mask.unsqueeze(0), use_mean = args.use_mean) for _ in range(args.n_reconstructions)]

    # Loss of the channel and of the whole trial (only the channels in the template, as the masked ELBO of the training)
    with torch.no_grad() :
        loss_channel = np.array([reconstruction_loss(x_r[:, :, idx_ch:idx_ch + 1], x[:, :, idx_ch:idx_ch + 1], loss_config_obj).item() for x_r in x_r_full])
        loss_trial   = np.array([reconstruction_loss(x_r[:, :, channel_mask], x[:, :, channel_mask], loss_config_obj).item() for x_r in x_r_full])

    x_r_list = [x_r[0, 0, idx_ch].numpy() for x_r in x_r_full]
    row.update(
        idx_trial    = idx_trial,
        label        = int(label),
        ch_name      = ch_list[idx_ch],
        x_orig       = x[0, 0, idx_ch].numpy(),
        x_r_mean     = np.mean(x_r_list, axis = 0),
        x_r_std      = np.std(x_r_list, axis = 0),
        loss_channel = loss_channel,
        loss_trial   = loss_trial,
    )

    std_string = lambda values : f" +- {values.std():.4g}" if args.n_reconstructions > 1 else ""
    print(f"{row['name']} : trial {idx_trial} ({args.split} set, label {int(label)}), channel {ch_list[idx_ch]}. {loss_name} : channel {loss_channel.mean():.4g}{std_string(loss_channel)}, whole trial {loss_trial.mean():.4g}{std_string(loss_trial)}")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Plot (n x 1)

run_name = os.path.basename(os.path.normpath(args.path_run_config))

plt.rcParams.update({'font.size': plot_settings['fontsize']})
fig, ax_list = plt.subplots(n_rows, 1, figsize = (plot_settings['width'], plot_settings['height_per_row'] * n_rows), squeeze = False)

if args.use_mean                 : label_reconstructed = 'Reconstructed (latent mean)'
elif args.n_reconstructions == 1 : label_reconstructed = 'Reconstructed'
else                             : label_reconstructed = f'Reconstructed (mean of {args.n_reconstructions})'

for ax, row in zip(ax_list[:, 0], row_list) :
    t = np.arange(T) / row['fs']

    ax.plot(t, row['x_orig'], label = 'Original', color = 'black')
    ax.plot(t, row['x_r_mean'], label = label_reconstructed, color = 'red')
    if args.n_reconstructions > 1 : ax.fill_between(t, row['x_r_mean'] - row['x_r_std'], row['x_r_mean'] + row['x_r_std'], color = 'red', alpha = 0.25)

    ax.set_ylabel('Amplitude [µV]' if args.scale_factor == 1e6 else 'Amplitude')
    ax.set_xlim(t[0], t[-1])
    ax.set_title(f"{row['name']} - {args.split} trial {row['idx_trial']} - channel {row['ch_name']} - {loss_name} = {row['loss_channel'].mean():.4g}")
    ax.legend(loc = 'upper right')
    ax.grid(True)

ax_list[-1, 0].set_xlabel('Time [s]' if row_list[-1]['fs'] != 1 else 'Time samples')
fig.suptitle(f"{run_name} ({args.weights_file if args.path_weights is None else os.path.basename(args.path_weights)})")
fig.tight_layout()

if plot_settings['save_plot'] :
    os.makedirs(plot_settings['path_to_save_plot'], exist_ok = True)
    rows_string = "_".join(f"{row['name']}_trial_{row['idx_trial']}_ch_{row['ch_name']}" for row in row_list)
    file_name   = f"{run_name}_{args.split}_{rows_string}" + ("_latent_mean" if args.use_mean else "")
    for format in plot_settings['format_list'] :
        fig.savefig(os.path.join(plot_settings['path_to_save_plot'], f"{file_name}.{format}"), format = format)

if plot_settings['show_plot'] : plt.show()
