"""
Create a pain dataset (preprocess, epoch, split, normalize, save) without training a model.

Useful to build and inspect a dataset before (or independently of) the training. The training script uses the same function (:func:`pain_dataset.prepare_dataset`), so a dataset created here is reused by a training run with the same config.

Example (from the root of the repository)::

    python other/pain_dataset_scripts/prepare_pain_dataset.py \\
        --path_config other/pain_dataset_scripts/config/pain_dataset.toml \\
        --path_raw_data ${SCRATCH}/pain_EEG/raw_data \\
        --path_output ${SCRATCH}/pain_EEG/datasets \\
        --n_jobs 8

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

import argparse
import logging
import os
import sys

# The module is in the same folder of this script.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pain_dataset

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Input arguments

parser = argparse.ArgumentParser(description = 'Create the pain EEG dataset (preprocessing, epoching, split and normalization) described by a TOML config.')
parser.add_argument('--path_config'       , type = str, default = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config', 'pain_dataset.toml'),
                    help = 'Path to the TOML config of the dataset. Default: config/pain_dataset.toml (in the folder of this script).')
parser.add_argument('--path_raw_data'     , type = str, required = True,
                    help = 'Root folder of the raw dataset, i.e. the folder containing the sub-* folders (BIDS structure). Required.')
parser.add_argument('--path_output'       , type = str, default = None,
                    help = 'Folder where the dataset folder (pain_dataset_{hash}) is created. Default: ${SCRATCH}/pain_datasets if the SCRATCH variable is set, otherwise ./pain_datasets.')
parser.add_argument('--n_jobs'            , type = int, default = 1,
                    help = 'Number of recordings processed at the same time (one CPU core each). The result does not depend on it. Default: 1.')
parser.add_argument('--overwrite'         , action = 'store_true', default = False,
                    help = 'Delete and create again a dataset with the same config, if it exists. Default: False (an existing dataset is reused).')
parser.add_argument('--keep_session_files', action = 'store_true', default = False,
                    help = 'Keep the intermediate files (the windows of every recording before split and normalization) in the subfolder session_files. Default: False.')
args = parser.parse_args()

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Create the dataset

if __name__ == '__main__' :
    logging.basicConfig(level = logging.INFO, format = '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s', datefmt = '%Y-%m-%d %H:%M:%S')

    path_output = args.path_output
    if path_output is None :
        path_output = os.path.join(os.environ['SCRATCH'], 'pain_datasets') if 'SCRATCH' in os.environ else os.path.join('.', 'pain_datasets')

    config = pain_dataset.load_config(args.path_config)
    path_dataset = pain_dataset.prepare_dataset(config, args.path_raw_data, path_output, n_jobs = args.n_jobs,
                                                overwrite = args.overwrite, keep_session_files = args.keep_session_files)

    print(f"\nDataset folder: {path_dataset}\n")
    with open(os.path.join(path_dataset, 'README.md')) as readme_file : print(readme_file.read())
