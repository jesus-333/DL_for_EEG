"""
Check the lazy loading option of EEG_Dataset (jade.dataset.dataset_time).

The script creates synthetic EEG data, saves them in a .npy file and checks that:

- the dataset with ``lazy_load = True`` returns exactly the same trials and labels of the one loaded in memory;
- the lazy dataset can be created both from the path of the file and from a numpy.memmap;
- a DataLoader with several workers works with the lazy dataset (the memory map is reopened in each worker);
- a torch ConcatDataset of lazy datasets (e.g. one file per recording) works;
- the plot methods work with the lazy dataset;
- the invalid inputs are rejected.

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

import matplotlib
matplotlib.use("Agg")

import numpy as np
import os
import pickle
import tempfile
import torch

from torch.utils.data import ConcatDataset, DataLoader

from jade.dataset.dataset_time import EEG_Dataset

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Settings

n_trials = 50
C        = 8
T        = 1000
fs       = 1000

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Synthetic data saved on disk

rng     = np.random.default_rng(0)
data    = rng.standard_normal((n_trials, 1, C, T)).astype(np.float32)
labels  = np.arange(n_trials)
ch_list = [f"ch_{i}" for i in range(C)]

tmp_folder = tempfile.mkdtemp()
data_path  = os.path.join(tmp_folder, "data.npy")
np.save(data_path, data)

if __name__ == "__main__" :

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Same content with and without lazy loading

    dataset_in_memory = EEG_Dataset(data, labels, ch_list, fs = fs)
    dataset_lazy      = EEG_Dataset(data_path, labels, ch_list, fs = fs, lazy_load = True)
    dataset_memmap    = EEG_Dataset(np.load(data_path, mmap_mode = "r+"), labels, ch_list, fs = fs, lazy_load = True)
    dataset_from_path = EEG_Dataset(data_path, labels, ch_list, fs = fs, lazy_load = False)

    assert len(dataset_lazy) == len(dataset_in_memory) == n_trials
    assert tuple(dataset_lazy.data.shape) == tuple(dataset_in_memory.data.shape) == (n_trials, 1, C, T)
    assert isinstance(dataset_lazy.data, np.memmap) and isinstance(dataset_from_path.data, torch.Tensor)
    assert dataset_memmap.data.mode == "r", "The memmap received must be reopened in read-only mode"

    for idx in (0, 17, n_trials - 1) :
        for dataset in (dataset_lazy, dataset_memmap, dataset_from_path) :
            x, y = dataset[idx]
            x_ref, y_ref = dataset_in_memory[idx]
            assert x.dtype == torch.float32 and x.shape == (1, C, T)
            assert torch.equal(x, x_ref) and y == y_ref
    print("OK - same trials and labels with and without lazy loading")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Pickling does not copy the data

    pickled_size = len(pickle.dumps(dataset_lazy))
    assert pickled_size < data.nbytes / 10, f"The pickled lazy dataset is {pickled_size} bytes, it should not contain the data ({data.nbytes} bytes)"
    dataset_unpickled = pickle.loads(pickle.dumps(dataset_lazy))
    assert torch.equal(dataset_unpickled[3][0], dataset_in_memory[3][0])
    print(f"OK - pickled lazy dataset is {pickled_size} bytes (the data are {data.nbytes} bytes)")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # DataLoader with several workers

    for num_workers in (0, 2) :
        loader = DataLoader(dataset_lazy, batch_size = 16, shuffle = False, num_workers = num_workers)
        x_all = torch.cat([x for x, _ in loader])
        y_all = torch.cat([y for _, y in loader])
        assert torch.equal(x_all, dataset_in_memory.data) and torch.equal(y_all, dataset_in_memory.labels)
    print("OK - DataLoader with 0 and 2 workers")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # ConcatDataset of several lazy datasets (e.g. one file per recording)

    second_path = os.path.join(tmp_folder, "data_2.npy")
    np.save(second_path, data[:10] * 2)
    dataset_concat = ConcatDataset([dataset_lazy, EEG_Dataset(second_path, labels[:10], ch_list, fs = fs, lazy_load = True)])
    assert len(dataset_concat) == n_trials + 10
    assert torch.equal(dataset_concat[n_trials + 4][0], torch.from_numpy(data[4] * 2))
    print("OK - ConcatDataset of lazy datasets")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Plot methods

    dataset_lazy.plot_trial_time_and_freq(3, "ch_2")
    dataset_lazy.plot_trial_time(3, 1)
    print("OK - plot methods with lazy loading")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Invalid inputs

    def check_raises(exception_type, function) :
        try :
            function()
        except exception_type :
            return
        raise AssertionError(f"{exception_type.__name__} not raised")

    check_raises(TypeError        , lambda : EEG_Dataset(data, labels, ch_list, lazy_load = True))                     # array in memory
    check_raises(ValueError       , lambda : EEG_Dataset(data_path, labels, ch_list, normalize = 1, lazy_load = True)) # normalization
    check_raises(FileNotFoundError, lambda : EEG_Dataset(data_path + "x", labels, ch_list, lazy_load = True))          # missing file
    check_raises(ValueError       , lambda : EEG_Dataset(data_path, labels[:10], ch_list, lazy_load = True))           # labels mismatch
    np.save(os.path.join(tmp_folder, "wrong_shape.npy"), data[:, 0])
    check_raises(ValueError       , lambda : EEG_Dataset(os.path.join(tmp_folder, "wrong_shape.npy"), labels, ch_list, lazy_load = True))
    print("OK - invalid inputs rejected")

    print("\nAll checks passed")
