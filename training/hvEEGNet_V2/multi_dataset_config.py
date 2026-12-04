"""
Multi-dataset config file for the training of hvEEGNet V2 (one toml file listing several datasets).

Format::

    # Length of the trials (top-level key, optional, default -1). See below.
    crop_time_samples = -1

    # Settings shared by every dataset. Optional: each [[datasets]] entry can override any of them.
    [common]
    resample      = true
    resample_freq = 250.0
    scale_factor  = 1e6

    [[datasets]]
    dataset_name = "BNCI2014_001"
    subjects     = [1]

    [[datasets]]
    dataset_name = "Schirrmeister2017"
    subjects     = [1]
    filter       = { filter_type = "bandpass", l_freq = 0.5, h_freq = 100.0 }

Every entry is merged with ``[common]`` (the entry wins; a nested ``filter`` is replaced as a whole, not merged) and must give a valid :class:`jade.config.dataset_config`.
The only extra key is ``scale_factor``, the factor multiplied to the data of that dataset after loading (e.g. 1e6 from volt to microvolt). It is not a field of ``dataset_config``, so it is removed before building the config.
An entry (and ``[common]``) without ``scale_factor`` uses the default of the caller (the ``--scale_factor`` argument of the training script).

A "classic" dataset config file (a single ``dataset_config``) is still accepted everywhere : it is read as a list with one dataset (it can also hold ``scale_factor`` and ``crop_time_samples``).

``crop_time_samples`` is a property of the whole list (the model needs a single number of time samples), so it is a top-level key, not a key of ``[common]`` or of an entry :

- positive integer : every trial is cropped to that number of samples (the first samples are kept). Error if a dataset has shorter trials.
- zero             : no crop, every dataset keeps its length (the training of hvEEGNet V2 then requires the same length for all of them).
- negative (default -1) : every trial is cropped to the shortest length among the datasets. The value actually used is written back in the config file of the run (see :func:`resolve_crop_time_samples` and :func:`write_dataset_config_file`).

This lives outside of jade on purpose, as the rest of the hvEEGNet V2 training.

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

from __future__ import annotations

# Specific imports
from typing import List, Optional, Tuple

# External libraries
import toml

# Internal libraries
from jade.config import dataset_config
from jade.config.generic import _strip_none

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Constants

# Keys of a multi-dataset file and the extra (non dataset_config) key of an entry
COMMON_KEY       = "common"
DATASETS_KEY     = "datasets"
SCALE_FACTOR_KEY = "scale_factor"
CROP_KEY         = "crop_time_samples"

# Default of crop_time_samples : crop to the shortest dataset
DEFAULT_CROP_TIME_SAMPLES = -1

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Functions

def is_multi_dataset_config(config_dict : dict) -> bool :
    """
    True if the dictionary (a loaded toml file) is a multi-dataset config, i.e. it has a ``[[datasets]]`` list.
    """
    return DATASETS_KEY in config_dict


def expand_dataset_config_dict(config_dict : dict, default_scale_factor : Optional[float] = None, default_filter : Optional[dict] = None) -> List[Tuple[dataset_config, Optional[float]]] :
    """
    Convert a loaded dataset config file (multi-dataset or classic) into a list of ``(dataset_config, scale_factor)``.

    Parameters
    ----------
    config_dict : dict
        The content of the toml file.
    default_scale_factor : float or None, optional
        Scale factor of the datasets that do not specify one (neither in their entry nor in ``[common]``).
    default_filter : dict or None, optional
        Filter of the datasets that do not specify one (neither in their entry nor in ``[common]``). Used by 0_prepare_config.py for the ``--path_filter_config`` argument.

    Returns
    -------
    list of (dataset_config, float or None)
        One element per dataset, in the order of the file.

    Raises
    ------
    ValueError
        If the multi-dataset file has no datasets, or if ``[common]`` / an entry is not a table.
    """

    # A classic file is a list with one dataset (its scale factor, if any, is removed as for the entries, and the crop is not a dataset_config key)
    if not is_multi_dataset_config(config_dict) :
        entry_list  = [{key : value for key, value in config_dict.items() if key != CROP_KEY}]
        common_dict = {}
    else :
        entry_list  = config_dict[DATASETS_KEY]
        common_dict = config_dict.get(COMMON_KEY, {})
        if not isinstance(entry_list, list) or len(entry_list) == 0 : raise ValueError(f"the multi-dataset config must have at least one [[{DATASETS_KEY}]] entry")
        if not isinstance(common_dict, dict) : raise ValueError(f"[{COMMON_KEY}] must be a table")

    expanded_list = []
    for idx_entry, entry in enumerate(entry_list) :
        if not isinstance(entry, dict) : raise ValueError(f"the dataset entry {idx_entry} must be a table, got {type(entry).__name__}")

        # Merge (the entry wins), then take out the scale factor
        merged_dict  = {**common_dict, **entry}
        scale_factor = merged_dict.pop(SCALE_FACTOR_KEY, default_scale_factor)
        if merged_dict.get("filter") is None and default_filter is not None : merged_dict["filter"] = default_filter

        expanded_list.append((dataset_config.from_dict(merged_dict), scale_factor))

    return expanded_list


def load_dataset_config_file(path_config : str, default_scale_factor : Optional[float] = None) -> List[Tuple[dataset_config, Optional[float]]] :
    """
    Load a dataset config file (multi-dataset or classic) as a list of ``(dataset_config, scale_factor)``. See :func:`expand_dataset_config_dict`.
    """
    return expand_dataset_config_dict(toml.load(path_config), default_scale_factor = default_scale_factor)


def to_multi_dataset_dict(expanded_list : List[Tuple[dataset_config, Optional[float]]], crop_time_samples : Optional[int] = None) -> dict :
    """
    Inverse of :func:`expand_dataset_config_dict` : a multi-dataset dictionary with every entry complete (no ``[common]``), ready to be saved with toml.

    The scale factor and the crop are written only when they are not None, and the None values are dropped (toml has no null), as in :meth:`jade.config.generic.generic_config.to_toml`.
    """
    entry_list = []
    for config, scale_factor in expanded_list :
        entry = _strip_none(config.to_dict())
        if scale_factor is not None : entry[SCALE_FACTOR_KEY] = scale_factor
        entry_list.append(entry)

    multi_dict = {} if crop_time_samples is None else {CROP_KEY : crop_time_samples}
    multi_dict[DATASETS_KEY] = entry_list

    return multi_dict


def get_crop_time_samples(config_dict : dict) -> int :
    """
    The ``crop_time_samples`` of a loaded dataset config file (multi-dataset or classic), ``DEFAULT_CROP_TIME_SAMPLES`` (-1) if absent.

    Raises
    ------
    ValueError
        If the value is not an integer.
    """
    crop_time_samples = config_dict.get(CROP_KEY, DEFAULT_CROP_TIME_SAMPLES)
    if isinstance(crop_time_samples, bool) or not isinstance(crop_time_samples, int) :
        raise ValueError(f"{CROP_KEY} must be an integer (positive = crop to that length, 0 = no crop, negative = crop to the shortest dataset), got {repr(crop_time_samples)}")

    return crop_time_samples


def resolve_crop_time_samples(crop_time_samples : int, n_times_list : List[int]) -> Optional[int] :
    """
    Number of time samples to keep, given the ``crop_time_samples`` option and the length of the trials of each dataset.

    Parameters
    ----------
    crop_time_samples : int
        The option : positive = that length, 0 = no crop, negative = the shortest length.
    n_times_list : list of int
        Number of time samples of the trials of each dataset.

    Returns
    -------
    int or None
        The length to crop to, or None for no crop (``crop_time_samples = 0``).

    Raises
    ------
    ValueError
        If ``crop_time_samples`` is positive and larger than the length of some dataset.
    """
    if crop_time_samples == 0 : return None
    if crop_time_samples < 0  : return min(n_times_list)

    if crop_time_samples > min(n_times_list) :
        raise ValueError(f"{CROP_KEY} = {crop_time_samples}, but some datasets have shorter trials (lengths {n_times_list}). Use a value <= {min(n_times_list)}, or a negative value to crop to the shortest.")

    return crop_time_samples


def write_dataset_config_file(path_config : str, crop_time_samples : int) -> None :
    """
    Write ``crop_time_samples`` in an existing dataset config file (multi-dataset or classic), keeping the rest of its content.

    Used by the training script to replace a negative value (crop to the shortest) with the length actually used, so the saved config of the run reproduces the data exactly.
    Note that the file is rewritten by toml, so its comments are lost : use it on the config copied in the folder of the run, not on a starting config.
    """
    config_dict = toml.load(path_config)
    config_dict = {CROP_KEY : crop_time_samples, **{key : value for key, value in config_dict.items() if key != CROP_KEY}}
    with open(path_config, "w", encoding = "utf-8") as file_handler :
        toml.dump(config_dict, file_handler)
