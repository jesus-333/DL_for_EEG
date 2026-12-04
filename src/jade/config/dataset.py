"""
Dataset configuration.

:class:`~jade.config.dataset.dataset_config` gathers everything needed to download and preprocess a moabb dataset before it is wrapped into an :class:`~jade.dataset.dataset_time.EEG_Dataset`:

* which dataset and which subject(s) to download,
* the (optional) (band-pass / notch / ...) filtering, as a nested :class:`~jade.config.filter.filter_config`,
* optional resampling (a flag plus the target frequency),
* the normalization scheme forwarded to :class:`~jade.dataset.dataset_time.EEG_Dataset`.

The filtering is optional: when it is left unspecified (``filter = None``, the default) no filter is applied and the raw signal is kept.
Serialized to TOML the nested filter becomes its own ``[filter]`` section (which is simply omitted when no filter is set).
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

from __future__ import annotations

# Specific imports
from dataclasses import dataclass
from typing import List, Optional

# Internal imports
from jade.config.filter import filter_config
from jade.config.generic import generic_config

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Module constants

# Normalization codes understood by jade.dataset.dataset_time.EEG_Dataset.
# -1 = none, 1 = min-max over the whole dataset, 2 = per-trial per-channel, 3 = per-trial.
NORMALIZE_CODES = (-1, 1, 2, 3)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Support functions

def _check_session_list(session_list, field_name : str) -> List[str] :
    """
    Validate a list of session names (``train_sessions`` / ``test_sessions``) and return it as a list of strings.

    Integers are converted to strings, since moabb session names are strings (``'0'``, ``'1'``, ...) but in a TOML file ``[0]`` is easy to write.
    """
    if not isinstance(session_list, (list, tuple)) or len(session_list) == 0 :
        raise ValueError(f"{field_name} must be a non-empty list of session names, got {repr(session_list)}")

    cleaned_list = []
    for session_name in session_list :
        if isinstance(session_name, bool) or not isinstance(session_name, (str, int)) :
            raise ValueError(f"every element of {field_name} must be a session name (str), got {repr(session_name)}")
        cleaned_list.append(str(session_name))

    if len(set(cleaned_list)) != len(cleaned_list) : raise ValueError(f"{field_name} contains duplicated sessions : {cleaned_list}")

    return cleaned_list

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Dataset config class

@dataclass
class dataset_config(generic_config) :
    """
    Configuration to download and preprocess a moabb dataset.

    Parameters
    ----------
    dataset_name : str
        Name of the moabb dataset to load (e.g. ``'BNCI2014_001'``). Required.
    subjects : list of int or None, default None
        Subjects to download. ``None`` means every subject of the dataset.
        Each entry must be a positive integer.
    filter : filter_config, dict or None, default None
        Filtering to apply to the raw signal (nested config).
        ``None`` (the default) means no filtering: the raw signal is kept as-is.
        A dict is promoted to a :class:`~jade.config.filter.filter_config`; an empty dict is treated as ``None`` (no filtering).
    resample : bool, default False
        Whether to resample the signal after filtering.
    resample_freq : float or None, default None
        Target sampling frequency (Hz). Required (and must be positive) when ``resample`` is True.
    normalize : int, default -1
        Normalization scheme forwarded to :class:`~jade.dataset.dataset_time.EEG_Dataset` (one of ``NORMALIZE_CODES``).
    use_original_split : bool, default True
        How :func:`~jade.dataset.moabb_dataset.get_dataset` divides the data into train and test.
        When ``True`` the split follows the moabb session names (the original division, e.g. BNCI2014_001's ``'0train'`` / ``'1test'``); when the session names carry no such division (a single session, or names with no train/test marker) it falls back to the random split driven by ``split_train_test``.
        When ``False`` the random split is always used, ignoring the session names.
    split_train_test : float, default 0.5
        Fraction of the samples used for **training** when the random split is applied (the remaining ``1 - split_train_test`` is used for test). Must be between 0 and 1.
        It is used when ``use_original_split`` is ``False``, or when ``use_original_split`` is ``True`` but the session names do not indicate a train/test division.
        See :func:`~jade.dataset.moabb_dataset.create_train_test_split_indices` for how the split is built.
    seed : int, default 42
        Non-negative seed feeding the random train/test split (via :func:`~jade.dataset.moabb_dataset.create_train_test_split_indices`).
        :func:`~jade.dataset.moabb_dataset.get_dataset` builds both splits from a single partition of the pooled trials, so they are always complementary; the seed only fixes *which* trials land in each split, making that partition reproducible across runs.
        It is kept a concrete int (not ``None``, default 42) so the split is reproducible out of the box - set it to a different value to draw a different (still reproducible) split.
    train_sessions : list of str or None, default None
        Explicit train/test split by session : the names (as given by moabb, e.g. ``'0'``, ``'1'``, ``'0A'``) of the sessions whose trials form the training set.
        Must be given together with ``test_sessions`` (both or neither), and the two lists must be disjoint. Sessions in neither list are not used.
        When set, it takes precedence over ``use_original_split`` / ``split_train_test`` : useful for datasets recorded in several sessions (e.g. different days) whose names carry no train/test marker (e.g. BNCI2015_004, ``'0'`` and ``'1'``).
        Integers are accepted and converted to strings (moabb session names are strings). Every name must exist in the dataset, otherwise :func:`~jade.dataset.moabb_dataset.get_dataset` raises an error listing the available ones.
    test_sessions : list of str or None, default None
        The names of the sessions whose trials form the test set. See ``train_sessions``.
    dataset_folder : str or None, default None
        Directory where the dataset is downloaded and looked up. ``None`` means the folder currently in the MNE config (``~/.mne/mne-python.json``), i.e. the last ``dataset_folder`` set by any run (``~/mne_data`` if none was ever set): the setting is persistent and global.
        ``~`` is expanded, environment variables are not (write the path explicitly).
        Forwarded to :func:`~jade.dataset.moabb_dataset.download_dataset`; note that moabb treats this as a single global setting (only the last folder set is consulted).
    """

    dataset_name       : str = ""
    subjects           : Optional[List[int]] = None
    filter             : Optional[filter_config] = None
    resample           : bool = False
    resample_freq      : Optional[float] = None
    normalize          : int = -1
    use_original_split : bool = True
    split_train_test   : float = 0.5
    seed               : int = 42
    train_sessions     : Optional[List[str]] = None
    test_sessions      : Optional[List[str]] = None
    dataset_folder     : Optional[str] = None

    def __post_init__(self) -> None :
        """
        Validate the dataset parameters after initialization.
        """

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Check the dataset name

        if not self.dataset_name : raise ValueError("dataset_name must be a non-empty string")

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Check the subjects list

        if self.subjects is not None :
            if not isinstance(self.subjects, (list, tuple)) : raise ValueError(f"subjects must be a list of ints or None, got {type(self.subjects)}")

            # Every subject must be a positive int (bool is explicitly rejected, since bool is a subclass of int).
            cleaned_subjects = []
            for subject in self.subjects :
                if not isinstance(subject, int) or isinstance(subject, bool) or subject <= 0 :
                    raise ValueError(f"every subject must be a positive int, got {repr(subject)}")
                cleaned_subjects.append(int(subject))
            self.subjects = cleaned_subjects

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Normalize the (optional) filter

        # The filter is optional: when it is None no filter is applied and the raw signal is kept.
        # A dict coming from a TOML/JSON file is promoted to a filter_config so the nested config is always a proper dataclass instance (or None).
        # An empty dict carries no filter parameters, so it is treated as None (no filtering) too.
        if isinstance(self.filter, dict) :
            self.filter = filter_config.from_dict(self.filter) if self.filter else None
        elif self.filter is not None and not isinstance(self.filter, filter_config) :
            raise ValueError("filter must be a filter_config, a dict or None, got {}".format(type(self.filter)))

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Check resampling and normalization

        if self.resample :
            if self.resample_freq is None or self.resample_freq <= 0 :
                raise ValueError("resample is True, so resample_freq must be a positive number (got {})".format(repr(self.resample_freq)))

        if self.normalize not in NORMALIZE_CODES :
            raise ValueError("normalize must be one of {}, got {}".format(NORMALIZE_CODES, repr(self.normalize)))

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Check the train / test split parameters

        # use_original_split is a plain boolean flag (session-name split vs. random split).
        if not isinstance(self.use_original_split, bool) :
            raise ValueError("use_original_split must be a bool, got {}".format(repr(self.use_original_split)))

        # split_train_test is the fraction of samples used for training (the rest is used for test).
        # It must be a number in [0, 1]; bool is rejected first, being a subclass of int.
        if isinstance(self.split_train_test, bool) or not isinstance(self.split_train_test, (int, float)) :
            raise ValueError("split_train_test must be a float between 0 and 1, got {}".format(repr(self.split_train_test)))
        if not (0.0 <= float(self.split_train_test) <= 1.0) :
            raise ValueError("split_train_test must be between 0 and 1, got {}".format(repr(self.split_train_test)))
        self.split_train_test = float(self.split_train_test)

        # seed feeds the random train/test split. It must be a concrete non-negative int (bool rejected).
        # get_dataset builds both splits from a single partition, so they are always complementary; the seed
        # only fixes which trials land where, keeping the split reproducible across runs (default 42, not None).
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0 :
            raise ValueError("seed must be a non-negative int, got {}".format(repr(self.seed)))

        # Explicit split by session names : both lists or neither, each a non-empty list of names, and no session in both.
        if (self.train_sessions is None) != (self.test_sessions is None) :
            raise ValueError("train_sessions and test_sessions must be given together (both or neither), got train_sessions = {} and test_sessions = {}".format(repr(self.train_sessions), repr(self.test_sessions)))
        if self.train_sessions is not None :
            self.train_sessions = _check_session_list(self.train_sessions, "train_sessions")
            self.test_sessions  = _check_session_list(self.test_sessions, "test_sessions")
            common_sessions = set(self.train_sessions) & set(self.test_sessions)
            if common_sessions : raise ValueError("train_sessions and test_sessions must be disjoint, both contain {}".format(sorted(common_sessions)))

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Check the download folder

        # The download folder is optional (None = moabb default), but when given it must be a string path.
        if self.dataset_folder is not None and not isinstance(self.dataset_folder, str) :
            raise ValueError("dataset_folder must be a string path or None, got {}".format(type(self.dataset_folder)))
