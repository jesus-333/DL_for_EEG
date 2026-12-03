"""
Dataset that concatenates several EEG datasets recorded with different montages, for the training of hvEEGNet V2.

Every trial is zero-padded to the largest number of channels among the sources, and it is returned together with the positions of its electrodes and the channel mask (True for the channels that exist), so a batch can mix trials of different montages (Section 2 of the channel map notes).

This lives outside of jade on purpose: hvEEGNet V2 is experimental, and so is the way its data is handled.

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

from __future__ import annotations

# Full module imports
import bisect
import logging

# Specific imports
from typing import Optional, Sequence

# External libraries
import torch
from torch.utils.data import Dataset

# Internal libraries
from jade.model.acm import get_channel_positions

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Module logger

logger = logging.getLogger(__name__)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Dataset

class multi_montage_dataset(Dataset) :
    """
    Concatenation of EEG datasets with (possibly) different montages.

    Each item is the tuple ``(x, channel_positions, channel_mask, source_index)``:

    * ``x``, the trial zero-padded to ``n_channels`` channels, shape ``(1, n_channels, T)``;
    * ``channel_positions``, the positions of its electrodes on the unit sphere, shape ``(n_channels, 3)`` (zero for the padding);
    * ``channel_mask``, boolean, shape ``(n_channels,)``: True for the channels that exist and are in the template;
    * ``source_index``, the index of the source dataset the trial comes from (useful to monitor the loss of each dataset).

    The default collate function of :class:`torch.utils.data.DataLoader` stacks them into ``(B, 1, n_channels, T)``, ``(B, n_channels, 3)``, ``(B, n_channels)`` and ``(B,)``, which is exactly what :class:`~jade.model.hvEEGNet_V2.hvEEGNet_V2` expects.

    The channels absent from the template (e.g. EOG, EMG, bipolar derivations) are kept in the data but masked: the encoder gives them zero weight and the masked loss ignores them.

    Parameters
    ----------
    datasets : sequence of torch.utils.data.Dataset
        The source datasets. Each item must be a trial of shape ``(1, C, T)`` (or ``(C, T)``), or a tuple whose first element is the trial (e.g. the ``(data, label)`` pairs of :class:`~jade.dataset.dataset_time.EEG_Dataset`, also through a :class:`torch.utils.data.Subset`). All the sources must have the same ``T``.
    channel_names : sequence of sequence of str
        The channel names of each source, in the order of its data.
    template : str
        The template used to look up the positions. It must be the template of the model (``model.config.acm.template``).
    source_names : sequence of str, optional
        A name for each source, used in the log messages only. By default ``source_0``, ``source_1``, ...
    """

    def __init__(self, datasets : Sequence[Dataset], channel_names : Sequence[Sequence[str]], template : str, source_names : Optional[Sequence[str]] = None) :
        super().__init__()

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Input checks

        if len(datasets) == 0 :
            raise ValueError("datasets cannot be empty")
        if len(channel_names) != len(datasets) :
            raise ValueError(f"channel_names must have one list per dataset: got {len(channel_names)} lists for {len(datasets)} datasets")
        if source_names is None :
            source_names = [f"source_{index}" for index in range(len(datasets))]
        if len(source_names) != len(datasets) :
            raise ValueError(f"source_names must have one name per dataset: got {len(source_names)} names for {len(datasets)} datasets")

        self.datasets      = list(datasets)
        self.channel_names = [list(names) for names in channel_names]
        self.source_names  = list(source_names)
        self.template      = template

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Geometry (number of channels and time samples of each source)

        n_times_per_source = []
        for source_name, dataset, names in zip(self.source_names, self.datasets, self.channel_names) :
            first_trial = self._get_trial(dataset, 0)
            if first_trial.shape[-2] != len(names) :
                raise ValueError(f"{source_name}: the trials have {first_trial.shape[-2]} channels but {len(names)} channel names were given")
            n_times_per_source.append(first_trial.shape[-1])

        if len(set(n_times_per_source)) != 1 :
            raise ValueError(f"all the sources must have the same number of time samples, got {dict(zip(self.source_names, n_times_per_source))}")

        self.n_times    = n_times_per_source[0]
        self.n_channels = max(len(names) for names in self.channel_names)

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Positions and masks of each source (padded to n_channels)

        self.positions_per_source = []
        self.mask_per_source      = []
        for source_name, names in zip(self.source_names, self.channel_names) :
            positions, mask = get_channel_positions(names, template = template, on_missing = "mask")

            missing_channels = [name for name, found in zip(names, mask.tolist()) if not found]
            if len(missing_channels) > 0 :
                logger.warning("%s: channels not in the template %r, masked (ignored by the model and the loss): %s", source_name, template, missing_channels)

            padded_positions = torch.zeros(self.n_channels, 3)
            padded_mask      = torch.zeros(self.n_channels, dtype = torch.bool)
            padded_positions[: len(names)] = positions
            padded_mask[: len(names)]      = mask

            self.positions_per_source.append(padded_positions)
            self.mask_per_source.append(padded_mask)

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Index (as in torch.utils.data.ConcatDataset)

        self.cumulative_sizes = []
        total_size = 0
        for dataset in self.datasets :
            total_size += len(dataset)
            self.cumulative_sizes.append(total_size)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Helpers

    @staticmethod
    def _get_trial(dataset : Dataset, index : int) -> torch.Tensor :
        """
        Return the trial of a source as a float tensor of shape ``(1, C, T)``, whatever the source yields.
        """

        item  = dataset[index]
        trial = item[0] if isinstance(item, (tuple, list)) else item
        trial = torch.as_tensor(trial, dtype = torch.float32)
        if trial.dim() == 2 : trial = trial.unsqueeze(0)
        if trial.dim() != 3 or trial.shape[0] != 1 :
            raise ValueError(f"each trial must have shape (1, C, T) or (C, T), got {tuple(trial.shape)}")

        return trial


    def summary(self) -> str :
        """
        One line per source: name, number of trials, number of channels (and how many are masked).
        """

        lines = [f"multi_montage_dataset: {len(self)} trials, padded to {self.n_channels} channels x {self.n_times} time samples (template {self.template!r})"]
        for source_name, dataset, names, mask in zip(self.source_names, self.datasets, self.channel_names, self.mask_per_source) :
            lines.append(f"\t{source_name}: {len(dataset)} trials, {len(names)} channels ({int(mask.sum())} in the template)")

        return "\n".join(lines)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Dataset protocol

    def __len__(self) -> int :
        return self.cumulative_sizes[-1]


    def __getitem__(self, index : int) :
        if index < 0 : index += len(self)
        if not 0 <= index < len(self) : raise IndexError(f"index {index} out of range for a dataset of {len(self)} trials")

        # Source and local index.
        source_index = bisect.bisect_right(self.cumulative_sizes, index)
        local_index  = index - (self.cumulative_sizes[source_index - 1] if source_index > 0 else 0)

        # Zero-padding to n_channels.
        trial = self._get_trial(self.datasets[source_index], local_index)
        x = torch.zeros(1, self.n_channels, self.n_times)
        x[:, : trial.shape[1]] = trial

        return x, self.positions_per_source[source_index], self.mask_per_source[source_index], source_index
