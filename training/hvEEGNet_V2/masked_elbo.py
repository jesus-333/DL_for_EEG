"""
ELBO of hvEEGNet V2 with a channel mask: the reconstruction term is computed only on the channels that exist.

It is the ELBO of jade (:class:`~jade.training.custom_loss_function.elbo.elbo_loss`, same :class:`~jade.config.loss_functions.elbo.elbo_config`, same KL term and warm-up) with one difference: the reconstruction error of a padded channel (or of a channel absent from the template) is never computed.

* For the DTW terms (``'soft_dtw'``, ``'block_dtw'``) only the sequences of the existing ``(trial, channel)`` pairs are passed to the DTW, then summed per trial. No computation is spent on the padding, and any mask is handled (not only "the first n channels").
* For ``'mse'`` and ``'l1'`` the error is summed over the existing channels and, with ``reduction = 'mean'``, divided by the number of existing values.

On a batch without padding the value is exactly the one of jade's ELBO, so a run on a single dataset can be compared with a run of the standard hvEEGNet.

Note that, as in hvEEGNet, the DTW term is *summed* over the channels (unless ``dtw_average_channels``): a trial with more channels weighs more. This matters only when datasets with different montages are mixed.

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

from __future__ import annotations

# External libraries
import torch
from torch import nn

# Internal libraries
from jade.config.loss_functions import get_loss_config
from jade.training.custom_loss_function import support_loss
from jade.training.custom_loss_function.elbo import elbo_terms

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Module constants

# Reconstruction terms supported with a channel mask.
SUPPORTED_RECONSTRUCTION_TYPES = ("mse", "l1", "soft_dtw", "block_dtw")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Loss

class masked_elbo_loss(nn.Module) :
    """
    ELBO with a channel mask, for :class:`~jade.model.hvEEGNet_V2.hvEEGNet_V2`.

    Parameters
    ----------
    config : elbo_config or dict
        The loss configuration (the ``[loss]`` section of the training config). ``reconstruction_type`` must be one of ``SUPPORTED_RECONSTRUCTION_TYPES``.
    """

    def __init__(self, config) :
        super().__init__()

        self.config = get_loss_config(config)
        if self.config.name != "elbo" :
            raise ValueError(f"the masked ELBO needs an elbo config, got a {self.config.name!r} config")
        if self.config.reconstruction_type not in SUPPORTED_RECONSTRUCTION_TYPES :
            raise ValueError(f"reconstruction_type {self.config.reconstruction_type!r} is not supported with a channel mask, use one of {SUPPORTED_RECONSTRUCTION_TYPES}")

        # The DTW wrapper of jade is reused only for its DTW function (the reduction is done here, with the mask).
        self.dtw_loss = support_loss.dtw_reconstruction_loss(self.config) if self.config.reconstruction_type in ("soft_dtw", "block_dtw") else None

        # Current epoch and weight of the KL term (same warm-up as jade's ELBO).
        self.current_epoch = 0
        self.kl_weight     = support_loss.compute_kl_weight(0, self.config.kl_warmup_type, self.config.kl_warmup_epochs, self.config.kl_warmup_start)


    def set_epoch(self, epoch : int) -> None :
        """
        Declare the current epoch (zero based) and update the weight of the KL term.
        """

        self.current_epoch = epoch
        self.kl_weight     = support_loss.compute_kl_weight(epoch, self.config.kl_warmup_type, self.config.kl_warmup_epochs, self.config.kl_warmup_start)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Reconstruction term

    def reconstruction_loss(self, x_reconstructed : torch.Tensor, x : torch.Tensor, channel_mask : torch.Tensor) -> torch.Tensor :
        """
        Reconstruction error on the existing channels only.

        Parameters
        ----------
        x_reconstructed : torch.Tensor
            The reconstruction, shape ``(B, depth, C, T)``.
        x : torch.Tensor
            The original trials (same shape).
        channel_mask : torch.Tensor
            Boolean mask, shape ``(B, C)`` (or ``(C,)``), True for the channels that exist.

        Returns
        -------
        torch.Tensor
            A scalar tensor.
        """

        batch_size, depth, n_channels, n_times = x.shape
        channel_mask = torch.as_tensor(channel_mask, device = x.device).bool()
        if channel_mask.dim() == 1 : channel_mask = channel_mask.unsqueeze(0).expand(batch_size, -1)

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # MSE / L1: error summed over the existing values

        if self.dtw_loss is None :
            difference = x_reconstructed - x
            error      = difference.pow(2) if self.config.reconstruction_type == "mse" else difference.abs()
            error_per_channel = error.sum(dim = (1, 3))                     # (B, C)
            total_error = (error_per_channel * channel_mask.to(error.dtype)).sum()

            # 'mean' divides by the number of existing values, as F.mse_loss / F.l1_loss do on an unpadded batch.
            if self.config.reduction == "mean" : return total_error / (channel_mask.sum() * depth * n_times).clamp_min(1)
            return total_error

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # DTW: only the existing (trial, channel) sequences, in the (sequences, time, features) layout of dtw_loss_functions

        x_sequences               = x.permute(0, 2, 3, 1)[channel_mask].contiguous()                # (n_existing, T, depth)
        x_reconstructed_sequences = x_reconstructed.permute(0, 2, 3, 1)[channel_mask].contiguous()
        dtw_per_sequence          = self.dtw_loss.get_dtw_function(x.device)(x_sequences, x_reconstructed_sequences).reshape(-1)

        # Sum per trial (the trial of each sequence is the row of its True entry in the mask).
        trial_of_sequence = channel_mask.nonzero(as_tuple = True)[0]
        dtw_per_trial     = torch.zeros(batch_size, dtype = dtw_per_sequence.dtype, device = x.device).index_add(0, trial_of_sequence, dtw_per_sequence)

        if self.config.dtw_average_channels     : dtw_per_trial = dtw_per_trial / channel_mask.sum(dim = 1).clamp_min(1)
        if self.config.dtw_average_time_samples : dtw_per_trial = dtw_per_trial / n_times

        return dtw_per_trial.mean() if self.config.reduction == "mean" else dtw_per_trial.sum()

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Full loss

    def forward(self, model_output, x : torch.Tensor, channel_mask : torch.Tensor) -> elbo_terms :
        """
        Compute the ELBO from the output of :class:`~jade.model.hvEEGNet_V2.hvEEGNet_V2`.

        Parameters
        ----------
        model_output : tuple
            The output of the model: the reconstruction on the real montage, followed by the latent quantities of hvEEGNet.
        x : torch.Tensor
            The original trials, shape ``(B, 1, C, T)``.
        channel_mask : torch.Tensor
            Boolean mask of the existing channels, shape ``(B, C)`` or ``(C,)``.

        Returns
        -------
        elbo_terms
            The total loss (field ``total``, the one to backpropagate) and its terms, as jade's ELBO.
        """

        x_reconstructed, mu_list, log_var_list, delta_mu_list, delta_log_var_list = model_output[: 5]

        reconstruction_loss = self.reconstruction_loss(x_reconstructed, x, channel_mask)
        kl_loss             = support_loss.kl_divergence_hierarchical(mu_list, log_var_list, delta_mu_list, delta_log_var_list)

        total_loss         = self.config.alpha * reconstruction_loss + self.config.beta * self.kl_weight * kl_loss
        total_loss_full_kl = self.config.alpha * reconstruction_loss + self.config.beta * kl_loss

        return elbo_terms(
            total          = total_loss,
            reconstruction = reconstruction_loss,
            kl             = kl_loss,
            kl_weight      = self.kl_weight,
            total_full_kl  = total_loss_full_kl,
        )
