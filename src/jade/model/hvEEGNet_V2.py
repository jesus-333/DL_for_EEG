"""
Implementation of hvEEGNet V2: hvEEGNet wrapped between the two layers of the Attention-Channel Map.

.. code-block:: text

    x (B, 1, C, T) --acm_encoder--> y (B, H, Q, T) --hvEEGNet--> y_hat (B, H, Q, T) --acm_decoder--> x_r (B, 1, C, T)

The Attention-Channel Map (:mod:`jade.model.acm`) maps a trial recorded with any montage onto ``Q`` virtual electrodes (``H`` heads, which become the depth axis of the input of hvEEGNet), and maps the output of hvEEGNet back onto the real montage, where the loss is computed.
The inner hvEEGNet is the unchanged :class:`~jade.model.hvEEGNet.hvEEGNet`, built for the geometry of the virtual signal (see :class:`~jade.config.model.hvEEGNet_V2_cfg.hvEEGNet_V2_config`).

Every option of the channel map is available through the ``[acm]`` section of the config: several heads, the learned score, learned virtual positions and the two decoders (separate or tied).

The forward needs the positions of the real electrodes (and, for padded montages, a channel mask), because the montage may change from one batch, or one trial, to the next.
For this reason the model is experimental (``task = 'experimental'``): it is trained by an ad-hoc script, not by :mod:`jade.training`.

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

from __future__ import annotations

# Full module imports
import warnings

# Specific imports
from typing import Optional, Sequence, Tuple

# External libraries
import torch
from torch import nn

# Internal imports
from jade.config.model import get_model_config
from jade.model.acm import get_acm_layers
from jade.model.hvEEGNet import hvEEGNet

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Model

class hvEEGNet_V2(nn.Module) :
    """
    hvEEGNet with the Attention-Channel Map: a montage-agnostic hierarchical VAE for EEG.

    Parameters
    ----------
    config : hvEEGNet_V2_config or dict
        The model configuration (a dict is promoted through :func:`~jade.config.model.get_model_config`).

    Attributes
    ----------
    acm_encoder : jade.model.acm.acm_encoder
        Real montage -> virtual electrodes.
    hveegnet : jade.model.hvEEGNet.hvEEGNet
        The inner hierarchical VAE, working on the virtual signal.
    acm_decoder : jade.model.acm.acm_decoder
        Virtual electrodes -> real montage. It shares the virtual positions with the encoder.

    Notes
    -----
    The channel masks follow the convention of :mod:`jade.model.acm`: True for a channel that exists. Two masks can be given to the forward:

    * ``channel_mask``, the channels that exist in the trial (False for the zero-padding of a batch that mixes montages). The output is zero on the absent channels.
    * ``input_mask``, the channels the encoder is allowed to see (by default ``channel_mask``). Setting some existing channels to False here implements the channel-dropout augmentation of Section 7 of the channel map notes: the model must reconstruct electrodes it did not observe.

    With the separate decoder the output covers every channel of ``channel_mask``.
    With the tied decoder only the observed channels can be reconstructed (the pseudo-inverse of the encoder map has nothing to invert on a channel the encoder did not see), so the decoder uses ``input_mask`` and the dropped channels are zero in the output: channel dropout is meaningful only with the separate decoder.
    """

    def __init__(self, config) :
        super().__init__()

        # Accept a plain dict and promote it to the proper config.
        self.config = get_model_config(config)

        # Channel map (the encoder and the decoder share the virtual positions) and inner model.
        self.acm_encoder, self.acm_decoder = get_acm_layers(self.config.acm)
        self.hveegnet = hvEEGNet(self.config.hveegnet)

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    # Helpers

    def get_channel_positions(self, channel_names : Sequence[str], on_missing : str = "raise") -> Tuple[torch.Tensor, torch.Tensor] :
        """
        Positions (and mask) of a list of real channels, looked up in the template of the channel map.

        See :meth:`jade.model.acm.acm_encoder.get_channel_positions`.

        Parameters
        ----------
        channel_names : sequence of str
            Names of the ``C`` channels, in the order of the data.
        on_missing : str, default 'raise'
            What to do with a channel absent from the template (``'raise'`` or ``'mask'``).

        Returns
        -------
        positions : torch.Tensor
            Tensor of shape ``(C, 3)``.
        mask : torch.Tensor
            Boolean tensor of shape ``(C,)``.
        """

        return self.acm_encoder.get_channel_positions(channel_names, on_missing = on_missing)


    def _decoder_mask(self, channel_mask, input_mask) :
        """
        Mask used by the decoder: the existing channels for the separate decoder, the observed ones for the tied decoder (see the notes of the class).
        """

        if self.config.acm.decoder_type == "tied" : return input_mask
        return channel_mask

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    # Public API

    def forward(self, x : torch.Tensor, channel_positions, channel_mask = None, input_mask = None, h : torch.Tensor = None, use_mean : bool = False) :
        """
        Map the trials onto the virtual electrodes, run hvEEGNet and map its reconstruction back onto the real montage.

        Parameters
        ----------
        x : torch.Tensor
            A batch of EEG trials, shape ``(B, 1, C, T)`` (or ``(B, C, T)``).
        channel_positions : torch.Tensor or array-like
            Positions of the real electrodes on the unit sphere, shape ``(C, 3)`` or ``(B, C, 3)`` (see :meth:`get_channel_positions`).
        channel_mask : torch.Tensor, array-like or None, optional
            Mask of the channels that exist, shape ``(C,)`` or ``(B, C)``. None (the default) means that every channel exists.
        input_mask : torch.Tensor, array-like or None, optional
            Mask of the channels the encoder can see (channel-dropout augmentation), shape ``(C,)`` or ``(B, C)``. None (the default) means ``channel_mask``.
            It should be a subset of ``channel_mask``.
        h : torch.Tensor, optional
            Extra input of the deepest decoder level of hvEEGNet, see :meth:`jade.model.hvEEGNet.hvEEGNet.forward`.
        use_mean : bool, optional
            If True every latent variable is set to its mean instead of being sampled, see :meth:`jade.model.hvEEGNet.hvEEGNet.forward`. By default False.

        Returns
        -------
        x_reconstructed : torch.Tensor
            The reconstruction on the real montage, shape ``(B, 1, C, T)``, zero on the absent channels.
        mu_list, log_var_list, delta_mu_list, delta_log_var_list, z_list : list of torch.Tensor
            The latent quantities of hvEEGNet, exactly as returned by :meth:`jade.model.hvEEGNet.hvEEGNet.forward`.
        y : torch.Tensor
            The virtual signal (input of hvEEGNet), shape ``(B, H, Q, T)``.
        y_reconstructed : torch.Tensor
            The reconstruction of hvEEGNet in the virtual space, shape ``(B, H, Q, T)``.
        encoder_map : torch.Tensor
            The encoder map ``A``, shape ``(B', H, Q, C)``.
        coverage_gap : torch.Tensor
            The missing coverage ``gamma``, shape ``(B', H, Q)``.

        Notes
        -----
        The first six elements have the layout of the output of hvEEGNet (with the reconstruction on the real montage), so ``output[0]`` is the reconstruction and the hierarchical KL term can be computed from ``output[1:5]`` as for hvEEGNet.
        The order is append-only.
        """

        if input_mask is None : input_mask = channel_mask

        # Real montage -> virtual electrodes (the encoder sees only the channels of input_mask).
        y, encoder_map, coverage_gap = self.acm_encoder(x, channel_positions, input_mask, return_map = True)

        # Inner hierarchical VAE, on the virtual signal.
        y_reconstructed, mu_list, log_var_list, delta_mu_list, delta_log_var_list, z_list = self.hveegnet(y, h = h, use_mean = use_mean)

        # Virtual electrodes -> real montage.
        x_reconstructed = self.acm_decoder(y_reconstructed, channel_positions, self._decoder_mask(channel_mask, input_mask), encoder_map = encoder_map)

        return x_reconstructed, mu_list, log_var_list, delta_mu_list, delta_log_var_list, z_list, y, y_reconstructed, encoder_map, coverage_gap


    def reconstruct(self, x : torch.Tensor, channel_positions, channel_mask = None, no_grad : bool = True, use_mean : bool = False) -> torch.Tensor :
        """
        Reconstruct a batch of trials on their own montage.

        This method does not change the mode of the model: call ``model.eval()`` first to disable dropout and use the running statistics of the batch normalization.

        Parameters
        ----------
        x : torch.Tensor
            A batch of EEG trials, shape ``(B, 1, C, T)``.
        channel_positions : torch.Tensor or array-like
            Positions of the real electrodes, shape ``(C, 3)`` or ``(B, C, 3)``.
        channel_mask : torch.Tensor, array-like or None, optional
            Mask of the channels that exist. None (the default) means that every channel exists.
        no_grad : bool, optional
            If True (the default) the computation is done inside :func:`torch.no_grad`.
        use_mean : bool, optional
            If True the latent variables are set to their means, so the reconstruction is deterministic in eval mode. By default False.

        Returns
        -------
        torch.Tensor
            The reconstruction, shape ``(B, 1, C, T)``.
        """

        if no_grad :
            with torch.no_grad() :
                return self.forward(x, channel_positions, channel_mask, use_mean = use_mean)[0]

        return self.forward(x, channel_positions, channel_mask, use_mean = use_mean)[0]


    def encode(self, x : torch.Tensor, channel_positions, channel_mask = None) :
        """
        Parameters of the deepest latent distribution ``q(z_0 | x)`` of a batch of trials, see :meth:`jade.model.hvEEGNet.hvEEGNet.encode`.

        Parameters
        ----------
        x : torch.Tensor
            A batch of EEG trials, shape ``(B, 1, C, T)``.
        channel_positions : torch.Tensor or array-like
            Positions of the real electrodes, shape ``(C, 3)`` or ``(B, C, 3)``.
        channel_mask : torch.Tensor, array-like or None, optional
            Mask of the channels that exist. None (the default) means that every channel exists.

        Returns
        -------
        mu : torch.Tensor
            The mean of the approximate posterior of ``z_0``.
        log_var : torch.Tensor
            The logarithm of its variance.
        """

        return self.hveegnet.encode(self.acm_encoder(x, channel_positions, channel_mask))


    def generate(self, channel_positions = None, n_samples : int = 1, z : torch.Tensor = None, device = None, no_grad : bool = True, h : torch.Tensor = None) -> torch.Tensor :
        """
        Generate new synthetic EEG trials, on a given montage or in the virtual space.

        hvEEGNet generates virtual signals from its prior (see :meth:`jade.model.hvEEGNet.hvEEGNet.generate`), then the separate decoder maps them onto the requested montage.
        The tied decoder cannot do the last step: it inverts the encoder map, which exists only for an input trial, and a generated sample has none (Section 6.4 of the channel map notes).
        With the tied decoder the montage is therefore ignored (with a warning) and the virtual signals are returned.

        Parameters
        ----------
        channel_positions : torch.Tensor, array-like or None, optional
            Positions of the electrodes of the montage to generate, shape ``(C, 3)``. If None (the default) the virtual signals are returned. Ignored with the tied decoder.
        n_samples : int, optional
            Number of trials to generate, by default 1. Ignored when ``z`` is given.
        z : torch.Tensor, optional
            The deepest latent variables to decode, by default None (sampled from the prior).
        device : torch.device or str, optional
            Where the latent variables are created, by default the device of the model.
        no_grad : bool, optional
            If True (the default) the computation is done inside :func:`torch.no_grad`.
        h : torch.Tensor, optional
            Extra input of the deepest decoder level of hvEEGNet.

        Returns
        -------
        torch.Tensor
            The generated trials, shape ``(n_samples, 1, C, T)`` on the requested montage, or ``(n_samples, H, Q, T)`` in the virtual space (no montage, or tied decoder).
        """

        if channel_positions is not None and self.config.acm.decoder_type == "tied" :
            warnings.warn("the tied decoder cannot map a generated sample onto a montage (it inverts the encoder map, which exists only for an input trial): channel_positions is ignored and the virtual signals are returned. Use acm.decoder_type = 'separate' to generate on a montage.", stacklevel = 2)
            channel_positions = None

        def _generate() :
            y_generated = self.hveegnet.generate(n_samples = n_samples, z = z, device = device, no_grad = False, h = h)
            if channel_positions is None : return y_generated
            return self.acm_decoder(y_generated, channel_positions)

        if no_grad :
            with torch.no_grad() :
                return _generate()

        return _generate()
