"""
Attention-Channel Map (ACM): a position-based virtual headset for montage-agnostic EEG models.

The two layers of this module map a trial recorded with any montage onto a fixed set of ``Q`` virtual electrodes, and back (see ``other/notes/channel_map/channel_map.pdf`` for the full derivation):

.. code-block:: text

    X (C x T) --acm_encoder--> Y (H x Q x T) --model--> Y_hat (H x Q x T) --acm_decoder--> X_hat (C x T)

* :class:`acm_encoder` (Section 3 of the notes). Each virtual electrode ``q`` attends to the real electrodes ``c`` with logits ``s_qc = kappa_q <u_q, p_c>`` (a Gaussian kernel on the unit sphere), plus an optional learned term ``<W_Q phi(u_q), W_K phi(p_c)> / sqrt(d)`` (Section 3.5).
  A null logit ``b_q`` (Section 3.2) lets a virtual electrode that no real electrode covers go to zero instead of being invented.
  With ``H`` heads (Section 3.4) each head has its own concentrations and null logits, so it looks at the scalp at a different spatial scale; the heads become the depth axis of the output.
* :class:`acm_decoder` (Section 4). Either a separate position-based kernel, with one concentration per head, whose output is averaged over the heads (Section 4.1), or the pseudo-inverse of the stacked encoder map (Section 4.2).

The map depends only on the electrode positions, never on the signal: the same matrix is applied at every time sample, so the time resolution and the units (µV) are preserved.

Both layers receive the positions of the real electrodes at every call, because the montage may change from one batch (or one trial) to the next.
:meth:`acm_encoder.get_channel_positions` (or :meth:`acm_decoder.get_channel_positions`) converts a list of channel names into those positions, looking them up in the template of the layer (it needs ``mne``, which provides the electrode template).
Prefer it to the module-level :func:`get_channel_positions`: the real and the virtual positions must come from the same template, otherwise they live in different frames.
Trials with different montages can be batched by zero-padding them to the same number of channels and passing a channel mask.

Both layers are built from the same :class:`~jade.config.model.acm_cfg.acm_config`; :func:`get_acm_layers` builds the pair at once (and makes them share the virtual electrodes).

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

from __future__ import annotations

# Full module imports
import functools
import math
import re

# Specific imports
from typing import Dict, Optional, Sequence, Tuple, Union

# External libraries
import numpy as np
import torch
from torch import nn

# Internal imports
from jade.config.model.acm_cfg import acm_config

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Module constants

# Old 10-20 names and their modern 10-10 equivalent (Section 2 of the notes).
OLD_CHANNEL_NAMES = {
    "t3" : "t7",
    "t4" : "t8",
    "t5" : "p7",
    "t6" : "p8",
}

# Accepted values of the on_missing argument of get_channel_positions.
ON_MISSING_OPTIONS = ("raise", "mask")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Electrode positions (template lookup and projection on the unit sphere)

def normalize_channel_name(channel_name : str) -> str :
    """
    Normalize a channel name before looking it up in the template.

    The name is lower-cased, a leading ``EEG`` prefix (e.g. ``EEG-Fz``, ``EEG Fz``, ``EEG_Fz``) and a trailing reference suffix (e.g. ``Fz-REF``, ``Fz-LE``, ``Fz-AR``) are removed, and the old 10-20 names are translated (``T3 -> T7``, ``T4 -> T8``, ``T5 -> P7``, ``T6 -> P8``).

    Parameters
    ----------
    channel_name : str
        The channel name, as stored in the dataset.

    Returns
    -------
    str
        The normalized (lower-case) name.
    """

    normalized_name = str(channel_name).strip().lower()

    # Dataset-specific prefix and suffix. Note that the separator is mandatory for the suffix, so no valid name is truncated.
    normalized_name = re.sub(r"^eeg[\s\-_:]*", "", normalized_name)
    normalized_name = re.sub(r"[\s\-_]+(ref|le|ar)$", "", normalized_name)

    # Old 10-20 names.
    return OLD_CHANNEL_NAMES.get(normalized_name, normalized_name)


def fit_sphere(points : np.ndarray, n_iterations : int = 50) -> Tuple[np.ndarray, float] :
    """
    Fit the sphere that best approximates a set of 3D points, in the least-squares sense of Eq. (2) of the notes.

    The (linear) algebraic fit ``||r||^2 = 2 <o, r> + (rho^2 - ||o||^2)`` gives the starting point, then Gauss-Newton refines the centre and the radius to minimize the geometric error ``sum_n (||r_n - o|| - rho)^2``.

    Parameters
    ----------
    points : numpy.ndarray
        Array of shape ``(N, 3)`` with the points (``N >= 4``).
    n_iterations : int, default 50
        Maximum number of Gauss-Newton iterations.

    Returns
    -------
    center : numpy.ndarray
        Centre ``o`` of the sphere, shape ``(3,)``.
    radius : float
        Radius ``rho`` of the sphere.
    """

    points = np.asarray(points, dtype = np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 4 :
        raise ValueError(f"points must have shape (N, 3) with N >= 4, got {points.shape}")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Algebraic fit (starting point)

    design_matrix = np.concatenate([2 * points, np.ones((points.shape[0], 1))], axis = 1)
    target        = np.sum(points ** 2, axis = 1)
    solution, *_  = np.linalg.lstsq(design_matrix, target, rcond = None)
    center        = solution[:3]
    radius        = float(np.sqrt(solution[3] + center @ center))

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Geometric fit (Gauss-Newton on the centre and the radius)

    for _ in range(n_iterations) :
        difference = points - center
        distance   = np.linalg.norm(difference, axis = 1)
        residual   = distance - radius

        # Jacobian of the residuals with respect to (center, radius).
        jacobian = np.concatenate([-difference / distance[:, None], -np.ones((points.shape[0], 1))], axis = 1)
        step, *_ = np.linalg.lstsq(jacobian, -residual, rcond = None)

        center = center + step[:3]
        radius = radius + float(step[3])
        if np.linalg.norm(step) < 1e-12 : break

    return center, radius


@functools.lru_cache(maxsize = None)
def _load_template(template : str) -> Tuple[Dict[str, np.ndarray], np.ndarray, float] :
    """
    Load an MNE standard montage and project every electrode on the unit sphere (Section 2 of the notes).

    The result is cached, since the template never changes.

    Parameters
    ----------
    template : str
        Name of the MNE standard montage (e.g. ``'colin27_1005'``).

    Returns
    -------
    positions : dict
        Map from the normalized channel name to its position on the unit sphere (a ``(3,)`` array).
    center : numpy.ndarray
        Centre ``o`` of the sphere fitted to the whole template, in the template frame (metres).
    radius : float
        Radius ``rho`` of that sphere (metres). It is not used by the map, it is returned only for inspection.
    """

    # mne is an optional dependency of jade (the "dataset" extra), so it is imported only when needed.
    try :
        import mne
    except ImportError as exc :  # pragma: no cover
        raise ImportError("The electrode positions of the Attention-Channel Map need 'mne'. Install it with 'pip install mne' (or 'pip install jade[dataset]').") from exc

    # Raw positions of the template (metres, not centred at the origin).
    try :
        montage = mne.channels.make_standard_montage(template)
    except ValueError as exc :
        raise ValueError(f"MNE {mne.__version__} has no standard montage named {template!r}. Note that 'colin27_1005' needs mne >= 1.13 (in older versions the same positions are called 'standard_1005').") from exc
    template_positions = montage.get_positions()["ch_pos"]
    channel_names      = list(template_positions.keys())
    raw_positions      = np.stack([template_positions[channel_name] for channel_name in channel_names])

    # Fit the sphere once, to the whole template, and keep only its centre (Eq. 2 and 3).
    center, radius = fit_sphere(raw_positions)
    centred        = raw_positions - center
    unit_positions = centred / np.linalg.norm(centred, axis = 1, keepdims = True)

    # Index the positions by normalized name, so the lookup is case-insensitive.
    positions = {}
    for channel_name, position in zip(channel_names, unit_positions) :
        positions.setdefault(normalize_channel_name(channel_name), position)

    return positions, center, radius


def get_channel_positions(channel_names : Sequence[str], template : str = "colin27_1005", on_missing : str = "raise") -> Tuple[torch.Tensor, torch.Tensor] :
    """
    Convert a list of channel names into positions on the unit sphere.

    Every name is normalized (see :func:`normalize_channel_name`) and looked up in the MNE template.
    The template is centred on the sphere that best fits all its electrodes and every electrode is projected on the unit sphere, so the same name always gets the same position, whatever the dataset (Section 2 of the notes).

    Parameters
    ----------
    channel_names : sequence of str
        Names of the ``C`` channels, in the order of the data.
    template : str, default 'colin27_1005'
        Name of the MNE standard montage. It must be the template of the layers (``config.template``), otherwise the real and the virtual positions live in different frames: prefer :meth:`acm_encoder.get_channel_positions`, which reads it from the config.
    on_missing : str, default 'raise'
        What to do with a channel absent from the template (e.g. EOG, EMG, references, bipolar derivations).
        With ``'raise'`` an error is raised. With ``'mask'`` its position is set to zero and it is marked as absent in the returned mask, which can be passed directly to the layers (so the channel is ignored without removing it from the data).

    Returns
    -------
    positions : torch.Tensor
        Tensor of shape ``(C, 3)`` (``float32``) with the positions on the unit sphere.
    mask : torch.Tensor
        Boolean tensor of shape ``(C,)``, True for every channel found in the template.
    """

    if on_missing not in ON_MISSING_OPTIONS :
        raise ValueError(f"on_missing must be one of {ON_MISSING_OPTIONS}, got {on_missing!r}")
    if isinstance(channel_names, str) :
        raise ValueError("channel_names must be a list of names, not a single string")

    template_positions, _, _ = _load_template(template)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Lookup

    positions = np.zeros((len(channel_names), 3), dtype = np.float32)
    mask      = np.zeros(len(channel_names), dtype = bool)
    missing   = []
    for index, channel_name in enumerate(channel_names) :
        position = template_positions.get(normalize_channel_name(channel_name))
        if position is None :
            missing.append(channel_name)
        else :
            positions[index] = position
            mask[index]      = True

    if len(missing) > 0 and on_missing == "raise" :
        raise ValueError(f"channels not found in the template {template!r}: {missing}. Remove them, or use on_missing = 'mask' to ignore them.")

    return torch.from_numpy(positions), torch.from_numpy(mask)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Positional encoding (real spherical harmonics)

def real_spherical_harmonics(points : torch.Tensor, degree : int) -> torch.Tensor :
    """
    Evaluate the orthonormal real spherical harmonics up to a given degree on points of the unit sphere.

    The angles are never computed explicitly: with ``x + i y = sin(theta) e^(i phi)`` and ``P_l^m(cos theta) = sin(theta)^m Q_l^m(cos theta)``, where ``Q_l^m`` is a polynomial, every harmonic is a polynomial of the Cartesian coordinates.
    This keeps the encoding smooth everywhere (also at the poles, where the azimuth is undefined), which matters when the virtual positions are trained.

    Parameters
    ----------
    points : torch.Tensor
        Tensor of shape ``(..., 3)`` with unit vectors.
    degree : int
        Maximum degree ``L`` (``>= 0``).

    Returns
    -------
    torch.Tensor
        Tensor of shape ``(..., (L + 1)^2)``. The harmonics are ordered by degree ``l`` and then by order ``m = -l, ..., l``.
    """

    x_coordinate, y_coordinate, z_coordinate = points.unbind(-1)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Azimuthal part: Re and Im of (x + i y)^m, i.e. sin(theta)^m cos(m phi) and sin(theta)^m sin(m phi)

    cosine_terms = [torch.ones_like(z_coordinate)]
    sine_terms   = [torch.zeros_like(z_coordinate)]
    for _ in range(1, degree + 1) :
        cosine_terms.append(x_coordinate * cosine_terms[-1] - y_coordinate * sine_terms[-1])
        sine_terms.append(x_coordinate * sine_terms[-1] + y_coordinate * cosine_terms[-2])

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Polar part: the polynomials Q_l^m(z) (associated Legendre functions without the sin(theta)^m factor)

    # polar_terms[(l, m)] = Q_l^m(z). Same three-term recurrence of P_l^m, since the factor sin(theta)^m is common to every term.
    polar_terms = {}
    for order in range(degree + 1) :
        # Q_m^m = (2m - 1)!!
        double_factorial = float(np.prod(np.arange(2 * order - 1, 0, -2))) if order > 0 else 1.0
        polar_terms[(order, order)] = torch.full_like(z_coordinate, double_factorial)

        # Q_{m+1}^m = (2m + 1) z Q_m^m
        if order + 1 <= degree :
            polar_terms[(order + 1, order)] = (2 * order + 1) * z_coordinate * polar_terms[(order, order)]

        # Q_l^m = ((2l - 1) z Q_{l-1}^m - (l + m - 1) Q_{l-2}^m) / (l - m)
        for level in range(order + 2, degree + 1) :
            polar_terms[(level, order)] = ((2 * level - 1) * z_coordinate * polar_terms[(level - 1, order)] - (level + order - 1) * polar_terms[(level - 2, order)]) / (level - order)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Orthonormal real harmonics

    harmonics = []
    for level in range(degree + 1) :
        for order in range(-level, level + 1) :
            absolute_order = abs(order)
            normalization  = math.sqrt((2 * level + 1) / (4 * math.pi) * math.exp(math.lgamma(level - absolute_order + 1) - math.lgamma(level + absolute_order + 1)))

            if order == 0 :
                harmonics.append(normalization * polar_terms[(level, 0)])
            elif order > 0 :
                harmonics.append(math.sqrt(2) * normalization * polar_terms[(level, absolute_order)] * cosine_terms[absolute_order])
            else :
                harmonics.append(math.sqrt(2) * normalization * polar_terms[(level, absolute_order)] * sine_terms[absolute_order])

    return torch.stack(harmonics, dim = -1)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Input normalization helpers

def _prepare_positions_and_mask(channel_positions, channel_mask, n_channels : int, reference : torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor] :
    """
    Bring the positions and the mask of the real electrodes to a batched shape, on the device and with the dtype of ``reference``.

    Parameters
    ----------
    channel_positions : torch.Tensor or array-like
        Positions of shape ``(C, 3)`` (shared by the whole batch) or ``(B, C, 3)`` (one montage per trial).
    channel_mask : torch.Tensor, array-like or None
        Mask of shape ``(C,)`` or ``(B, C)``, True (or 1) for the channels that exist. None means that every channel exists.
    n_channels : int
        Expected number of channels ``C``.
    reference : torch.Tensor
        Tensor that gives the device and the dtype.

    Returns
    -------
    positions : torch.Tensor
        Tensor of shape ``(B', C, 3)``, with ``B'`` equal to 1 or to the batch size.
    mask : torch.Tensor
        Boolean tensor of shape ``(B', C)``.
    """

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Positions

    positions = torch.as_tensor(channel_positions, dtype = reference.dtype, device = reference.device)
    if positions.dim() == 2 : positions = positions.unsqueeze(0)
    if positions.dim() != 3 or positions.shape[-1] != 3 or positions.shape[1] != n_channels :
        raise ValueError(f"channel_positions must have shape ({n_channels}, 3) or (batch, {n_channels}, 3), got {tuple(positions.shape)}")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Mask

    if channel_mask is None :
        mask = torch.ones(positions.shape[:2], dtype = torch.bool, device = reference.device)
    else :
        mask = torch.as_tensor(channel_mask, device = reference.device).bool()
        if mask.dim() == 1 : mask = mask.unsqueeze(0)
        if mask.dim() != 2 or mask.shape[1] != n_channels :
            raise ValueError(f"channel_mask must have shape ({n_channels},) or (batch, {n_channels}), got {tuple(mask.shape)}")

    return positions, mask

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Virtual electrodes

class virtual_electrodes(nn.Module) :
    """
    The positions ``u_q`` of the ``Q`` virtual electrodes on the unit sphere.

    If they are learned, the trained parameters are the unconstrained vectors ``v_q`` and the positions are ``u_q = v_q / ||v_q||`` (Section 2 of the notes); otherwise they are a fixed buffer.
    The module is shared by the encoder and the decoder when they are built with :func:`get_acm_layers`, so the virtual channel ``q`` is at the same place on both sides.

    Parameters
    ----------
    config : acm_config
        The ACM configuration (it gives the names of the virtual electrodes, the template and whether the positions are learned).
    """

    def __init__(self, config : acm_config) :
        super().__init__()

        # Initial positions, from the names (always all found: an unknown name raises an error).
        initial_positions, _ = get_channel_positions(config.virtual_channel_names, template = config.template, on_missing = "raise")

        if config.learn_virtual_positions :
            self.unnormalized_positions = nn.Parameter(initial_positions.clone())
        else :
            self.register_buffer("unnormalized_positions", initial_positions.clone())


    def forward(self) -> torch.Tensor :
        """
        Return the virtual positions, a tensor of shape ``(Q, 3)`` with unit rows.
        """

        return self.unnormalized_positions / self.unnormalized_positions.norm(dim = -1, keepdim = True)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Shared base of the two layers

class _acm_layer(nn.Module) :
    """
    Base class of :class:`acm_encoder` and :class:`acm_decoder`: it holds the config and looks up the real electrodes in the template of the layer.

    The real and the virtual positions must come from the same template, since each template is centred on its own fitted sphere (positions from two templates live in different frames).
    :meth:`get_channel_positions` reads the template from the config, so this cannot go wrong.
    """

    def __init__(self, config : Union[acm_config, dict]) :
        super().__init__()

        self.config = _to_acm_config(config)


    def get_channel_positions(self, channel_names : Sequence[str], on_missing : str = "raise") -> Tuple[torch.Tensor, torch.Tensor] :
        """
        Convert a list of channel names into positions on the unit sphere, using the template of the layer (``config.template``).

        This is the recommended way to obtain the positions passed to :meth:`forward`: it is :func:`get_channel_positions` with the template fixed to the one of the virtual electrodes.

        Parameters
        ----------
        channel_names : sequence of str
            Names of the ``C`` channels, in the order of the data.
        on_missing : str, default 'raise'
            What to do with a channel absent from the template, see :func:`get_channel_positions`.

        Returns
        -------
        positions : torch.Tensor
            Tensor of shape ``(C, 3)`` with the positions on the unit sphere.
        mask : torch.Tensor
            Boolean tensor of shape ``(C,)``, True for every channel found in the template.
        """

        return get_channel_positions(channel_names, template = self.config.template, on_missing = on_missing)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Encoder (real -> virtual)

class acm_encoder(_acm_layer) :
    """
    Encoder of the Attention-Channel Map: it maps a trial from the real montage to the virtual electrodes (Section 3 of the notes).

    For every head ``h``, virtual electrode ``q`` and real electrode ``c`` the logit is

    .. math::

        s^{(h)}_{qc} = \\kappa^{(h)}_q \\langle u_q, p_c \\rangle + \\frac{1}{\\sqrt{d}} \\langle W^{(h)}_Q \\varphi(u_q), W^{(h)}_K \\varphi(p_c) \\rangle

    (the second term only if ``use_learned_score = True``).
    A masked softmax over the real electrodes, with the extra null logit ``b^{(h)}_q`` (if ``use_null_logit = True``), gives the map ``A^{(h)}`` and the missing coverage ``gamma^{(h)} = 1 - sum_c A^{(h)}_{qc}``.
    The output is ``Y^{(h)} = A^{(h)} X``, i.e. the same mixing at every time sample.

    Trained parameters: the log-concentrations ``eta = log(kappa)`` (one per head and virtual electrode), the null logits ``b`` (same shape), ``W_Q`` and ``W_K`` (one pair per head, only with the learned score), and the virtual positions (only if ``learn_virtual_positions = True``).

    Parameters
    ----------
    config : acm_config or dict
        The ACM configuration.
    virtual_positions : virtual_electrodes, optional
        The module that holds the virtual positions. If None a new one is created. Pass the one of a decoder to share them (see :func:`get_acm_layers`).
    """

    def __init__(self, config : Union[acm_config, dict], virtual_positions : Optional[virtual_electrodes] = None) :
        super().__init__(config)
        n_heads     = self.config.n_heads
        n_virtual   = self.config.n_virtual_channels

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Virtual electrodes

        self.virtual_positions = virtual_positions if virtual_positions is not None else virtual_electrodes(self.config)

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Geometric kernel (one concentration per head and virtual electrode, trained through its logarithm)

        initial_concentration   = torch.tensor(self.config.initial_concentrations())
        self.log_concentration  = nn.Parameter(initial_concentration.log()[:, None].repeat(1, n_virtual))

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Null logit (coverage)

        if self.config.use_null_logit :
            initial_null_logit = torch.tensor(self.config.initial_null_logits())
            self.null_logit    = nn.Parameter(initial_null_logit[:, None].repeat(1, n_virtual))
        else :
            self.null_logit = None

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Learned score (Section 3.5)

        if self.config.use_learned_score :
            encoding_dimension  = self.config.positional_encoding_dimension
            attention_dimension = self.config.attention_dimension

            # W_Q starts at zero, so the learned term is zero at initialization and training starts from the geometric kernel.
            # W_K is random, so the gradient of W_Q is not zero.
            self.query_weight = nn.Parameter(torch.zeros(n_heads, attention_dimension, encoding_dimension))
            self.key_weight   = nn.Parameter(torch.randn(n_heads, attention_dimension, encoding_dimension) / math.sqrt(encoding_dimension))
        else :
            self.query_weight = None
            self.key_weight   = None

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Map computation

    def compute_logits(self, channel_positions : torch.Tensor) -> torch.Tensor :
        """
        Compute the logits ``S`` (geometric kernel plus, optionally, the learned score). Neither the mask nor the null logit is applied here.

        Parameters
        ----------
        channel_positions : torch.Tensor
            Positions of the real electrodes, shape ``(B', C, 3)``.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(B', H, Q, C)``.
        """

        virtual_positions = self.virtual_positions()

        # Geometric kernel: S_geo = diag(kappa) U P^T, i.e. the cosines between virtual and real positions, scaled row-wise.
        cosines = torch.einsum("qk, bck -> bqc", virtual_positions, channel_positions)
        logits  = self.log_concentration.exp()[None, :, :, None] * cosines[:, None, :, :]

        # Learned score: S_lrn = Q_v K_pos^T / sqrt(d), with Q_v = Phi(U) W_Q^T and K_pos = Phi(P) W_K^T (one pair of matrices per head).
        if self.config.use_learned_score :
            degree         = self.config.spherical_harmonics_degree
            virtual_queries = torch.einsum("hdf, qf -> hqd", self.query_weight, real_spherical_harmonics(virtual_positions, degree))
            channel_keys    = torch.einsum("hdf, bcf -> bhcd", self.key_weight, real_spherical_harmonics(channel_positions, degree))
            logits          = logits + torch.einsum("hqd, bhcd -> bhqc", virtual_queries, channel_keys) / math.sqrt(self.config.attention_dimension)

        return logits


    def compute_map(self, channel_positions, channel_mask = None) -> Tuple[torch.Tensor, torch.Tensor] :
        """
        Compute the encoder map ``A`` and the missing coverage ``gamma`` for a montage (Eq. 8 of the notes).

        The map depends only on the positions, so it can be computed once per montage and inspected (e.g. to check its conditioning).

        Parameters
        ----------
        channel_positions : torch.Tensor or array-like
            Positions of the real electrodes on the unit sphere, shape ``(C, 3)`` or ``(B, C, 3)`` (see :meth:`get_channel_positions`, which uses the template of the layer).
        channel_mask : torch.Tensor, array-like or None, optional
            Mask of shape ``(C,)`` or ``(B, C)``, True for the channels that exist. None (the default) means that every channel exists.

        Returns
        -------
        encoder_map : torch.Tensor
            The map ``A``, shape ``(B', H, Q, C)``, with ``B'`` equal to 1 if the positions and the mask are shared by the batch.
            Its entries are non-negative, zero on the absent channels, and every row sums to ``1 - gamma``.
        coverage_gap : torch.Tensor
            The missing coverage ``gamma``, shape ``(B', H, Q)``. It is zero if ``use_null_logit = False``.

        Notes
        -----
        Without the null logit a trial whose channels are all absent gives NaN (the softmax has no finite input).
        """

        reference        = self.log_concentration
        n_channels       = torch.as_tensor(channel_positions).shape[-2]
        positions, mask  = _prepare_positions_and_mask(channel_positions, channel_mask, n_channels, reference)

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Logits, mask and null logit

        # The mask sets the logits of the absent channels to -inf (log 0), so they get zero weight.
        logits = self.compute_logits(positions)
        logits = logits.masked_fill(~mask[:, None, None, :], float("-inf"))

        # The null logit is an extra key whose value is zero: it is appended as an extra column, [S | b].
        if self.null_logit is not None :
            null_column = self.null_logit[None, :, :, None].expand(logits.shape[0], -1, -1, 1)
            logits      = torch.cat([logits, null_column], dim = -1)

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Row softmax

        weights = torch.softmax(logits, dim = -1)
        if self.null_logit is not None :
            encoder_map, coverage_gap = weights[..., :n_channels], weights[..., n_channels]
        else :
            encoder_map, coverage_gap = weights, torch.zeros(weights.shape[:-1], dtype = weights.dtype, device = weights.device)

        return encoder_map, coverage_gap

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Forward

    def forward(self, x : torch.Tensor, channel_positions, channel_mask = None, return_map : bool = False) :
        """
        Map a batch of trials from the real montage to the virtual electrodes.

        Parameters
        ----------
        x : torch.Tensor
            The EEG trials, shape ``(B, C, T)`` or ``(B, 1, C, T)`` (the usual jade input). Padded channels can contain anything: they get zero weight.
        channel_positions : torch.Tensor or array-like
            Positions of the real electrodes, shape ``(C, 3)`` (shared by the batch) or ``(B, C, 3)``.
        channel_mask : torch.Tensor, array-like or None, optional
            Mask of shape ``(C,)`` or ``(B, C)``, True for the channels that exist. None (the default) means that every channel exists.
        return_map : bool, default False
            If True return also the map ``A`` and the missing coverage ``gamma`` (see :meth:`compute_map`). The map is needed by the tied decoder.

        Returns
        -------
        torch.Tensor or tuple
            The virtual signal ``Y``, shape ``(B, H, Q, T)`` (the heads are the depth axis, so it can be fed to a model with ``depth_first_layer = H``).
            If ``return_map = True``, the tuple ``(Y, A, gamma)``.
        """

        # Accept the jade input shape (B, 1, C, T).
        if x.dim() == 4 :
            if x.shape[1] != 1 : raise ValueError(f"a 4D input must have depth 1, i.e. shape (B, 1, C, T), got {tuple(x.shape)}")
            x = x[:, 0]
        if x.dim() != 3 :
            raise ValueError(f"x must have shape (B, C, T) or (B, 1, C, T), got {tuple(x.shape)}")

        # Y^(h) = A^(h) X, the same mixing at every time sample.
        encoder_map, coverage_gap = self.compute_map(channel_positions, channel_mask)
        if encoder_map.shape[0] not in (1, x.shape[0]) :
            raise ValueError(f"the positions/mask describe {encoder_map.shape[0]} trials but x has {x.shape[0]}")
        y = torch.einsum("bhqc, bct -> bhqt", encoder_map.to(x.dtype), x)

        if return_map : return y, encoder_map, coverage_gap
        return y

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Decoder (virtual -> real)

class acm_decoder(_acm_layer) :
    """
    Decoder of the Attention-Channel Map: it maps the output of the model from the virtual electrodes back to the real montage (Section 4 of the notes).

    Two types, selected by ``decoder_type``:

    * ``'separate'`` (Section 4.1). The same construction of the encoder with the roles swapped: the real electrodes are the queries and the virtual ones the keys, ``B^{(h)}_{cq} = softmax_q(kappa'^{(h)} <p_c, u_q>)``, with one trainable concentration per head and no null logit (every virtual electrode always exists).
      The output is the average over the heads, ``X_hat = (1 / H) sum_h B^{(h)} Y_hat^{(h)}``.
      It depends only on the positions, so it can also decode a sample generated from the prior.
    * ``'tied'`` (Section 4.2). The pseudo-inverse of the stacked encoder map, ``X_hat = A~^+ Y_hat~``, computed with :func:`torch.linalg.lstsq`.
      It has no parameters but it needs the encoder map of the same montage (``encoder_map`` argument of :meth:`forward`), and the stacked map must have full column rank (monitor it with :func:`tied_map_condition_number`).

    Parameters
    ----------
    config : acm_config or dict
        The ACM configuration.
    virtual_positions : virtual_electrodes, optional
        The module that holds the virtual positions. If None a new one is created. Pass the one of the encoder to share them (see :func:`get_acm_layers`).
    """

    def __init__(self, config : Union[acm_config, dict], virtual_positions : Optional[virtual_electrodes] = None) :
        super().__init__(config)

        if self.config.decoder_type == "separate" :
            # The tied decoder never reads the virtual positions, so the module is created only for the separate one.
            self.virtual_positions = virtual_positions if virtual_positions is not None else virtual_electrodes(self.config)

            # One concentration per head, trained through its logarithm.
            initial_concentration  = torch.tensor(self.config.decoder_initial_concentrations())
            self.log_concentration = nn.Parameter(initial_concentration.log())
        else :
            self.virtual_positions = None
            self.log_concentration = None

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Map computation

    def compute_map(self, channel_positions) -> torch.Tensor :
        """
        Compute the map ``B`` of the separate decoder (Eq. 12 of the notes).

        Parameters
        ----------
        channel_positions : torch.Tensor or array-like
            Positions of the real electrodes, shape ``(C, 3)`` or ``(B, C, 3)``.

        Returns
        -------
        torch.Tensor
            The map ``B``, shape ``(B', H, C, Q)``. Every row sums to one.
        """

        if self.config.decoder_type != "separate" :
            raise RuntimeError("compute_map is defined only for the separate decoder: the tied decoder uses the pseudo-inverse of the encoder map")

        n_channels   = torch.as_tensor(channel_positions).shape[-2]
        positions, _ = _prepare_positions_and_mask(channel_positions, None, n_channels, self.log_concentration)

        # Logits kappa'^(h) <p_c, u_q>, softmax over the virtual electrodes.
        cosines = torch.einsum("bck, qk -> bcq", positions, self.virtual_positions())
        logits  = self.log_concentration.exp()[None, :, None, None] * cosines[:, None, :, :]

        return torch.softmax(logits, dim = -1)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Forward

    def forward(self, y_hat : torch.Tensor, channel_positions, channel_mask = None, encoder_map : Optional[torch.Tensor] = None) -> torch.Tensor :
        """
        Map a batch of virtual signals back to the real montage.

        Parameters
        ----------
        y_hat : torch.Tensor
            The virtual signals (e.g. the reconstruction of the model), shape ``(B, H, Q, T)``.
        channel_positions : torch.Tensor or array-like
            Positions of the real electrodes, shape ``(C, 3)`` or ``(B, C, 3)``.
        channel_mask : torch.Tensor, array-like or None, optional
            Mask of shape ``(C,)`` or ``(B, C)``, True for the channels that exist. The output is zero on the absent channels. None (the default) means that every channel exists.
        encoder_map : torch.Tensor, optional
            The encoder map ``A`` of the same montage, shape ``(B', H, Q, C)`` (returned by :meth:`acm_encoder.forward` with ``return_map = True``). Required by the tied decoder, ignored by the separate one.

        Returns
        -------
        torch.Tensor
            The signals on the real montage, shape ``(B, 1, C, T)`` (the usual jade shape, so it can be compared directly with the input).
        """

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Input checks

        n_heads, n_virtual = self.config.n_heads, self.config.n_virtual_channels
        if y_hat.dim() != 4 or y_hat.shape[1] != n_heads or y_hat.shape[2] != n_virtual :
            raise ValueError(f"y_hat must have shape (B, H, Q, T) = (B, {n_heads}, {n_virtual}, T), got {tuple(y_hat.shape)}")

        n_channels      = torch.as_tensor(channel_positions).shape[-2]
        positions, mask = _prepare_positions_and_mask(channel_positions, channel_mask, n_channels, y_hat)

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Decoding

        if self.config.decoder_type == "separate" :
            # X_hat = (1 / H) sum_h B^(h) Y_hat^(h)
            decoder_map = self.compute_map(positions).to(y_hat.dtype)
            x_hat       = torch.einsum("bhcq, bhqt -> bct", decoder_map, y_hat) / n_heads
        else :
            if encoder_map is None :
                raise ValueError("the tied decoder needs the encoder map of the same montage (pass encoder_map, see acm_encoder.forward with return_map = True)")
            x_hat = _tied_decoding(y_hat, encoder_map.to(y_hat.dtype), mask)

        # The absent channels are not reconstructed.
        x_hat = x_hat * mask[:, :, None].to(x_hat.dtype)

        return x_hat.unsqueeze(1)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Tied decoder helpers (pseudo-inverse of the encoder map)

def _augmented_tied_map(encoder_map : torch.Tensor, mask : torch.Tensor) -> torch.Tensor :
    """
    Stack the heads of the encoder map and append one identity row for every absent channel.

    The column of an absent channel is zero in ``A``, so ``A~`` alone would be rank deficient on a padded montage.
    The extra rows ``diag(1 - M)``, with a zero target, make the system full rank without changing the solution on the existing channels, and set the absent channels to zero.
    This keeps the least-squares solver on the fast full-rank path (the only one available on GPU).

    Parameters
    ----------
    encoder_map : torch.Tensor
        The encoder map, shape ``(B', H, Q, C)``.
    mask : torch.Tensor
        Boolean mask, shape ``(B'', C)``.

    Returns
    -------
    torch.Tensor
        The augmented matrix, shape ``(max(B', B''), H Q + C, C)``.
    """

    n_batch    = max(encoder_map.shape[0], mask.shape[0])
    n_channels = encoder_map.shape[-1]

    stacked_map   = encoder_map.reshape(encoder_map.shape[0], -1, n_channels).expand(n_batch, -1, -1)
    absent_rows   = torch.diag_embed((~mask).to(encoder_map.dtype)).expand(n_batch, -1, -1)

    return torch.cat([stacked_map, absent_rows], dim = 1)


def _tied_decoding(y_hat : torch.Tensor, encoder_map : torch.Tensor, mask : torch.Tensor) -> torch.Tensor :
    """
    Decode with the pseudo-inverse of the stacked encoder map, ``X_hat = A~^+ Y_hat~`` (Eq. 13 of the notes).

    Parameters
    ----------
    y_hat : torch.Tensor
        The virtual signals, shape ``(B, H, Q, T)``.
    encoder_map : torch.Tensor
        The encoder map, shape ``(B', H, Q, C)``.
    mask : torch.Tensor
        Boolean mask, shape ``(B'', C)``.

    Returns
    -------
    torch.Tensor
        The decoded signals, shape ``(B, C, T)``.
    """

    n_batch, n_heads, n_virtual, n_times = y_hat.shape
    n_channels = encoder_map.shape[-1]

    augmented_map = _augmented_tied_map(encoder_map, mask).expand(n_batch, -1, -1)

    # Target: the stacked heads, followed by a zero row for every (possibly) absent channel.
    stacked_target   = y_hat.reshape(n_batch, n_heads * n_virtual, n_times)
    augmented_target = torch.cat([stacked_target, stacked_target.new_zeros(n_batch, n_channels, n_times)], dim = 1)

    return torch.linalg.lstsq(augmented_map, augmented_target).solution


def tied_map_condition_number(encoder_map : torch.Tensor, channel_mask = None) -> torch.Tensor :
    """
    Condition number of the stacked encoder map used by the tied decoder (only on the existing channels).

    A large value means that the columns of ``A~`` are almost dependent (the map is too smooth, Section 5 of the notes), so the tied decoder amplifies the errors of the model.

    Parameters
    ----------
    encoder_map : torch.Tensor
        The encoder map, shape ``(B', H, Q, C)``.
    channel_mask : torch.Tensor, array-like or None, optional
        Mask of shape ``(C,)`` or ``(B, C)``. None means that every channel exists.

    Returns
    -------
    torch.Tensor
        The (2-norm) condition number, one value per trial, shape ``(max(B', B),)``.
    """

    n_channels = encoder_map.shape[-1]
    if channel_mask is None :
        mask = torch.ones(1, n_channels, dtype = torch.bool, device = encoder_map.device)
    else :
        mask = torch.as_tensor(channel_mask, device = encoder_map.device).bool()
        if mask.dim() == 1 : mask = mask.unsqueeze(0)

    # The identity rows of the absent channels have singular value 1, so they could hide a bad conditioning of the real part: the absent columns are removed by computing the singular values of the existing ones only.
    condition_numbers = []
    stacked_map = encoder_map.reshape(encoder_map.shape[0], -1, n_channels)
    for index in range(max(stacked_map.shape[0], mask.shape[0])) :
        trial_map  = stacked_map[min(index, stacked_map.shape[0] - 1)]
        trial_mask = mask[min(index, mask.shape[0] - 1)]
        condition_numbers.append(torch.linalg.cond(trial_map[:, trial_mask]))

    return torch.stack(condition_numbers)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Factory

def _to_acm_config(config) -> acm_config :
    """
    Return an :class:`~jade.config.model.acm_cfg.acm_config` from a config or a dict.
    """

    if isinstance(config, acm_config) : return config
    if isinstance(config, dict) : return acm_config.from_dict(config)
    raise TypeError(f"expected an acm_config or a dict, got {type(config)}")


def get_acm_layers(config : Union[acm_config, dict]) -> Tuple[acm_encoder, acm_decoder] :
    """
    Build the encoder and the decoder of the Attention-Channel Map from a single config.

    The two layers share the same :class:`virtual_electrodes` module, so the virtual channel ``q`` is at the same place on both sides, also when the virtual positions are trained.

    Parameters
    ----------
    config : acm_config or dict
        The ACM configuration.

    Returns
    -------
    encoder : acm_encoder
        The real -> virtual map.
    decoder : acm_decoder
        The virtual -> real map.

    Examples
    --------
    >>> from jade.config.model import acm_config
    >>> from jade.model.acm import get_acm_layers
    >>> encoder, decoder = get_acm_layers(acm_config(n_heads = 2))
    >>> positions, mask = encoder.get_channel_positions(["Fz", "C3", "Cz", "C4", "Pz"])
    >>> y = encoder(x, positions, mask)               # (B, 2, 32, T)
    >>> x_hat = decoder(model(y), positions, mask)    # (B, 1, 5, T)
    """

    config  = _to_acm_config(config)
    encoder = acm_encoder(config)
    decoder = acm_decoder(config, virtual_positions = encoder.virtual_positions)

    return encoder, decoder
