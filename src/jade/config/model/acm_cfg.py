"""
Attention-Channel Map (ACM) configuration.

:class:`~jade.config.model.acm_cfg.acm_config` describes every hyper-parameter of the two layers of :mod:`jade.model.acm`:

* :class:`~jade.model.acm.acm_encoder`, the map from the real montage to the virtual electrodes (``X -> Y = A X``, Section 3 of the channel map notes);
* :class:`~jade.model.acm.acm_decoder`, the map from the virtual electrodes back to the real montage (``Y_hat -> X_hat = B Y_hat``, Section 4).

A single config describes both layers, since they must agree on the virtual electrodes and on the number of heads.
Build both of them at once with :func:`~jade.model.acm.get_acm_layers`.

The config is torch-free and mne-free (like the rest of :mod:`jade.config`): the virtual electrodes are stored by name, and they are converted into positions on the unit sphere only when the layers are built.

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

from __future__ import annotations

# Full module imports
import math

# Specific imports

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

# Internal imports
from jade.config.model.generic import model_config

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Module constants

# Names accepted for this config.
ALLOWED_NAMES = ("acm", "attention_channel_map")

# How the decoder maps the virtual electrodes back to the real ones.
# - 'separate': its own position-based kernel, with one trainable concentration per head (Section 4.1 of the notes).
# - 'tied'    : the pseudo-inverse of the (stacked) encoder map, no parameters (Section 4.2).
DECODER_TYPES = ("separate", "tied")

# Standard 32-channel 10-20 layout (the BioSemi 32 montage), used as the default set of virtual electrodes.
# It keeps the virtual space (and the latent spaces of the model that follows) small; the 64-channel layout below is the natural next step.
# Every name is part of the MNE colin27_1005 template.
VIRTUAL_CHANNEL_NAMES_32 = (
    "Fp1", "AF3", "F7",  "F3",  "FC1", "FC5", "T7",  "C3",
    "CP1", "CP5", "P7",  "P3",  "Pz",  "PO3", "O1",  "Oz",
    "O2",  "PO4", "P4",  "P8",  "CP6", "CP2", "C4",  "T8",
    "FC6", "FC2", "F4",  "F8",  "AF4", "Fp2", "Fz",  "Cz",
)

# Standard 64-channel 10-10 layout (the BioSemi 64 montage).
# Every name is part of the MNE colin27_1005 template.
VIRTUAL_CHANNEL_NAMES_64 = (
    "Fp1", "AF7", "AF3", "F1",  "F3",  "F5",  "F7",  "FT7",
    "FC5", "FC3", "FC1", "C1",  "C3",  "C5",  "T7",  "TP7",
    "CP5", "CP3", "CP1", "P1",  "P3",  "P5",  "P7",  "P9",
    "PO7", "PO3", "O1",  "Iz",  "Oz",  "POz", "Pz",  "CPz",
    "Fpz", "Fp2", "AF8", "AF4", "AFz", "Fz",  "F2",  "F4",
    "F6",  "F8",  "FT8", "FC6", "FC4", "FC2", "FCz", "Cz",
    "C2",  "C4",  "C6",  "T8",  "TP8", "CP6", "CP4", "CP2",
    "P2",  "P4",  "P6",  "P8",  "P10", "PO8", "PO4", "O2",
)

# Default set of virtual electrodes.
DEFAULT_VIRTUAL_CHANNEL_NAMES = VIRTUAL_CHANNEL_NAMES_32

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Helper functions

def _is_int(value) -> bool :
    """
    Return True only for a genuine integer (``bool`` is excluded, since it subclasses ``int``).
    """

    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool :
    """
    Return True for a genuine ``int``/``float`` (``bool`` excluded).
    """

    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_positive_int(value, field_name : str) -> None :
    """
    Raize ``ValueError`` if ``value`` is not a positive integer.
    """

    if not _is_int(value) or value <= 0 :
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}")


def _check_bool(value, field_name : str) -> None :
    """
    Raize ``ValueError`` if ``value`` is not a genuine ``bool``.
    """

    if not isinstance(value, bool) :
        raise ValueError(f"{field_name} must be a bool, got {value!r}")


def _coerce_per_head(value, field_name : str, n_heads : int, positive : bool) :
    """
    Validate (and normalize) a value that can be given either once for all the heads or once per head.

    Parameters
    ----------
    value : float or list of float
        A single number (shared by every head) or a list with one number per head.
    field_name : str
        Name of the field, used in the error messages.
    n_heads : int
        Number of heads.
    positive : bool
        If True every value must be strictly positive.

    Returns
    -------
    float or list of float
        A float, or a list of ``n_heads`` floats. A tuple (e.g. coming from python code) is turned into a list, so the value survives a TOML/JSON round-trip unchanged.
    """

    # A single number, shared by every head.
    if _is_number(value) :
        if positive and value <= 0 :
            raise ValueError(f"{field_name} must be > 0, got {value!r}")
        return float(value)

    # One number per head.
    if isinstance(value, (list, tuple)) :
        if len(value) != n_heads :
            raise ValueError(f"{field_name} must be a number or a list of n_heads = {n_heads} numbers, got {len(value)} values")
        for element in value :
            if not _is_number(element) or (positive and element <= 0) :
                raise ValueError(f"{field_name} must contain {'positive ' if positive else ''}numbers, got {value!r}")
        return [float(element) for element in value]

    raise ValueError(f"{field_name} must be a number or a list of numbers, got {value!r}")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# ACM config class

@dataclass
class acm_config(model_config) :
    """
    Configuration shared by :class:`~jade.model.acm.acm_encoder` and :class:`~jade.model.acm.acm_decoder`.

    The notation follows the channel map notes: ``C`` real channels, ``Q`` virtual electrodes, ``H`` heads.

    Parameters
    ----------
    name : str, default 'acm'
        Discriminator of the config. One of ``ALLOWED_NAMES``.
    virtual_channel_names : list of str, default the 32 channels of ``VIRTUAL_CHANNEL_NAMES_32``
        Names of the ``Q`` virtual electrodes. Each name must exist in ``template``; their positions are the initial values of the virtual positions ``u_q``.
        ``VIRTUAL_CHANNEL_NAMES_64`` (the 64 channels of the 10-10 system) is available as a denser alternative.
    learn_virtual_positions : bool, default False
        If True the virtual positions are trained, through the unconstrained parametrisation ``u_q = v_q / ||v_q||`` (Section 2).
        Note that the decoder shares the virtual positions of the encoder only if the two layers are built with :func:`~jade.model.acm.get_acm_layers`.
    template : str, default 'colin27_1005'
        Name of the MNE standard montage used to look up the electrode positions (any montage of :func:`mne.channels.get_builtin_montages` works; ``'colin27_1005'`` needs ``mne >= 1.13``).
        The real electrodes must be looked up in the same template (use :meth:`~jade.model.acm.acm_encoder.get_channel_positions`, which reads it from this field).
    n_heads : int, default 1
        Number of heads ``H`` (Section 3.4). The output of the encoder has depth ``H``, so the model that follows must have ``depth_first_layer = H``.
    initial_kernel_width_deg : float or list of float, default 20.0
        Initial width ``sigma`` of the encoder kernel, in degrees, i.e. the initial concentration is ``kappa = 1 / sigma^2`` (``sigma`` in radians, Proposition 1).
        The default is about the distance between two neighbouring electrodes of the 10-10 system (``kappa ~ 8``).
        A single value is used for every head (unless ``kernel_width_range_deg`` is set); a list gives one value per head.
        Within a head every virtual electrode starts from the same value.
    kernel_width_range_deg : list of float, optional
        Pair ``[sigma_min, sigma_max]``, in degrees. If given, the initial widths of the heads are spaced geometrically from ``sigma_min`` to ``sigma_max``, so each head starts at a different spatial scale (with a single head, the geometric mean is used).
        It cannot be combined with a list in ``initial_kernel_width_deg``.
    use_null_logit : bool, default True
        If True add the null logit ``b_q`` (Section 3.2), so the rows of ``A`` sum to ``1 - gamma_q`` and a virtual electrode far from every real one goes to zero.
        If False the rows of ``A`` sum to one (plain masked softmax).
    coverage_angle_deg : float or list of float, default 45.0
        Initial coverage radius ``theta_c``, in degrees (one value, or one per head). The null logit starts at ``b = kappa cos(theta_c)``, i.e. equal to the logit of a real electrode at distance ``theta_c``.
        A virtual electrode whose only nearby real electrode is ``theta_c`` away starts with ``gamma ~ 0.5``; a closer one keeps most of its weight, a farther one goes to zero.
        Since ``b`` is tied to ``kappa``, the meaning of the default does not change with the kernel width. Ignored if ``use_null_logit = False``.
    use_learned_score : bool, default False
        If True add the learned term of Section 3.5 to the geometric logits, ``<W_Q phi(u_q), W_K phi(p_c)> / sqrt(d)``, where ``phi`` are the real spherical harmonics.
        Each head has its own ``W_Q`` and ``W_K``. ``W_Q`` starts at zero, so training starts exactly from the geometric kernel.
    spherical_harmonics_degree : int, default 4
        Maximum degree ``L`` of the spherical harmonics, so the positional encoding has ``d_phi = (L + 1)^2`` elements. Used only if ``use_learned_score = True``.
    attention_dimension : int, default 16
        Dimension ``d`` of the attention space of the learned score. Used only if ``use_learned_score = True``.
    decoder_type : str, default 'separate'
        Type of decoder. One of ``DECODER_TYPES``.
    decoder_initial_kernel_width_deg : float or list of float, optional
        Initial width (degrees) of the kernel of the separate decoder, one value or one per head, i.e. ``kappa' = 1 / sigma'^2``.
        If None (the default) each head of the decoder starts with the width of the corresponding head of the encoder. Ignored if ``decoder_type = 'tied'``.
    """

    name                             : str = "acm"

    # Virtual electrodes
    virtual_channel_names            : List[str] = DEFAULT_VIRTUAL_CHANNEL_NAMES
    learn_virtual_positions          : bool = False
    template                         : str = "colin27_1005"

    # Encoder (geometric kernel, heads and null logit). Every initial value is given as an angle, see the docstring.
    n_heads                          : int = 1
    initial_kernel_width_deg         : Union[float, List[float]] = 20.0
    kernel_width_range_deg           : Optional[List[float]] = None
    use_null_logit                   : bool = True
    coverage_angle_deg               : Union[float, List[float]] = 45.0

    # Encoder (learned score)
    use_learned_score                : bool = False
    spherical_harmonics_degree       : int = 4
    attention_dimension              : int = 16

    # Decoder
    decoder_type                     : str = "separate"
    decoder_initial_kernel_width_deg : Optional[Union[float, List[float]]] = None

    def __post_init__(self) -> None :
        """
        Validate (and normalize) every ACM parameter.
        """

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Discriminator and string options

        self.name = str(self.name).lower()
        if self.name not in ALLOWED_NAMES :
            raise ValueError(f"name must be one of {ALLOWED_NAMES}, got {self.name!r}")

        self.decoder_type = str(self.decoder_type).lower()
        if self.decoder_type not in DECODER_TYPES :
            raise ValueError(f"decoder_type must be one of {DECODER_TYPES}, got {self.decoder_type!r}")

        if not isinstance(self.template, str) or len(self.template) == 0 :
            raise ValueError(f"template must be a non-empty string, got {self.template!r}")

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Virtual electrodes

        # Normalize to a list (a tuple coming from python code, or the default, becomes a list, which is what a TOML/JSON round-trip gives back).
        if isinstance(self.virtual_channel_names, str) or not isinstance(self.virtual_channel_names, (list, tuple)) :
            raise ValueError(f"virtual_channel_names must be a list of strings, got {self.virtual_channel_names!r}")
        self.virtual_channel_names = list(self.virtual_channel_names)
        if len(self.virtual_channel_names) == 0 :
            raise ValueError("virtual_channel_names cannot be empty")
        for channel_name in self.virtual_channel_names :
            if not isinstance(channel_name, str) or len(channel_name) == 0 :
                raise ValueError(f"virtual_channel_names must contain non-empty strings, got {channel_name!r}")

        # Two virtual electrodes with the same name would sit at the same position (case-insensitive, as the template lookup).
        lowered_names = [channel_name.lower() for channel_name in self.virtual_channel_names]
        if len(set(lowered_names)) != len(lowered_names) :
            raise ValueError("virtual_channel_names contains duplicated names (the comparison is case-insensitive)")

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Flags and sizes

        _check_bool(self.learn_virtual_positions, "learn_virtual_positions")
        _check_bool(self.use_null_logit, "use_null_logit")
        _check_bool(self.use_learned_score, "use_learned_score")

        _check_positive_int(self.n_heads, "n_heads")
        _check_positive_int(self.attention_dimension, "attention_dimension")

        # The degree 0 is allowed (constant encoding), even if it makes the learned score useless.
        if not _is_int(self.spherical_harmonics_degree) or self.spherical_harmonics_degree < 0 :
            raise ValueError(f"spherical_harmonics_degree must be an integer >= 0, got {self.spherical_harmonics_degree!r}")

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Initial values (angles in degrees, one per model or one per head)

        self.initial_kernel_width_deg = _coerce_per_head(self.initial_kernel_width_deg, "initial_kernel_width_deg", self.n_heads, positive = True)
        self.coverage_angle_deg       = _coerce_per_head(self.coverage_angle_deg, "coverage_angle_deg", self.n_heads, positive = True)
        if self.decoder_initial_kernel_width_deg is not None :
            self.decoder_initial_kernel_width_deg = _coerce_per_head(self.decoder_initial_kernel_width_deg, "decoder_initial_kernel_width_deg", self.n_heads, positive = True)

        # The coverage radius is an angle on the sphere: beyond 180 degrees it has no meaning.
        for coverage_angle in self.per_head("coverage_angle_deg") :
            if coverage_angle > 180 :
                raise ValueError(f"coverage_angle_deg must be in (0, 180], got {self.coverage_angle_deg!r}")

        # Geometric spread of the widths over the heads.
        if self.kernel_width_range_deg is not None :
            if not isinstance(self.kernel_width_range_deg, (list, tuple)) or len(self.kernel_width_range_deg) != 2 :
                raise ValueError(f"kernel_width_range_deg must be a pair [sigma_min, sigma_max], got {self.kernel_width_range_deg!r}")
            self.kernel_width_range_deg = [float(_coerce_per_head(element, "kernel_width_range_deg", 1, positive = True)) for element in self.kernel_width_range_deg]
            if self.kernel_width_range_deg[0] > self.kernel_width_range_deg[1] :
                raise ValueError(f"kernel_width_range_deg must be [sigma_min, sigma_max] with sigma_min <= sigma_max, got {self.kernel_width_range_deg!r}")
            if isinstance(self.initial_kernel_width_deg, list) :
                raise ValueError("kernel_width_range_deg cannot be combined with a list of widths in initial_kernel_width_deg: give one or the other")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Derived quantities

    @property
    def n_virtual_channels(self) -> int :
        """
        Number ``Q`` of virtual electrodes.
        """

        return len(self.virtual_channel_names)


    @property
    def positional_encoding_dimension(self) -> int :
        """
        Size ``d_phi = (L + 1)^2`` of the spherical harmonics encoding used by the learned score.
        """

        return (self.spherical_harmonics_degree + 1) ** 2


    def per_head(self, field_name : str) -> Tuple[float, ...] :
        """
        Return the value of a per-head field expanded to one value per head.

        Parameters
        ----------
        field_name : str
            One of ``'initial_kernel_width_deg'``, ``'coverage_angle_deg'``, ``'decoder_initial_kernel_width_deg'``.

        Returns
        -------
        tuple of float
            ``n_heads`` values.
        """

        value = getattr(self, field_name)
        if isinstance(value, list) : return tuple(value)
        return tuple([value] * self.n_heads)


    def initial_kernel_widths(self) -> Tuple[float, ...] :
        """
        Initial kernel width of every head of the encoder, in degrees (``kernel_width_range_deg`` already applied).

        Returns
        -------
        tuple of float
            ``n_heads`` widths.
        """

        if self.kernel_width_range_deg is None : return self.per_head("initial_kernel_width_deg")

        # Geometric spacing from sigma_min to sigma_max (the geometric mean with a single head).
        log_min, log_max = math.log(self.kernel_width_range_deg[0]), math.log(self.kernel_width_range_deg[1])
        if self.n_heads == 1 : return (math.exp(0.5 * (log_min + log_max)),)
        return tuple(math.exp(log_min + (log_max - log_min) * head / (self.n_heads - 1)) for head in range(self.n_heads))


    def initial_concentrations(self) -> Tuple[float, ...] :
        """
        Initial concentration ``kappa = 1 / sigma^2`` (``sigma`` in radians) of every head of the encoder.
        """

        return tuple(1.0 / math.radians(width) ** 2 for width in self.initial_kernel_widths())


    def initial_null_logits(self) -> Tuple[float, ...] :
        """
        Initial null logit ``b = kappa cos(theta_c)`` of every head of the encoder.
        """

        return tuple(concentration * math.cos(math.radians(coverage_angle)) for concentration, coverage_angle in zip(self.initial_concentrations(), self.per_head("coverage_angle_deg")))


    def decoder_initial_concentrations(self) -> Tuple[float, ...] :
        """
        Initial concentration ``kappa'`` of every head of the separate decoder (the widths of the encoder heads if ``decoder_initial_kernel_width_deg`` is None).
        """

        widths = self.initial_kernel_widths() if self.decoder_initial_kernel_width_deg is None else self.per_head("decoder_initial_kernel_width_deg")
        return tuple(1.0 / math.radians(width) ** 2 for width in widths)
