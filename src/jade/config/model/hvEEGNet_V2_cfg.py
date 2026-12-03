"""
hvEEGNet V2 model configuration.

:class:`~jade.config.model.hvEEGNet_V2_cfg.hvEEGNet_V2_config` describes :class:`~jade.model.hvEEGNet_V2.hvEEGNet_V2`, i.e. hvEEGNet wrapped between the two layers of the Attention-Channel Map:

.. code-block:: text

    x --acm_encoder--> y --hvEEGNet--> y_hat --acm_decoder--> x_r

Contrary to the other model configs (that are flat), this is a *composite* config with two sections:

* ``[acm]``, an :class:`~jade.config.model.acm_cfg.acm_config` (virtual electrodes, heads, learned score, decoder type);
* ``[hveegnet]``, an :class:`~jade.config.model.hvEEGNet_cfg.hvEEGNet_config` (the inner model).

Each block is described in exactly one place, and the file stays readable.

The inner hvEEGNet sees the virtual signal, so part of its geometry is not a free parameter: it is derived from the ``[acm]`` section and always overwritten, whatever the ``[hveegnet]`` section says:

* ``C = Q`` (number of virtual electrodes);
* ``depth_first_layer = H`` (number of heads, which are the depth axis of the virtual signal);
* ``c_kernel_2 = (Q, 1)`` (the spatial filter spans all the virtual electrodes, as in the original hvEEGNet);
* ``input_size = (1, H, Q, T)``.

``T`` stays in the ``[hveegnet]`` section: it is a property of the data, not of the channel map.

The model is experimental (``task = 'experimental'``): its forward needs the electrode positions of the trials, so it is trained by an ad-hoc script and the training functions of :mod:`jade.training` refuse it.

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

from __future__ import annotations

# Specific imports
from dataclasses import dataclass, field, fields
from typing import ClassVar

# Internal imports
from jade.config.model.generic import model_config
from jade.config.model.acm_cfg import acm_config
from jade.config.model.hvEEGNet_cfg import hvEEGNet_config

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Module constants

# Names of the models this config can describe (mirrors the aliases of jade.model.MODEL_REGISTRY).
ALLOWED_NAMES = ("hveegnet_v2", "hveegnet_acm")

# Fields of the [hveegnet] section that are derived from the [acm] section (and therefore always overwritten).
DERIVED_HVEEGNET_FIELDS = ("C", "depth_first_layer", "c_kernel_2", "input_size")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Helper functions

def _derive_hveegnet_config(hveegnet, acm : acm_config) -> hvEEGNet_config :
    """
    Build the config of the inner hvEEGNet, with the geometry derived from the channel map.

    The derived fields (``DERIVED_HVEEGNET_FIELDS``) are written into the dict *before* the hvEEGNet config is built.
    This matters: the hvEEGNet config validates its geometry on construction (e.g. ``input_size`` must agree with ``C`` and ``T``), so building it first with the values of the file and fixing them afterwards would fail on any file that does not repeat the derived values by hand.

    Parameters
    ----------
    hveegnet : hvEEGNet_config or dict
        The ``[hveegnet]`` section, as a config or as a (possibly partial) dict.
    acm : acm_config
        The ``[acm]`` section.

    Returns
    -------
    hvEEGNet_config
        A new hvEEGNet config, with the derived fields set.
    """

    # Work on a plain dict (a config is converted, so both paths are handled in the same way).
    if isinstance(hveegnet, hvEEGNet_config) :
        hveegnet_dict = hveegnet.to_dict()
    elif isinstance(hveegnet, dict) :
        hveegnet_dict = dict(hveegnet)
    else :
        raise ValueError(f"hveegnet must be an hvEEGNet_config (or a dict), got {type(hveegnet)}")

    # T is the only geometric parameter that stays in the [hveegnet] section.
    n_times = hveegnet_dict.get("T", next(config_field.default for config_field in fields(hvEEGNet_config) if config_field.name == "T"))

    # Geometry of the virtual signal: H heads (depth) x Q virtual electrodes x T time samples.
    n_heads, n_virtual = acm.n_heads, acm.n_virtual_channels
    hveegnet_dict["C"]                 = n_virtual
    hveegnet_dict["depth_first_layer"] = n_heads
    hveegnet_dict["c_kernel_2"]        = (n_virtual, 1)
    hveegnet_dict["input_size"]        = (1, n_heads, n_virtual, n_times)

    return hvEEGNet_config.from_dict(hveegnet_dict)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# hvEEGNet V2 config class

@dataclass
class hvEEGNet_V2_config(model_config) :
    """
    Configuration for :class:`~jade.model.hvEEGNet_V2.hvEEGNet_V2`.

    Parameters
    ----------
    name : str, default 'hveegnet_v2'
        Which model to build. One of ``ALLOWED_NAMES``.
    acm : acm_config, default acm_config()
        The ``[acm]`` section: the Attention-Channel Map around hvEEGNet (virtual electrodes, number of heads, learned score, type of decoder).
    hveegnet : hvEEGNet_config, default hvEEGNet_config()
        The ``[hveegnet]`` section: the inner hvEEGNet. The fields in ``DERIVED_HVEEGNET_FIELDS`` (``C``, ``depth_first_layer``, ``c_kernel_2``, ``input_size``) are derived from the ``[acm]`` section and always overwritten, so they can be omitted from a config file.

    Notes
    -----
    The derived fields are recomputed every time the config is built (also when it is loaded from a file), so the two sections can never disagree.
    Since they are always overwritten, changing e.g. ``acm.n_heads`` on an existing config object does *not* update the inner hvEEGNet: build a new config instead (e.g. with :func:`dataclasses.replace`).
    """

    # The model needs an ad-hoc training procedure (its forward needs the electrode positions), see jade.config.model.generic.MODEL_TASKS.
    task : ClassVar[str] = "experimental"

    name     : str = "hveegnet_v2"

    # The two sections. Declared after the scalar keys, since a nested config becomes a TOML sub-table, which must follow the scalar keys of the parent.
    acm      : acm_config = field(default_factory = acm_config)
    hveegnet : hvEEGNet_config = field(default_factory = hvEEGNet_config)


    def __post_init__(self) -> None :
        """
        Validate the name, promote the sections and derive the geometry of the inner hvEEGNet.
        """

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Discriminator

        self.name = str(self.name).lower()
        if self.name not in ALLOWED_NAMES :
            raise ValueError(f"name must be one of {ALLOWED_NAMES}, got {self.name!r}")

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # [acm] section

        if isinstance(self.acm, dict) :
            self.acm = acm_config.from_dict(self.acm)
        elif not isinstance(self.acm, acm_config) :
            raise ValueError(f"acm must be an acm_config (or a dict), got {type(self.acm)}")

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # [hveegnet] section, with the geometry derived from the [acm] section

        self.hveegnet = _derive_hveegnet_config(self.hveegnet, self.acm)


    @classmethod
    def from_dict(cls, data : dict) -> "hvEEGNet_V2_config" :
        """
        Build the config from a (possibly nested) ``dict``.

        The sections are passed to the constructor as they are (dicts), instead of being promoted to configs first as :meth:`~jade.config.generic.generic_config.from_dict` would do.
        This way the ``[hveegnet]`` section is built only once its derived fields are set (see :func:`_derive_hveegnet_config`), so a file does not need to repeat them.

        Parameters
        ----------
        data : dict
            The dictionary to convert into a config instance. Unknown keys are ignored.

        Returns
        -------
        hvEEGNet_V2_config
            The config.
        """

        if not isinstance(data, dict) :
            raise TypeError(f"{cls.__name__}.from_dict expects a dict, got {type(data)}")

        known_fields = {config_field.name for config_field in fields(cls)}
        return cls(**{key : value for key, value in data.items() if key in known_fields})
