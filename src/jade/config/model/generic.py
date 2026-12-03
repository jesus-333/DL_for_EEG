"""
Base class for the model configurations.

Every model configuration in :mod:`jade.config.model` is a :func:`dataclasses.dataclass` that inherits from :class:`~jade.config.model.generic.model_config`, which in turn inherits from :class:`~jade.config.generic.generic_config`.
The base carries a single field, ``name``, that acts as a discriminator: it tells apart the concrete model (``eegnet``, ``eegnet_classifier``, ...) when a config is (de)serialized and it is the value used by :func:`~jade.model.get_model` to decide which model to build.

The interesting bit is the overridden :meth:`~jade.config.model.generic.model_config.from_dict`.
When it is called on the base class it reads ``name`` and dispatches to the matching concrete subclass through the registry in :mod:`jade.config.model`.
When it is called on a concrete subclass it just falls back to the standard :meth:`~jade.config.generic.generic_config.from_dict` behavior.
This mirrors the polymorphic pattern already used by :class:`~jade.config.optimizers.generic.optimizer_config` and the other config families.
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

from __future__ import annotations

# Specific imports
from dataclasses import dataclass
from typing import ClassVar

# Internal imports
from jade.config.generic import generic_config

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Module constants

# Families of training objective a model can declare through its ``task`` class attribute.
# - 'classification': the forward returns class scores, trained by jade.training.classifier.
# - 'generative'    : the forward returns a reconstruction and the parameters of the latent distribution(s), trained by jade.training.vae.
# - 'experimental'  : the model needs an ad-hoc training procedure, not available in jade.training.
MODEL_TASKS = ("classification", "generative", "experimental")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Model config base class

@dataclass
class model_config(generic_config) :
    """
    Base class for every model configuration.

    Parameters
    ----------
    name : str
        Discriminator with the name of the concrete model (e.g. ``'eegnet_classifier'``).
        Concrete subclasses validate (and normalize) this value in their ``__post_init__``.
        It is also the key used by :func:`~jade.model.get_model` to select the model class through the ``MODEL_REGISTRY``.

    Attributes
    ----------
    task : str
        The family of training objective the model is meant for, one of ``MODEL_TASKS``: ``'classification'`` (the default), ``'generative'`` or ``'experimental'``.
        A concrete config overrides it when the model is not a classifier, e.g. :class:`~jade.config.model.vEEGNet_cfg.vEEGNet_config`.
        ``'experimental'`` labels a model that fits neither family and needs an ad-hoc training procedure that is not (yet) part of :mod:`jade.training` (e.g. :class:`~jade.config.model.hvEEGNet_V2_cfg.hvEEGNet_V2_config`, whose forward needs the electrode positions). Such a model can be built and (de)serialized like any other, but the training functions of the package refuse it.
        It is used by :func:`~jade.training.support_training.cross_check_config` to reject a model paired with a loss that cannot consume its output.
    """

    # Note that this is a ClassVar, so dataclasses ignores it: it is not a field, it never appears in to_dict/from_dict nor in a serialized config file, and it cannot be set per instance.
    # This is deliberate: the training objective is a property of the model class, not a parameter the user tunes.
    task : ClassVar[str] = "classification"

    name : str = ""


    @classmethod
    def from_dict(cls, data : dict) -> "model_config" :
        """
        Build a model config from a (possibly nested) ``dict``.

        When called on the base class the concrete subclass is selected through the ``name`` field (polymorphic deserialization).
        When called on a concrete subclass the standard :meth:`~jade.config.generic.generic_config.from_dict` is used.

        Parameters
        ----------
        data : dict
            The dictionary to convert into a model config instance.

        Returns
        -------
        model_config
            An instance of the proper concrete subclass.
        """

        # The import is done here (and not at the top of the module) to avoid a circular import.
        # The registry lives in the package __init__, which itself imports this module.
        from jade.config.model import MODEL_CONFIG_REGISTRY

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Polymorphic dispatch (only when called on the base class)

        if cls is model_config :
            # Get the model name
            name = str(data.get("name", "")).lower()

            # Check if the name is known, otherwise raise an error with the list of known models.
            if name not in MODEL_CONFIG_REGISTRY : raise ValueError(f"unknown model name {repr(name)}, known models: {tuple(MODEL_CONFIG_REGISTRY)}")
            
            # Return the proper concrete subclass instance by calling its from_dict method.
            return MODEL_CONFIG_REGISTRY[name].from_dict(data)

        # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        # Standard behavior (called on a concrete subclass)

        return super().from_dict(data)
