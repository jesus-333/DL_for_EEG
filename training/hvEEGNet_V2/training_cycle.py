"""
Training cycle of hvEEGNet V2.

It mirrors :func:`jade.training.vae.train_model` (same training config, same optimizer/scheduler/checkpoint/wandb handling, same log keys), with two differences imposed by the model:

* every batch carries the positions of the electrodes and the channel mask (see :class:`multi_montage_dataset.multi_montage_dataset`), which are passed to the model and to the loss;
* the loss is the masked ELBO (:class:`masked_elbo.masked_elbo_loss`), so padded channels never enter the reconstruction term.

When the data come from several datasets, the validation epoch also reports the reconstruction term of each source (``validation_recon_loss_<source name>``), to spot a dataset that the shared virtual space serves badly.
The reconstruction metrics of jade (``measure_metrics_during_training``) are not supported (they do not know about positions and masks) and are ignored with a warning.

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

from __future__ import annotations

# Full module imports
import logging
import os
import sys

# External libraries
import torch

# Internal libraries
from jade.training import support_training, wandb_utils

# Local imports (same folder)
from masked_elbo import masked_elbo_loss

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Module logger and constants

logger = logging.getLogger(__name__)

# Names of the accumulated terms, mapped to the field of elbo_terms they come from (the same keys as jade.training.vae_epoch).
LOSS_TERMS = {
    "loss"         : "total",
    "recon_loss"   : "reconstruction",
    "kl_loss"      : "kl",
    "loss_full_kl" : "total_full_kl",
}

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Epoch functions

def _move_batch(batch, device) :
    """
    Unpack a batch of :class:`multi_montage_dataset.multi_montage_dataset` and move it to the device.
    """

    x, channel_positions, channel_mask, source_index = batch
    return x.to(device), channel_positions.to(device), channel_mask.to(device), source_index


def train_epoch(model, train_loader, loss_function, optimizer, device) -> dict :
    """
    One training epoch (forward + backward) over ``train_loader``.

    Returns
    -------
    dict
        The per-trial averages of the terms in ``LOSS_TERMS``, plus ``kl_weight``.
    """

    model.train()

    accumulated_terms = {term_name : 0.0 for term_name in LOSS_TERMS}
    n_trials = 0

    for batch in train_loader :
        x, channel_positions, channel_mask, _ = _move_batch(batch, device)

        optimizer.zero_grad()
        model_output = model(x, channel_positions, channel_mask)
        loss_terms   = loss_function(model_output, x, channel_mask)
        loss_terms.total.backward()
        optimizer.step()

        # Per-trial weighted accumulation (the last batch may be smaller).
        for term_name, loss_field in LOSS_TERMS.items() :
            accumulated_terms[term_name] += getattr(loss_terms, loss_field).item() * x.shape[0]
        n_trials += x.shape[0]

    epoch_terms = {term_name : value / n_trials for term_name, value in accumulated_terms.items()}
    epoch_terms["kl_weight"] = float(loss_function.kl_weight)

    return epoch_terms


def validation_epoch(model, validation_loader, loss_function, device, source_names = None) -> dict :
    """
    One validation epoch (no gradient) over ``validation_loader``.

    Parameters
    ----------
    source_names : list of str, optional
        Names of the source datasets. If there is more than one, the reconstruction term of each source is reported too (``recon_loss_<name>``).

    Returns
    -------
    dict
        The per-trial averages of the terms in ``LOSS_TERMS`` (plus the per-source reconstruction terms), and ``kl_weight``.
    """

    model.eval()

    accumulated_terms = {term_name : 0.0 for term_name in LOSS_TERMS}
    n_trials = 0

    per_source = source_names is not None and len(source_names) > 1
    accumulated_per_source = {source : 0.0 for source in (source_names or [])}
    n_trials_per_source    = {source : 0 for source in (source_names or [])}

    with torch.no_grad() :
        for batch in validation_loader :
            x, channel_positions, channel_mask, source_index = _move_batch(batch, device)

            model_output = model(x, channel_positions, channel_mask)
            loss_terms   = loss_function(model_output, x, channel_mask)

            for term_name, loss_field in LOSS_TERMS.items() :
                accumulated_terms[term_name] += getattr(loss_terms, loss_field).item() * x.shape[0]
            n_trials += x.shape[0]

            # Reconstruction term of each source present in the batch.
            if per_source :
                for source in torch.unique(source_index).tolist() :
                    rows = (source_index == source).to(x.device)
                    source_reconstruction = loss_function.reconstruction_loss(model_output[0][rows], x[rows], channel_mask[rows])
                    accumulated_per_source[source_names[source]] += source_reconstruction.item() * int(rows.sum())
                    n_trials_per_source[source_names[source]]    += int(rows.sum())

    epoch_terms = {term_name : value / n_trials for term_name, value in accumulated_terms.items()}
    if per_source :
        for source in source_names :
            if n_trials_per_source[source] > 0 : epoch_terms[f"recon_loss_{source}"] = accumulated_per_source[source] / n_trials_per_source[source]
    epoch_terms["kl_weight"] = float(loss_function.kl_weight)

    return epoch_terms

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Training cycle

def train_model(training_config, model, train_dataset, validation_dataset = None, wandb_model_artifact = None, source_names = None) :
    """
    Train hvEEGNet V2.

    Parameters
    ----------
    training_config : jade.config.training_config
        The training configuration. Its ``[loss]`` section must be an elbo config (used by :class:`masked_elbo.masked_elbo_loss`).
    model : jade.model.hvEEGNet_V2
        The model to train.
    train_dataset : multi_montage_dataset
        The training set.
    validation_dataset : multi_montage_dataset, optional
        The validation set, by default None.
    wandb_model_artifact : wandb.Artifact, optional
        The wandb artifact the checkpoints are added to (only when the run is tracked with wandb).
    source_names : list of str, optional
        Names of the source datasets, used to report the validation reconstruction term of each source.

    Returns
    -------
    model : jade.model.hvEEGNet_V2
        The trained model.
    computed_metrics_during_training : dict
        For each term, the list of its per-epoch values.

    Notes
    -----
    As in :func:`jade.training.vae.train_model` the best model is selected on ``loss_full_kl`` (the objective with the final weight of the KL term), not on the optimized loss.
    """

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Setup

    device    = training_config.device
    use_wandb = training_config.wandb is not None
    if use_wandb : wandb_utils.require_wandb()
    if training_config.seed is not None : support_training.set_seed(training_config.seed)
    if training_config.measure_metrics_during_training :
        logger.warning("measure_metrics_during_training is not supported for hvEEGNet V2 and is ignored (the reconstruction term of the loss is logged anyway)")

    train_loader      = support_training.get_dataloader(train_dataset, training_config.batch_size, training_config.dataloader)
    validation_loader = support_training.get_dataloader(validation_dataset, training_config.batch_size, training_config.dataloader) if validation_dataset is not None else None

    model.to(device)
    if training_config.path_past_weights is not None :
        model.load_state_dict(torch.load(training_config.path_past_weights, map_location = device))

    loss_function = masked_elbo_loss(training_config.loss)
    loss_function.to(device)

    optimizer = support_training.get_optimizer(training_config.optimizer, model)
    if training_config.path_past_optimizer is not None :
        optimizer.load_state_dict(torch.load(training_config.path_past_optimizer, map_location = device))
    lr_scheduler = support_training.get_lr_scheduler(training_config.lr_scheduler, optimizer) if training_config.lr_scheduler is not None else None

    os.makedirs(training_config.path_to_save_model, exist_ok = True)
    if use_wandb : wandb_utils.watch_model(model, loss_function, training_config.wandb)

    best_loss_val = sys.maxsize
    log_dict = {}
    computed_metrics_during_training = {}

    def accumulate(key, value) :
        computed_metrics_during_training.setdefault(key, []).append(value)

    if training_config.print_var : logger.info("Start training")

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # Epoch loop

    for epoch in range(training_config.epochs) :
        loss_function.set_epoch(epoch)

        # Training epoch.
        train_terms = train_epoch(model, train_loader, loss_function, optimizer, device)
        for term_name, term_value in train_terms.items() :
            if term_name == "kl_weight" :
                accumulate("kl_weight", term_value)
                log_dict["kl_weight"] = term_value
            else :
                accumulate(f"train_{term_name}", term_value)
                log_dict[f"train_{term_name}"] = term_value

        # Periodic checkpoints and backups.
        if (epoch + 1) % training_config.epoch_to_save_model == 0 :
            torch.save(model.state_dict(), os.path.join(training_config.path_to_save_model, f"model_{epoch + 1}.pth"))
            torch.save(optimizer.state_dict(), os.path.join(training_config.path_to_save_model, f"optimizer_{epoch + 1}.pth"))
        if training_config.backup_model_every_epoch :
            support_training.backup_every_epoch(training_config.path_to_save_model, epoch, model, optimizer, lr_scheduler)

        # Validation epoch (and BEST model).
        validation_terms = None
        if validation_loader is not None :
            validation_terms = validation_epoch(model, validation_loader, loss_function, device, source_names)
            if validation_terms["loss_full_kl"] < best_loss_val :
                best_loss_val = validation_terms["loss_full_kl"]
                torch.save(model.state_dict(), os.path.join(training_config.path_to_save_model, "model_BEST.pth"))
                torch.save(optimizer.state_dict(), os.path.join(training_config.path_to_save_model, "optimizer_BEST.pth"))
            for term_name, term_value in validation_terms.items() :
                if term_name == "kl_weight" : continue
                accumulate(f"validation_{term_name}", term_value)
                log_dict[f"validation_{term_name}"] = term_value

        # Learning rate.
        log_dict["learning_rate"] = optimizer.param_groups[0]["lr"]
        if lr_scheduler is not None : lr_scheduler.step()

        # Log.
        if training_config.print_var :
            logger.info("Epoch: %d", epoch)
            logger.info("\t Train loss             = %s", train_terms["loss"])
            logger.info("\t   reconstruction       = %s", train_terms["recon_loss"])
            logger.info("\t   KL (weight %.3f)     = %s", train_terms["kl_weight"], train_terms["kl_loss"])
            if validation_terms is not None :
                logger.info("\t Validation loss        = %s", validation_terms["loss"])
                logger.info("\t Validation loss (full KL)        = %s", validation_terms["loss_full_kl"])
                logger.info("\t Validation loss (full KL, BEST)  = %s", best_loss_val)
                for term_name, term_value in validation_terms.items() :
                    if term_name.startswith("recon_loss_") : logger.info("\t   reconstruction %-20s = %s", term_name[len("recon_loss_") :], term_value)
            if lr_scheduler is not None :
                logger.info("\t Learning rate          = %s", optimizer.param_groups[0]["lr"])

        if use_wandb :
            if (epoch + 1) % training_config.epoch_to_save_model == 0 :
                wandb_utils.add_file_to_artifact(wandb_model_artifact, os.path.join(training_config.path_to_save_model, f"model_{epoch + 1}.pth"))
            wandb_utils.log_epoch(log_dict)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # End of training

    model_file_path_END = os.path.join(training_config.path_to_save_model, "model_END.pth")
    torch.save(model.state_dict(), model_file_path_END)

    if use_wandb and wandb_model_artifact is not None :
        wandb_utils.add_file_to_artifact(wandb_model_artifact, model_file_path_END)
        if validation_loader is not None :
            wandb_utils.add_file_to_artifact(wandb_model_artifact, os.path.join(training_config.path_to_save_model, "model_BEST.pth"))

    return model, computed_metrics_during_training
