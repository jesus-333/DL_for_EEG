"""
Smoke test of the hvEEGNet V2 training pipeline, on synthetic data (no download needed).

It checks:
- the multi-montage dataset (padding, positions, masks, channels absent from the template, the error on mismatched time samples),
- that the masked ELBO equals the ELBO of jade on a batch without padding (MSE, and the SoftDTW if dtw-loss-functions is installed), and that the padding does not change the value of a trial,
- a short training run on two synthetic "datasets" with different montages (checkpoints, per-source validation terms).

Run from the root of the repository with:
    python training/hvEEGNet_V2/check_training_pipeline.py

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

# Full module imports
import os
import sys
import tempfile

# External libraries
import numpy as np
import torch

# Internal libraries
from jade.config import elbo_config, training_config
from jade.config.model import acm_config, hvEEGNet_V2_config
from jade.dataset import EEG_Dataset
from jade.model import hvEEGNet_V2
from jade.training.custom_loss_function.elbo import elbo_loss

# Local imports (same folder)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from masked_elbo import masked_elbo_loss
from multi_montage_dataset import multi_montage_dataset
import training_cycle

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Settings

torch.manual_seed(0)
N_TIMES = 400

# Montage A: 22 channels of BCI IV-2a. Montage B: a 10-20 cap with an EOG channel (absent from the template, so masked).
MONTAGE_A = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]
MONTAGE_B = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "Fz", "Cz", "Pz", "EOG"]

try :
    import dtw_loss_functions  # noqa: F401
    HAS_DTW = True
except ImportError :
    HAS_DTW = False

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Helper functions

def synthetic_dataset(n_trials : int, channel_names : list, n_times : int = N_TIMES) -> EEG_Dataset :
    """
    Random EEG_Dataset with the given montage.
    """

    data = np.random.randn(n_trials, 1, len(channel_names), n_times).astype(np.float32)
    return EEG_Dataset(data = data, labels = np.zeros(n_trials).astype(np.int64), ch_list = channel_names)


def small_model_config() -> hvEEGNet_V2_config :
    """
    Small hvEEGNet V2 (2 heads, T = N_TIMES).
    """

    return hvEEGNet_V2_config(acm = acm_config(n_heads = 2), hveegnet = {"T" : N_TIMES})

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Multi-montage dataset

print("Multi-montage dataset")

source_a, source_b = synthetic_dataset(10, MONTAGE_A), synthetic_dataset(6, MONTAGE_B)
dataset = multi_montage_dataset([source_a, source_b], [MONTAGE_A, MONTAGE_B], "colin27_1005", ["A", "B"])
print("\t" + dataset.summary().replace("\n", "\n\t"))
assert len(dataset) == 16 and dataset.n_channels == 22

x, positions, mask, source = dataset[12]
assert source == 1 and x.shape == (1, 22, N_TIMES) and positions.shape == (22, 3)
assert mask.sum() == len(MONTAGE_B) - 1 and not mask[len(MONTAGE_B) - 1]           # EOG masked
assert (x[:, len(MONTAGE_B) :] == 0).all() and torch.equal(x[:, : len(MONTAGE_B)], source_b[2][0])

# Works through a Subset too (the train / validation split of the training script).
subset = torch.utils.data.Subset(source_a, [1, 3])
assert len(multi_montage_dataset([subset], [MONTAGE_A], "colin27_1005")) == 2

try :
    multi_montage_dataset([source_a, synthetic_dataset(3, MONTAGE_B, n_times = 300)], [MONTAGE_A, MONTAGE_B], "colin27_1005")
    raise AssertionError("sources with different T must be rejected")
except ValueError :
    pass
print("\tOK")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Masked ELBO

print("Masked ELBO")

model = hvEEGNet_V2(small_model_config())
positions_a, _ = model.get_channel_positions(MONTAGE_A)
x_a = torch.randn(4, 1, len(MONTAGE_A), N_TIMES)
full_mask = torch.ones(4, len(MONTAGE_A), dtype = torch.bool)
output = model(x_a, positions_a)

reconstruction_types = ["mse", "soft_dtw"] if HAS_DTW else ["mse"]
for reconstruction_type in reconstruction_types :
    loss_config = elbo_config(reconstruction_type = reconstruction_type)

    # No padding: exactly jade's ELBO.
    masked_terms = masked_elbo_loss(loss_config)(output, x_a, full_mask)
    jade_terms   = elbo_loss(loss_config)(output, x_a)
    assert torch.allclose(masked_terms.total, jade_terms.total, rtol = 1e-5), (reconstruction_type, masked_terms.total, jade_terms.total)

    # Padding with garbage channels (masked) does not change the reconstruction term.
    padded_x      = torch.cat([x_a, 100 * torch.randn(4, 1, 3, N_TIMES)], dim = 2)
    padded_output = (torch.cat([output[0], torch.randn(4, 1, 3, N_TIMES)], dim = 2),) + tuple(output[1 :])
    padded_mask   = torch.cat([full_mask, torch.zeros(4, 3, dtype = torch.bool)], dim = 1)
    padded_terms  = masked_elbo_loss(loss_config)(padded_output, padded_x, padded_mask)
    assert torch.allclose(padded_terms.reconstruction, masked_terms.reconstruction, rtol = 1e-5)
    print(f"\t{reconstruction_type:<9}: masked ELBO == jade ELBO ({masked_terms.total.item():.2f}), padding ignored")

if not HAS_DTW : print("\t[SKIP] soft_dtw: dtw-loss-functions is not installed")
print("\tOK")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Short training run on two montages

print("Training cycle (2 synthetic datasets, 2 epochs)")

train_set      = multi_montage_dataset([synthetic_dataset(12, MONTAGE_A), synthetic_dataset(12, MONTAGE_B)], [MONTAGE_A, MONTAGE_B], "colin27_1005", ["A", "B"])
validation_set = multi_montage_dataset([synthetic_dataset(4, MONTAGE_A), synthetic_dataset(4, MONTAGE_B)], [MONTAGE_A, MONTAGE_B], "colin27_1005", ["A", "B"])

with tempfile.TemporaryDirectory() as tmp_dir :
    config = training_config(
        epochs                          = 2,
        batch_size                      = 8,
        device                          = "cpu",
        path_to_save_model              = os.path.join(tmp_dir, "model_weights"),
        measure_metrics_during_training = False,
        print_var                       = False,
        loss                            = elbo_config(reconstruction_type = "mse"),
    )
    model = hvEEGNet_V2(small_model_config())
    model, metrics = training_cycle.train_model(config, model, train_set, validation_set, source_names = ["A", "B"])

    assert {"model_END.pth", "model_BEST.pth"} <= set(os.listdir(config.path_to_save_model))
    assert len(metrics["train_loss"]) == 2 and "validation_recon_loss_A" in metrics and "validation_recon_loss_B" in metrics
    assert all(np.isfinite(value) for values in metrics.values() for value in values)
    print(f"\ttrain loss {[round(value, 2) for value in metrics['train_loss']]}, validation reconstruction A / B = {metrics['validation_recon_loss_A'][-1]:.3f} / {metrics['validation_recon_loss_B'][-1]:.3f}")
print("\tOK")

print("\nAll the hvEEGNet V2 training pipeline checks passed")
