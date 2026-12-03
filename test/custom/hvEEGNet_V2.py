"""
Check of the hvEEGNet V2 model (:mod:`jade.model.hvEEGNet_V2`), i.e. hvEEGNet wrapped in the Attention-Channel Map.

Using dummy tensors (no dataset needed) it:
- checks the composite config: the geometry of the inner hvEEGNet derived from the [acm] section (also from a partial dict), the TOML round-trip, the registry aliases, the experimental task (rejected by cross_check_config),
- builds the model through :func:`~jade.model.get_model` and checks the output (reconstruction on the real montage, latent quantities of hvEEGNet, virtual signals, map, coverage gap) for several heads, the learned score, learned virtual positions and both decoders,
- checks a batch that mixes montages (zero-padding + mask) and the channel-dropout mask,
- runs a training step with the hierarchical KL of hvEEGNet and a masked reconstruction error, checking the gradient flow through the channel map,
- checks the generation in the virtual space and on a montage (with the tied decoder the montage is ignored, with a warning).

Run with:
    python test/custom/hvEEGNet_V2.py

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

# Full module imports
import os
import tempfile
import warnings

# External libraries
import toml
import torch

# Internal libraries
from jade.config import elbo_config, training_config
from jade.config.model import acm_config, hvEEGNet_V2_config, get_model_config
from jade.model import get_model, hvEEGNet_V2
from jade.training import support_training
from jade.training.custom_loss_function import support_loss

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Settings

torch.manual_seed(0)

BATCH   = 4
N_TIMES = 400

# Two real montages: the 22 channels of BCI IV-2a, and a sparser 10-20 cap.
MONTAGE_A = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]
MONTAGE_B = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz"]

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Helper functions

def build_config(**acm_kwargs) -> hvEEGNet_V2_config :
    """
    Small hvEEGNet V2 config (T = N_TIMES), with the given options of the channel map.
    """

    return hvEEGNet_V2_config(acm = acm_config(**acm_kwargs), hveegnet = {"T" : N_TIMES})


def masked_reconstruction_error(x_reconstructed : torch.Tensor, x : torch.Tensor, channel_mask : torch.Tensor) -> torch.Tensor :
    """
    Squared error summed over the existing channels (and the time), averaged over the trials.
    """

    squared_error = ((x_reconstructed - x) ** 2).sum(dim = -1)[:, 0]
    return (squared_error * channel_mask.to(squared_error.dtype)).sum(dim = 1).mean()

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Config

print("Config")

config = build_config(n_heads = 2)
assert config.hveegnet.C == 32 and config.hveegnet.depth_first_layer == 2
assert config.hveegnet.c_kernel_2 == (32, 1) and config.hveegnet.input_size == (1, 2, 32, N_TIMES)

# A partial [hveegnet] section (no C, no input_size) is enough: the derived fields are filled in before the inner config is validated.
config_from_dict = get_model_config({"name" : "hveegnet_v2", "acm" : {"n_heads" : 3, "use_learned_score" : True}, "hveegnet" : {"T" : N_TIMES, "filter_1" : 4}})
assert isinstance(config_from_dict, hvEEGNet_V2_config)
assert config_from_dict.hveegnet.input_size == (1, 3, 32, N_TIMES) and config_from_dict.hveegnet.filter_1 == 4

# Contradicting derived values in the file are overwritten, not rejected.
assert get_model_config({"name" : "hveegnet_acm", "hveegnet" : {"T" : N_TIMES, "C" : 22, "input_size" : [1, 1, 22, N_TIMES]}}).hveegnet.C == 32

# TOML round-trip, with the [acm] and [hveegnet] sections.
with tempfile.TemporaryDirectory() as tmp_dir :
    path = os.path.join(tmp_dir, "hvEEGNet_V2.toml")
    config_from_dict.to_toml(path)
    assert set(toml.load(path)) >= {"name", "acm", "hveegnet"}
    assert hvEEGNet_V2_config.from_toml(path) == config_from_dict

# The model is experimental: the training functions of jade refuse it.
assert hvEEGNet_V2_config.task == "experimental"
try :
    support_training.cross_check_config(training_config(loss = elbo_config()), config)
    raise AssertionError("an experimental model must be rejected by cross_check_config")
except ValueError :
    pass
print("\tOK")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Forward on a batch that mixes two montages

print("Forward (mixed montages, every option of the channel map)")

# Zero-pad both montages to the largest one, and build per-trial positions and masks (trials 0-1 from montage A, 2-3 from montage B).
reference_model  = hvEEGNet_V2(build_config())
positions_a, _   = reference_model.get_channel_positions(MONTAGE_A)
positions_b, _   = reference_model.get_channel_positions(MONTAGE_B)
n_channels       = max(len(MONTAGE_A), len(MONTAGE_B))
channel_positions = torch.zeros(BATCH, n_channels, 3)
channel_mask      = torch.zeros(BATCH, n_channels, dtype = torch.bool)
channel_positions[: 2, : len(MONTAGE_A)], channel_mask[: 2, : len(MONTAGE_A)] = positions_a, True
channel_positions[2 :, : len(MONTAGE_B)], channel_mask[2 :, : len(MONTAGE_B)] = positions_b, True
x = torch.randn(BATCH, 1, n_channels, N_TIMES) * channel_mask[:, None, :, None]

# Channel dropout: the encoder does not see the first 3 existing channels of every trial.
input_mask = channel_mask.clone()
input_mask[:, : 3] = False

cases = {
    "1 head, separate decoder"                      : dict(),
    "3 heads, width spread, separate decoder"       : dict(n_heads = 3, kernel_width_range_deg = [10.0, 40.0]),
    "2 heads, learned score + positions, separate"  : dict(n_heads = 2, use_learned_score = True, learn_virtual_positions = True),
    "2 heads, tied decoder"                         : dict(n_heads = 2, initial_kernel_width_deg = [12.0, 24.0], decoder_type = "tied"),
}
for case_name, acm_kwargs in cases.items() :
    config = build_config(**acm_kwargs)
    model  = get_model(config)
    assert isinstance(model, hvEEGNet_V2)
    n_heads = config.acm.n_heads

    output = model(x, channel_positions, channel_mask, input_mask = input_mask)
    x_reconstructed, mu_list, log_var_list, delta_mu_list, delta_log_var_list, z_list, y, y_reconstructed, encoder_map, coverage_gap = output

    # Shapes.
    assert x_reconstructed.shape == x.shape
    assert y.shape == y_reconstructed.shape == (BATCH, n_heads, 32, N_TIMES)
    assert encoder_map.shape == (BATCH, n_heads, 32, n_channels) and coverage_gap.shape == (BATCH, n_heads, 32)
    assert len(mu_list) == 3 and len(delta_mu_list) == 2 and len(z_list) == 3

    # Padded channels: zero in the output and zero weight in the map. Dropped channels: zero weight in the map.
    assert (x_reconstructed[~channel_mask[:, None, :].expand_as(x_reconstructed[..., 0])] == 0).all()
    assert (encoder_map[:, :, :, : 3] == 0).all()
    if config.acm.decoder_type == "separate" :
        # The separate decoder reconstructs the dropped (but existing) channels too.
        assert (x_reconstructed[:, 0, : 3].abs().sum(dim = -1) > 0).all()
    else :
        # The tied decoder can reconstruct only what the encoder saw.
        assert (x_reconstructed[:, 0, : 3] == 0).all()

    # Training step: masked reconstruction error on the real montage + hierarchical KL of hvEEGNet.
    loss = masked_reconstruction_error(x_reconstructed, x, channel_mask) + support_loss.kl_divergence_hierarchical(mu_list, log_var_list, delta_mu_list, delta_log_var_list)
    loss.backward()

    for parameter_name, parameter in model.named_parameters() :
        # key_weight has a zero gradient at the first step (W_Q = 0), see the implementation notes of the channel map.
        if not parameter_name.startswith("acm_") or parameter_name.endswith("key_weight") : continue
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0, f"{case_name}: no gradient for {parameter_name}"

    n_parameters = sum(parameter.numel() for parameter in model.parameters())
    n_acm_parameters = sum(parameter.numel() for parameter in set(model.acm_encoder.parameters()) | set(model.acm_decoder.parameters()))
    print(f"\t{case_name:<46}: loss = {loss.item():.1f}, parameters = {n_parameters} (channel map: {n_acm_parameters})")
print("\tOK")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Reconstruct, encode, generate

print("Reconstruct, encode, generate")

model = hvEEGNet_V2(build_config(n_heads = 2))
model.eval()
x_a = torch.randn(BATCH, 1, len(MONTAGE_A), N_TIMES)
assert torch.equal(model.reconstruct(x_a, positions_a, use_mean = True), model.reconstruct(x_a, positions_a, use_mean = True))
mu, log_var = model.encode(x_a, positions_a)
assert mu.shape == log_var.shape and mu.shape[0] == BATCH

# The same latent variables decoded in the virtual space and on two different montages.
z = torch.randn(3, *model.hveegnet.latent_shapes[0])
assert model.generate(z = z).shape == (3, 2, 32, N_TIMES)
assert model.generate(positions_a, z = z).shape == (3, 1, len(MONTAGE_A), N_TIMES)
assert model.generate(positions_b, z = z).shape == (3, 1, len(MONTAGE_B), N_TIMES)

tied_model = hvEEGNet_V2(build_config(decoder_type = "tied"))
assert tied_model.generate(n_samples = 2).shape == (2, 1, 32, N_TIMES)
# With the tied decoder the montage is ignored (with a warning) and the virtual signals are returned.
with warnings.catch_warnings(record = True) as caught_warnings :
    warnings.simplefilter("always")
    assert tied_model.generate(positions_a, n_samples = 2).shape == (2, 1, 32, N_TIMES)
assert any("tied decoder" in str(warning.message) for warning in caught_warnings)
print("\tOK")

print("\nAll the hvEEGNet V2 checks passed")
