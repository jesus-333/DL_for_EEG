"""
Check of the Attention-Channel Map layers (:mod:`jade.model.acm`).

Using dummy tensors (no dataset needed) it:
- checks the sphere fit of the colin27_1005 template (radius and centre of Figure 1 of the notes) and the channel-name normalization,
- checks that the real spherical harmonics are orthonormal (Monte Carlo integration on the sphere),
- reproduces the row of the encoder map of Figure 2 (virtual FC5 on the BCI IV-2a montage, kappa = 8, b = 2),
- checks the properties of the encoder map (non-negative, zero on the absent channels, rows summing to 1 - gamma, gamma -> 1 for an uncovered virtual electrode),
- checks that padding + mask gives the same output as the unpadded montage, and that per-trial montages can be batched,
- checks the multi-head output shape, the learned score (zero at initialization, non-zero gradient of W_Q),
- checks both decoders (shape, separate decoder rows summing to one, tied decoder exact inversion A~^+ A~ = I),
- runs a backward pass through encoder + a dummy model + decoder, with learned virtual positions,
- checks the config TOML round-trip and its guards.

Run with:
    python test/custom/acm.py

Authors
-------
Alberto Zancanaro <alberto.zancanaro@uni.lu>
"""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Imports

# Full module imports
import math
import os
import tempfile

# External libraries
import numpy as np
import torch

# Internal libraries
from jade.config.model import acm_config
from jade.model.acm import (
    _load_template,
    get_acm_layers,
    get_channel_positions,
    normalize_channel_name,
    real_spherical_harmonics,
    tied_map_condition_number,
)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Settings

torch.manual_seed(0)

BATCH   = 4
N_TIMES = 250

# The 22 EEG channels of BCI Competition IV 2a (the montage of Figure 2 of the notes).
BCI_IV_2A_CHANNELS = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
    "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
]

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Template and positions

print("Template and positions")

_, center, radius = _load_template("colin27_1005")
print(f"\tFitted sphere: radius = {radius * 1000:.1f} mm, centre = {np.round(center * 1000, 1)} mm")
assert abs(radius * 1000 - 98.5) < 1.0, "the radius should be the one of Figure 1 (98.5 mm)"

assert normalize_channel_name("EEG-Fz") == "fz"
assert normalize_channel_name("EEG FP1-REF") == "fp1"
assert normalize_channel_name("T3") == "t7"

positions, mask = get_channel_positions(BCI_IV_2A_CHANNELS)
assert positions.shape == (22, 3) and bool(mask.all())
assert torch.allclose(positions.norm(dim = -1), torch.ones(22), atol = 1e-6)

positions_eog, mask_eog = get_channel_positions(["Fz", "EOG-left", "Cz"], on_missing = "mask")
assert mask_eog.tolist() == [True, False, True]
try :
    get_channel_positions(["Fz", "EOG-left"])
    raise AssertionError("an unknown channel should raise with on_missing = 'raise'")
except ValueError :
    pass

# The lookup through the layers uses the template of the config (here a different one, to check that it is really read from the config).
template_encoder, template_decoder = get_acm_layers(acm_config(template = "standard_1020", virtual_channel_names = ["Fz", "Cz", "Pz"]))
layer_positions, layer_mask = template_encoder.get_channel_positions(["C3", "Cz", "EOG"], on_missing = "mask")
module_positions, _ = get_channel_positions(["C3", "Cz", "EOG"], template = "standard_1020", on_missing = "mask")
assert torch.equal(layer_positions, module_positions) and layer_mask.tolist() == [True, True, False]
assert torch.equal(template_decoder.get_channel_positions(["C3", "Cz"])[0], module_positions[: 2])
print("\tOK")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Spherical harmonics

print("Spherical harmonics")

degree         = 4
random_points  = torch.randn(400000, 3, dtype = torch.float64)
random_points  = random_points / random_points.norm(dim = -1, keepdim = True)
harmonics      = real_spherical_harmonics(random_points, degree)
gram           = 4 * math.pi * harmonics.T @ harmonics / random_points.shape[0]
max_gram_error = (gram - torch.eye((degree + 1) ** 2, dtype = torch.float64)).abs().max().item()
print(f"\tMax deviation of the Gram matrix from the identity (Monte Carlo): {max_gram_error:.3f}")
assert harmonics.shape[-1] == (degree + 1) ** 2
assert max_gram_error < 0.05
print("\tOK")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Encoder map: Figure 2 of the notes

print("Encoder map (Figure 2)")

# kappa = 8 and b = 2 of Figure 2, written as angles: sigma = 1 / sqrt(8) rad, b = kappa cos(theta_c) -> theta_c = acos(2 / 8).
config = acm_config(virtual_channel_names = ["FC5", "Fp1"], initial_kernel_width_deg = math.degrees(1 / math.sqrt(8)), coverage_angle_deg = math.degrees(math.acos(2 / 8)))
encoder, decoder = get_acm_layers(config)
encoder_map, coverage_gap = encoder.compute_map(positions, mask)
assert encoder_map.shape == (1, 1, 2, 22) and coverage_gap.shape == (1, 1, 2)

row_fc5 = encoder_map[0, 0, 0]
top_weights = sorted(zip(BCI_IV_2A_CHANNELS, row_fc5.tolist()), key = lambda item : -item[1])[:3]
print(f"\tVirtual FC5: top weights {[(name, round(weight, 3)) for name, weight in top_weights]}, gamma = {coverage_gap[0, 0, 0].item():.4f}")
print(f"\tVirtual Fp1 (not covered by a motor cap): gamma = {coverage_gap[0, 0, 1].item():.3f}")
assert [name for name, _ in top_weights] == ["C5", "FC3", "C3"]
assert abs(top_weights[0][1] - 0.346) < 0.01 and abs(top_weights[1][1] - 0.325) < 0.01
assert abs(coverage_gap[0, 0, 0].item() - 0.0015) < 0.0005
assert coverage_gap[0, 0, 1] > coverage_gap[0, 0, 0]
assert torch.allclose(encoder_map.sum(-1), 1 - coverage_gap, atol = 1e-6)

# Default initialization (sigma = 20 deg, theta_c = 45 deg): a virtual electrode about 45 degrees away from the montage is roughly half suppressed.
default_encoder, _ = get_acm_layers(acm_config(virtual_channel_names = ["C1", "FC5", "AF3", "Fp1"]))
_, default_gap = default_encoder.compute_map(positions, mask)
print(f"\tDefault initialization (kappa = {default_encoder.log_concentration.exp()[0, 0].item():.2f}, b = {default_encoder.null_logit[0, 0].item():.2f}): gamma C1 / FC5 / AF3 / Fp1 = {[round(value, 2) for value in default_gap[0, 0].tolist()]}")
assert default_gap[0, 0, 0] < 0.05 and 0.35 < default_gap[0, 0, 3] < 0.65

# Geometric spread of the widths over the heads, and the decoder that follows the encoder widths by default.
spread_config = acm_config(n_heads = 3, kernel_width_range_deg = [10.0, 40.0])
assert [round(width, 6) for width in spread_config.initial_kernel_widths()] == [10.0, 20.0, 40.0]
spread_encoder, spread_decoder = get_acm_layers(spread_config)
assert torch.allclose(spread_encoder.log_concentration[:, 0], spread_decoder.log_concentration)
print("\tOK")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Mask and padding

print("Mask and padding")

config  = acm_config(n_heads = 2, initial_kernel_width_deg = [28.0, 14.0])
encoder, decoder = get_acm_layers(config)
x       = torch.randn(BATCH, 1, 22, N_TIMES)
y       = encoder(x, positions)
assert y.shape == (BATCH, 2, 32, N_TIMES)

# Padding with 3 extra (garbage) channels and masking them must not change the output.
padded_x         = torch.cat([x, 1e3 * torch.randn(BATCH, 1, 3, N_TIMES)], dim = 2)
padded_positions = torch.cat([positions, torch.zeros(3, 3)], dim = 0)
padded_mask      = torch.cat([mask, torch.zeros(3, dtype = torch.bool)])
y_padded, padded_map, _ = encoder(padded_x, padded_positions, padded_mask, return_map = True)
assert torch.allclose(y, y_padded, atol = 1e-5)
assert (padded_map[..., -3 :] == 0).all() and (padded_map >= 0).all()

# One montage per trial: the second trial lacks the first 11 channels.
batched_positions = positions[None].repeat(BATCH, 1, 1)
batched_mask      = mask[None].repeat(BATCH, 1)
batched_mask[1, : 11] = False
y_batched = encoder(x, batched_positions, batched_mask)
assert torch.allclose(y_batched[0], y[0], atol = 1e-5)
assert not torch.allclose(y_batched[1], y[1], atol = 1e-3)
print("\tOK")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Decoders

print("Decoders")

# Separate decoder: rows of B sum to one, output has the jade shape and is zero on the absent channels.
x_hat = decoder(y_padded, padded_positions, padded_mask)
assert x_hat.shape == (BATCH, 1, 25, N_TIMES)
assert (x_hat[:, :, -3 :] == 0).all()
assert torch.allclose(decoder.compute_map(positions).sum(-1), torch.ones(1, 2, 22), atol = 1e-6)

# Tied decoder: if the model is the identity, X_hat = X exactly (A~^+ A~ = I), also with padding and per-trial montages.
tied_config = acm_config(n_heads = 2, initial_kernel_width_deg = [20.0, 10.0], decoder_type = "tied")
tied_encoder, tied_decoder = get_acm_layers(tied_config)
y_tied, tied_map, _ = tied_encoder(padded_x, padded_positions, padded_mask, return_map = True)
x_tied = tied_decoder(y_tied, padded_positions, padded_mask, encoder_map = tied_map)
reconstruction_error = (x_tied[:, :, : 22] - x).abs().max().item()
print(f"\tTied decoder, identity model: max |X_hat - X| = {reconstruction_error:.2e} (|X| ~ 1), condition number = {tied_map_condition_number(tied_map, padded_mask).item():.1f}")
assert reconstruction_error < 1e-2
assert (x_tied[:, :, -3 :] == 0).all()
assert len(list(tied_decoder.parameters())) == 0

y_tied_batched, tied_map_batched, _ = tied_encoder(x, batched_positions, batched_mask, return_map = True)
x_tied_batched = tied_decoder(y_tied_batched, batched_positions, batched_mask, encoder_map = tied_map_batched)
assert torch.allclose(x_tied_batched[1, :, 11 :], x[1, :, 11 :], atol = 1e-2)
assert (x_tied_batched[1, :, : 11] == 0).all()
print("\tOK")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Learned score, learned positions and gradients

print("Learned score and gradients")

for decoder_type in ("separate", "tied") :
    config = acm_config(n_heads = 3, use_learned_score = True, learn_virtual_positions = True, decoder_type = decoder_type)
    encoder, decoder = get_acm_layers(config)

    # W_Q = 0 at initialization: the map is exactly the geometric kernel.
    geometric_config = acm_config(n_heads = 3)
    geometric_encoder, _ = get_acm_layers(geometric_config)
    assert torch.allclose(encoder.compute_map(positions, mask)[0], geometric_encoder.compute_map(positions, mask)[0], atol = 1e-6)

    # The virtual positions are shared by the two layers (and counted once).
    if decoder_type == "separate" : assert decoder.virtual_positions is encoder.virtual_positions

    # Encoder -> dummy model (a trainable per-depth gain) -> decoder, then a reconstruction loss.
    dummy_model = torch.nn.Conv2d(3, 3, kernel_size = 1, groups = 3)
    y, encoder_map, _ = encoder(x, positions, mask, return_map = True)
    x_hat = decoder(dummy_model(y), positions, mask, encoder_map = encoder_map)
    loss  = ((x_hat - x) ** 2).mean()
    loss.backward()

    for parameter_name, parameter in encoder.named_parameters() :
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), parameter_name
        # With W_Q = 0 the gradient of W_K is zero at the first step (S_lrn is bilinear in W_Q and W_K): only W_Q moves first, then W_K follows.
        if parameter_name != "key_weight" : assert parameter.grad.abs().sum() > 0, f"zero gradient for {parameter_name}"
    for parameter_name, parameter in decoder.named_parameters() :
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), parameter_name

    n_parameters = sum(parameter.numel() for parameter in set(encoder.parameters()) | set(decoder.parameters()))
    print(f"\t{decoder_type} decoder: loss = {loss.item():.3f}, trainable parameters (encoder + decoder) = {n_parameters}")
print("\tOK")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Config

print("Config")

config = acm_config(n_heads = 3, kernel_width_range_deg = (10, 40), coverage_angle_deg = [30.0, 45.0, 60.0], virtual_channel_names = ("Fz", "Cz", "Pz"))
with tempfile.TemporaryDirectory() as tmp_dir :
    path = os.path.join(tmp_dir, "acm.toml")
    config.to_toml(path)
    assert acm_config.from_toml(path) == config

for bad_kwargs in (
    {"n_heads" : 2, "initial_kernel_width_deg" : [10.0, 20.0, 30.0]},
    {"initial_kernel_width_deg" : -1.0},
    {"coverage_angle_deg" : 200.0},
    {"n_heads" : 2, "initial_kernel_width_deg" : [10.0, 20.0], "kernel_width_range_deg" : [10.0, 40.0]},
    {"kernel_width_range_deg" : [40.0, 10.0]},
    {"virtual_channel_names" : ["Cz", "CZ"]},
    {"decoder_type" : "pinv"},
    {"spherical_harmonics_degree" : -1},
) :
    try :
        acm_config(**bad_kwargs)
        raise AssertionError(f"config should reject {bad_kwargs}")
    except ValueError :
        pass

try :
    get_acm_layers(acm_config(virtual_channel_names = ["Cz", "NotAChannel"]))
    raise AssertionError("an unknown virtual channel should raise")
except ValueError :
    pass
print("\tOK")

print("\nAll the ACM checks passed")
