# `config/model/acm_cfg.py` — `acm_config`

Source: `src/jade/config/model/acm_cfg.py`

Config dataclass of the [Attention-Channel Map](../../model/acm.md): **one config for both layers** (`acm_encoder` and `acm_decoder` must agree on the virtual electrodes and the number of heads). A `model_config` subclass (`name = "acm"`, alias `"attention_channel_map"`), but **not registered** in `MODEL_CONFIG_REGISTRY`: the layers are components, not models (build them with `jade.model.acm.get_acm_layers`). It is the `[acm]` section of [`hvEEGNet_V2_config`](hvEEGNet_V2_cfg.md). Torch-free and mne-free (virtual electrodes are stored by **name**; positions are computed when the layers are built).

## Fields

| Field | Default | Meaning |
|---|---|---|
| `name` | `"acm"` | `"acm"` or `"attention_channel_map"` (lower-cased). |
| `virtual_channel_names` | `VIRTUAL_CHANNEL_NAMES_32` | Names of the Q virtual electrodes (BioSemi 32 / 10-20 layout). `VIRTUAL_CHANNEL_NAMES_64` (BioSemi 64 / 10-10) is the denser alternative. Normalized to a list; duplicates (case-insensitive) rejected. |
| `learn_virtual_positions` | `False` | Train the positions (`u = v/‖v‖`). |
| `template` | `"colin27_1005"` | MNE standard montage (any built-in works). `colin27_1005` needs `mne >= 1.13`; it replaces the deprecated `standard_1005` (same positions). |
| `n_heads` | `1` | H. Output depth of the encoder. |
| `initial_kernel_width_deg` | `20.0` | σ in degrees, κ = 1/σ² (σ in rad). Float, or list of H floats. |
| `kernel_width_range_deg` | `None` | `[σ_min, σ_max]`: head widths spaced **geometrically** (H = 3, `[10, 40]` → 10°, 20°, 40°; H = 1 → geometric mean). Cannot be combined with a list in `initial_kernel_width_deg`. |
| `use_null_logit` | `True` | Add the null logit b (coverage). |
| `coverage_angle_deg` | `45.0` | θ_c in degrees, b = κ cos θ_c. Float or list of H; must be in (0, 180]. |
| `use_learned_score` | `False` | Add the spherical-harmonics attention term (per-head `W_Q`, `W_K`). |
| `spherical_harmonics_degree` | `4` | L (≥ 0); d_φ = (L+1)². |
| `attention_dimension` | `16` | d. |
| `decoder_type` | `"separate"` | `"separate"` or `"tied"` (`DECODER_TYPES`). |
| `decoder_initial_kernel_width_deg` | `None` | σ' of the separate decoder (float or list of H). None → each decoder head starts with the width of the same encoder head. |

## Why angles and not κ / b directly

κ and b are coupled: the largest logit a virtual electrode can get is κ (coinciding electrode), so a fixed b means "no suppression" at large κ and "strong suppression" at small κ. With `b = κ cos θ_c`, an isolated real electrode at θ_c always leaves the virtual one half-suppressed (γ = ½), whatever the width. The old example values of the theory notes (κ = 8, b = 2, i.e. θ_c ≈ 76°) left Fp1 on a motor cap with γ ≈ 0.02 — almost entirely copied from Fz/FC3/FC1. These are **initial** values; κ and b are trained, one per head and virtual electrode.

## Methods / properties

- `n_virtual_channels` (Q), `positional_encoding_dimension` (d_φ).
- `per_head(field)` — expands a float-or-list field to a tuple of H values.
- `initial_kernel_widths()` (applies `kernel_width_range_deg`), `initial_concentrations()`, `initial_null_logits()`, `decoder_initial_concentrations()` — what the layers read at build time.

Validation in `__post_init__`: name, `decoder_type`, non-empty template, names (non-empty strings, no duplicates), bools, positive ints, `spherical_harmonics_degree ≥ 0`, per-head lists of length H, positive widths, range ordering. Lists survive a TOML/JSON round-trip unchanged (tuples are normalized to lists).
