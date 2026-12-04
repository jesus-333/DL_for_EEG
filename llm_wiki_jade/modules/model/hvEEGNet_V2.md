# `model/hvEEGNet_V2.py` — `hvEEGNet_V2` (hvEEGNet + Attention-Channel Map)

Source: `src/jade/model/hvEEGNet_V2.py`

**Experimental** montage-agnostic hierarchical VAE: the unchanged [`hvEEGNet`](hvEEGNet.md) wrapped between the two layers of the [Attention-Channel Map](acm.md).

```
x (B, 1, C, T) ──acm_encoder──▶ y (B, H, Q, T) ──hvEEGNet──▶ ŷ (B, H, Q, T) ──acm_decoder──▶ x_r (B, 1, C, T)
```

Built via [`get_model`](__init__.md) (aliases `hveegnet_v2`, `hveegnet_acm`) from an [`hvEEGNet_V2_config`](../config/model/hvEEGNet_V2_cfg.md). Every ACM option works (heads, learned score, learned virtual positions, separate / tied decoder). The inner hvEEGNet sees the virtual signal: `C = Q`, `depth_first_layer = H` (derived by the config).

**Why experimental** (`task = "experimental"`): its `forward` needs the electrode positions (and a channel mask) of the trials, which neither `jade.training.vae` nor the ELBO know about. [`cross_check_config`](../training/support_training.md) therefore rejects it, and it is trained by the ad-hoc scripts in `training/hvEEGNet_V2/` (see below). The goal of the model is **joint training on several EEG datasets with different montages**; the first planned run is on a single dataset (BCI IV-2a) to compare with standard hvEEGNet.

Imports `torch`, `jade.config.model.get_model_config`, `jade.model.acm.get_acm_layers`, `jade.model.hvEEGNet.hvEEGNet`.

## Attributes

`acm_encoder`, `hveegnet`, `acm_decoder` (encoder and decoder share the virtual positions), `config`.

## Masks

- `channel_mask` `(C,)` / `(B, C)` — channels that **exist** (False = zero-padding of a mixed batch, or a channel absent from the template). Output is zero there.
- `input_mask` — channels the **encoder may see** (default: `channel_mask`). Setting existing channels to False is the hook for the *channel-dropout augmentation* (theory notes §7; not used yet: the training script does not implement it). With the **separate** decoder the dropped channels are still reconstructed; with the **tied** decoder they cannot be (nothing to invert), so the decoder uses `input_mask` and they come out zero — channel dropout only makes sense with the separate decoder.

## Public API

| Method | Returns / does |
|---|---|
| `forward(x, channel_positions, channel_mask=None, input_mask=None, h=None, use_mean=False)` | `(x_reconstructed, mu_list, log_var_list, delta_mu_list, delta_log_var_list, z_list, y, y_reconstructed, encoder_map, coverage_gap)`. The first six elements have hvEEGNet's layout (reconstruction on the **real** montage `(B, 1, C, T)`), so `output[1:5]` feeds `kl_divergence_hierarchical` directly; then the virtual signals `(B, H, Q, T)`, `A (B', H, Q, C)`, `γ (B', H, Q)`. Append-only. |
| `reconstruct(x, channel_positions, channel_mask=None, no_grad=True, use_mean=False)` | `forward(...)[0]`. Does not change train/eval mode. |
| `encode(x, channel_positions, channel_mask=None)` | `hveegnet.encode(acm_encoder(x, ...))` → `(mu_0, log_var_0)`. |
| `generate(channel_positions=None, n_samples=1, z=None, device=None, no_grad=True, h=None)` | hvEEGNet generates virtual signals from the prior; with `channel_positions` the separate decoder maps them onto that montage → `(n, 1, C, T)`; without → `(n, H, Q, T)`. **Tied decoder**: the montage is ignored with a `UserWarning` (there is no encoder map to invert for a generated sample, notes §6.4) and the virtual signals are returned. The same `z` can be decoded on several montages. |
| `get_channel_positions(names, on_missing="raise")` | Positions + mask from the ACM template (see [acm](acm.md)). |

## Training (outside jade: `training/hvEEGNet_V2/`)

Not part of the package on purpose (experimental; `other/` is for source material and analysis, `training/` for run scripts):

- `multi_montage_dataset.py` — concatenates source datasets (any `Dataset` yielding `(trial, label)` or a trial, incl. `Subset`), zero-pads to the largest montage, returns `(x (1, C_max, T), positions (C_max, 3), mask (C_max,), source_index)`. Channels absent from the template are masked with a warning; sources with different `T` are rejected.
- `masked_elbo.py` — `masked_elbo_loss(elbo_config)`: jade's ELBO with the reconstruction computed **only on existing (trial, channel) pairs** (DTW only on those sequences, then summed per trial with `index_add`; MSE/L1 normalized by the number of existing values). Supports `mse`, `l1`, `soft_dtw`, `block_dtw`. **Equal to jade's ELBO when there is no padding** (checked for MSE and SoftDTW), so single-dataset runs compare with hvEEGNet. As in hvEEGNet the DTW is *summed* over channels, so in a mixed batch a trial with more channels weighs more (`dtw_average_channels = true` removes this).
- `training_cycle.py` — mirrors `jade.training.vae.train_model` (same `training_config`, checkpoints, scheduler, KL warm-up, best model on `loss_full_kl`, optional wandb via `wandb_utils`) and logs `validation_recon_loss_<source>` per source dataset when several are mixed. `measure_metrics_during_training` is ignored with a warning.
- `train_hvEEGNet_V2.py` (+ `.sh` SLURM launcher) — `--path_dataset_config` takes one or more TOMLs (loaded, scaled to µV and split like `train_hvEEGNet.py`), T taken from the data. Defaults = the hvEEGNet run. In the `.sh`, several dataset paths go in one quoted argument (`"a.toml b.toml"`), split by the shell.
- `multi_dataset_config.py` — the **multi-dataset config file**: `[common]` (shared keys) + a `[[datasets]]` list, each entry merged with `[common]` (entry wins, a `filter` replaces the common one) into a `dataset_config`; extra key `scale_factor` per dataset (default `--scale_factor`). A classic dataset config is read as a list of one. Template: `training/config/starting_config/dataset/dataset_hvEEGNet_V2.toml` (BNCI2014_001, original split + BNCI2015_004 with `train_sessions = ["0"]`, `test_sessions = ["1"]`; BNCI2014_002 commented: single session, moabb-guessed channel positions). Also understood by `0_prepare_config.py` (checks every entry, saves them complete, keeps the crop) and `other/analysis/hvEEGNet/reconstruct_signal.py` (`--idx_dataset`, same crop).
- **Trial length, `crop_time_samples`** (top-level key of the dataset file, default -1; the trial window is the moabb `interval` of each dataset): positive = crop every trial to that many samples (error if a dataset is shorter); 0 = no crop (lengths must be equal, else a clear error); negative = crop to the shortest dataset. The first samples are kept. With `--overwrite_dataset_config` (passed by the `.sh`) a negative value is replaced in the run's `dataset.toml` by the length used, so `reconstruct_signal.py` can reproduce it (it refuses an unresolved negative value with several datasets). Several dataset files must agree on the value.
- **Units**: MNE / moabb data are in volt, so one scale factor should fit all; the training script prints the std of each dataset after scaling and warns if two differ by more than ×10 (a loader in another unit would otherwise silently dominate or vanish from the loss).
- `check_training_pipeline.py` — smoke test on synthetic data.

> The untrained tied decoder starts with a much larger loss than the separate one (≈ 120k vs 14–20k in the check script): the pseudo-inverse amplifies hvEEGNet's errors. Both are to be compared in real runs.

Checked by `test/custom/hvEEGNet_V2.py` (config derivation and TOML round-trip, experimental task rejected, forward on a batch mixing two montages with an input mask, all ACM options, gradient flow through the channel map, reconstruct / encode / generate, tied-decoder warning).
