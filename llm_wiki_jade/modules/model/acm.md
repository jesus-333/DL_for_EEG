# `model/acm.py` — Attention-Channel Map (`acm_encoder`, `acm_decoder`)

Source: `src/jade/model/acm.py`

The **Attention-Channel Map (ACM)**: a position-based "virtual headset" that maps an EEG trial recorded with **any montage** (C channels) onto a fixed set of **Q virtual electrodes**, and back. Its purpose is to let a single model process data from different headsets (multi-dataset training with different channel counts). Built from an [`acm_config`](../config/model/acm_cfg.md); used by [`hvEEGNet_V2`](hvEEGNet_V2.md).

**Not a standalone model**: the two layers are components of a larger architecture, so they are **not** in `MODEL_REGISTRY` / `MODEL_CONFIG_REGISTRY`. Build them with `get_acm_layers(config)`.

Theory: `other/notes/channel_map/channel_map.tex` (the "theory notes": positions, kernel, null logit, heads, learned score, decoders, rank conditions, signal-dependent extension). Implementation choices: `other/notes/channel_map/channel_map_implementation.tex` (shapes, tied decoder with padding, initialization as angles). Both have a compiled PDF next to them.

Imports `numpy`, `torch`, `jade.config.model.acm_cfg.acm_config`, and — **lazily**, only when positions are looked up — `mne` (the optional `dataset` extra; `colin27_1005` needs `mne >= 1.13`).

---

## Pipeline

```
X (B, C, T) ──acm_encoder──▶ Y (B, H, Q, T) ──[model]──▶ Ŷ (B, H, Q, T) ──acm_decoder──▶ X̂ (B, 1, C, T)
```

The same channel-mixing matrix is applied at every time sample, so time resolution and units (µV) are preserved. The map depends **only on electrode positions**, never on the signal (the signal-dependent map of the theory notes, Section 6, is not implemented).

## Electrode positions

- `normalize_channel_name(name)` — lower-case, strips an `EEG` prefix (`EEG-Fz`, `EEG Fz`, `EEG_Fz`) and a reference suffix with a separator (`Fz-REF`, `-LE`, `-AR`), maps old 10-20 names (`T3→T7`, `T4→T8`, `T5→P7`, `T6→P8`).
- `fit_sphere(points)` — least-squares sphere (algebraic init + Gauss-Newton on the geometric error).
- `_load_template(template)` (`lru_cache`) — loads an MNE standard montage, fits the sphere to **all** its electrodes, keeps only the centre `o`, projects every electrode to the unit sphere `p = (r - o)/‖r - o‖`. For `colin27_1005` / `standard_1005`: radius 98.5 mm, centre ≈ 16 mm posterior (Figure 1 of the notes). An unknown template name raises `ValueError` with a hint about the MNE version.
- `get_channel_positions(names, template = "colin27_1005", on_missing = "raise")` → `(positions (C, 3) float32, mask (C,) bool)`. `on_missing = "mask"` zeroes the position of a channel absent from the template (EOG, EMG, bipolar…) and sets its mask to False, so it is ignored without removing it from the data.

> **Gotcha — same template on both sides.** Each template is centred on its own fitted sphere, so positions from two templates live in different frames and the cosines would be silently wrong. Prefer the **layer method** `encoder.get_channel_positions(names, on_missing)` (also on the decoder and on `hvEEGNet_V2`), which always uses `config.template`. The module-level function is kept, but its template must then match by hand.

- `real_spherical_harmonics(points, degree)` → `(..., (L+1)^2)`, orthonormal real harmonics ordered by `l` then `m = -l..l`. Written as **polynomials of x, y, z** (`Re/Im (x + iy)^m` times the Legendre polynomial without the `sin^m θ` factor), so they are smooth at the poles — matters when virtual positions are trained (Cz is near the pole; `atan2` would give singular gradients).

## `virtual_electrodes(config)` (`nn.Module`)

Holds the Q virtual positions, initialized from `config.virtual_channel_names` (unknown name → error). `forward()` returns `u = v / ‖v‖` `(Q, 3)`. `v` is an `nn.Parameter` if `learn_virtual_positions`, else a buffer. **Shared** by encoder and decoder when built through `get_acm_layers`.

## `acm_encoder(config, virtual_positions = None)`

Per head `h`, virtual electrode `q`, real electrode `c`:

```
s_qc = κ_q <u_q, p_c>                                   (geometric kernel; κ = exp(η), η trained)
     + <W_Q φ(u_q), W_K φ(p_c)> / sqrt(d)               (only if use_learned_score)
[A | γ] = row-softmax([S + log M  |  b])                 (b = null logit, if use_null_logit)
Y^(h) = A^(h) X
```

- Parameters: `log_concentration` `(H, Q)`, `null_logit` `(H, Q)` (or None), `query_weight` / `key_weight` `(H, d, d_φ)` (per head; `W_Q` init **zero**, `W_K` init `N(0, 1/d_φ)`), plus the virtual positions if learned.
- The mask sets absent channels' logits to `-inf` → exactly zero weight. The null logit is an extra "zero-signal key": rows of `A` sum to `1 - γ`; `γ` (coverage gap) → 1 for a virtual electrode no real electrode covers. Without the null logit, a fully masked trial gives NaN.
- `compute_logits(positions (B', C, 3))` → `(B', H, Q, C)`; `compute_map(positions, mask)` → `(A (B', H, Q, C), γ (B', H, Q))`; `B' = 1` when positions/mask are shared by the batch.
- `forward(x, channel_positions, channel_mask = None, return_map = False)`: `x` is `(B, C, T)` or `(B, 1, C, T)`; positions `(C, 3)` or `(B, C, 3)`; mask `(C,)` or `(B, C)`. Returns `Y (B, H, Q, T)` (heads = depth axis → the next model needs `depth_first_layer = H`), or `(Y, A, γ)` with `return_map`.
- **Positions are an input, not state**: the montage may change per batch or per trial. `A` is recomputed every call — not wasteful: it changes every training step anyway and costs `O(B·H·Q·C)`.

> With `W_Q = 0` the gradient of `W_K` is **zero at the first step** (the learned term is bilinear): only `W_Q` moves first. Expected, not a bug.

## `acm_decoder(config, virtual_positions = None)`

Selected by `config.decoder_type`:

- **`"separate"`** (default, notes §4.1): `B^(h)_cq = softmax_q(κ'^(h) <p_c, u_q>)`, one trainable `log_concentration` per head `(H,)`, no null logit; output `X̂ = (1/H) Σ_h B^(h) Ŷ^(h)`. `compute_map(positions)` → `(B', H, C, Q)`, rows sum to 1. Depends only on positions, so it can decode generated samples.
- **`"tied"`** (notes §4.2): no parameters; `X̂ = Ã⁺ Ŷ̃` with `Ã` = heads stacked `(HQ, C)`, solved with `torch.linalg.lstsq`. **Needs `encoder_map`** (the encoder's `A` for the same trial) in `forward`, so it cannot decode a sample generated from the prior. Exact inverse if `Ã` has full column rank (identity model → `X̂ = X`). The pseudo-inverse **amplifies the errors** of the inner model when `Ã` is ill-conditioned (very smooth kernels) — monitor `tied_map_condition_number(A, mask)` (computed on the existing columns only).

`forward(y_hat (B, H, Q, T), channel_positions, channel_mask = None, encoder_map = None)` → `(B, 1, C, T)` (the jade input shape), **zero on absent channels**.

### Tied decoder with padding (`_augmented_tied_map`, `_tied_decoding`)

Padded channels have **zero columns** in `A`, so `Ã` is rank deficient: `ÃᵀÃ` singular, and the only CUDA `lstsq` driver (`gels`) assumes full rank (garbage/NaN, unstable gradient). Dropping the zero columns does not work in a batch (different masks → different widths). Fix: append `diag(1 - M)` `(C × C)` with a zero target. Padded channel `c` gets the extra equation `X̂_c = 0`; real channels' rows are zero (`0 = 0`). The objective splits into disjoint unknowns, so the solution on real channels is unchanged, padded ones are 0, and the system is full rank with shape `(B, HQ + C, C)` for every trial → one batched `lstsq` call. Proof and figures in `channel_map_implementation.tex` §2.

## Initialization (from the config, given as angles)

`κ = 1/σ²` (σ = `initial_kernel_width_deg` in radians; default 20° → κ ≈ 8.2) and `b = κ cos θ_c` (θ_c = `coverage_angle_deg`, default 45° → b ≈ 5.8). For an isolated real electrode at angle θ: `γ = 1 / (1 + exp(κ (cos θ − cos θ_c)))`, exactly ½ at θ_c whatever κ. On the BCI IV-2a montage the defaults give γ ≈ 0.02 (C1, coinciding), 0.05 (FC5, 21°), 0.14 (AF3, 34°), 0.42 (Fp1, 48°). The decoder κ' defaults to the encoder width of the same head. See [`acm_cfg`](../config/model/acm_cfg.md).

## Factory

`get_acm_layers(config)` → `(encoder, decoder)` sharing one `virtual_electrodes`. `_to_acm_config` accepts an `acm_config` or a dict.

## Shared base `_acm_layer`

Holds `self.config` and the method `get_channel_positions(names, on_missing = "raise")` (template from the config). Both layers inherit from it.

Checked by `test/custom/acm.py` (template fit, spherical harmonics orthonormality, reproduction of Figure 2 of the notes: virtual FC5 on BCI IV-2a → C5 0.346 / FC3 0.325 / C3 0.170, γ = 0.0015; masking/padding; per-trial montages; heads; both decoders incl. exact tied inversion; gradients; config round-trip).
