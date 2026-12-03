# `config/model/hvEEGNet_V2_cfg.py` — `hvEEGNet_V2_config`

Source: `src/jade/config/model/hvEEGNet_V2_cfg.py`

Config dataclass of [`hvEEGNet_V2`](../../model/hvEEGNet_V2.md), a `model_config` subclass with **`task = "experimental"`** (ClassVar, see [`generic`](generic.md)), registered under `hveegnet_v2` and `hveegnet_acm` in `MODEL_CONFIG_REGISTRY`. Skeleton TOML: `config/default_config/model/hvEEGNet_V2.toml` (loads to exactly `hvEEGNet_V2_config()`); the training starting config is `training/config/starting_config/model/hvEEGNet_V2.toml`.

## A composite (nested) config — the exception to the flat convention

Every other model config is **flat** (e.g. `vEEGNet_config` re-declares the EEGNet fields). This one composes two existing configs as TOML sections, so each block is defined in exactly one place and the file stays readable:

| Field | Type | Section |
|---|---|---|
| `name` | `str`, default `"hveegnet_v2"` | top level (`"hveegnet_v2"` / `"hveegnet_acm"`) |
| `acm` | [`acm_config`](acm_cfg.md) | `[acm]` |
| `hveegnet` | [`hvEEGNet_config`](hvEEGNet_cfg.md) | `[hveegnet]` (+ `[hveegnet.pooling]`) |

## Derived fields (always overwritten)

The inner hvEEGNet sees the virtual signal, so these fields of `[hveegnet]` (`DERIVED_HVEEGNET_FIELDS`) are **derived from `[acm]`** and overwritten whatever the file says (contradictions are overwritten, not rejected):

- `C = Q` (number of virtual electrodes),
- `depth_first_layer = H` (heads = input depth),
- `c_kernel_2 = (Q, 1)` (spatial filter over all virtual electrodes),
- `input_size = (1, H, Q, T)`.

`T` stays in `[hveegnet]` (a property of the data). A file therefore only needs `T` in that section.

**Ordering detail (`_derive_hveegnet_config`)**: the derived values are written into the `[hveegnet]` *dict* **before** `hvEEGNet_config` is built, because `hvEEGNet_config` validates its geometry on construction (`input_size` must agree with `C`, `T`, …) — building it first with the file's values would fail on any file that omits the derived fields. Hence the overridden `from_dict` passes both sections to the constructor as raw dicts (instead of the default `generic_config.from_dict`, which promotes nested configs first), and `__post_init__` promotes `[acm]` then derives and builds `[hveegnet]`. An already-built `hvEEGNet_config` is converted with `to_dict()` and rebuilt the same way.

> The derivation runs at construction: changing `config.acm.n_heads` on an existing object does **not** update `config.hveegnet` — build a new config (e.g. `dataclasses.replace`).

This is the pattern for future composite models: derived / constrained parameters are set automatically by the dataclass, never typed twice by the user.
