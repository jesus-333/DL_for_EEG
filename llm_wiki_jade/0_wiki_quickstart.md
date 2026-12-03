# `jade` Wiki — Quickstart (READ THIS FIRST)

> This is the entry point of the `jade` wiki. It exists so that a future session can understand the codebase **without re-reading the source from scratch**. Read this page first, every time. Then read the relevant *module* quickstart. Only open a per-file page (or the actual `.py`) when you need field-level detail for a specific task.

## What is `jade`?

`jade` — **J**ust **A**nother **D**eep-learning **E**EG package — is a personal research library for deep learning on EEG signals. Both the PyPI distribution name and the importable package name are `jade`; the code lives under `src/jade/` (a standard *src-layout*, wired up in `pyproject.toml` via hatchling). The project is at version `0.0.1` and is actively evolving.

The library is organized around a clean separation of concerns: **describe** a run with serializable config objects, **prepare** data, **define** a model, and **run** training — each in its own module.

## How to use this wiki (reading protocol)

1. **Always start here** (`0_wiki_quickstart.md`).
2. Then read the **module quickstart** for the area you're touching: `modules/<module>/0_module_quickstart.md`. That alone should give you a working mental model of the module.
3. Need the list of files in a module? Read its `modules/<module>/0_module_index.md`.
4. **Only if** you need exhaustive detail about a specific file (every function, parameter, gotcha) open `modules/<module>/<file>.md` — and, if still needed, the `.py` itself. These per-file pages are *complementary* to the source, not a replacement.
5. Submodules mirror this structure recursively (e.g. `modules/config/optimizers/0_module_quickstart.md`, `modules/model/pooling_1d/0_module_quickstart.md`).

**Coding style**: all code in `jade` follows the author's conventions documented in [`coding_style_instructions_ENG.md`](coding_style_instructions_ENG.md). Read it before writing or editing any code (dividers, spacing around `:`/`=`, snake_case everywhere, numpydoc docstrings with sphinx cross-references, extensive in-function comments, `z` spelling, etc.).

## Repository layout (what the wiki covers)

```
src/jade/                 <- the package (this wiki documents everything under here)
  __init__.py
  cli/                    <- thin command-line interface: console scripts that wrap existing jade code
  config/                 <- dataclass-based configuration objects (+ optimizers/, lr_schedulers/, loss_functions/, model/ subpackages; default_config/ = commented TOML skeletons shipped as package data)
  dataset/                <- download / preprocess / torch Dataset wrapping (moabb + MNE)
  model/                  <- torch EEG models (EEGNet, EEGConformer, ShallowFBCSPNet, Deep4Net, TIDNet) + vEEGNet (a VAE) + pooling_1d/ anti-aliasing research subpackage
  training/               <- config-driven training loops (classification + generative), metrics, custom losses, optional wandb
other/antialiased_pooling_theory.pdf   <- background theory for pooling_1d
```

Everything outside `src/jade/` (notably anything under `test/` and secondary experiments) is **out of scope** for this wiki.

## The five modules at a glance

| Module | Purpose | Read | Public API highlights |
|---|---|---|---|
| **cli** | Thin command-line interface: exposes existing `jade` functionality as console scripts (declared in `[project.scripts]`). Entry points do argparse only and delegate to thematic implementation files; adds no new behavior (one small, documented exception in `wandb.py`). | [modules/cli/0_module_quickstart.md](modules/cli/0_module_quickstart.md) | `download-dataset-moabb` → `download_dataset_moabb` (wraps `jade.dataset.download_dataset`); `create-default-config` → `default_config` (copies the skeleton TOML tree); `download-project-runs-metrics` → `download_project_runs_metrics` (exports a wandb project's run metrics to JSON via `wandb.Api`) |
| **config** | Validated, (de)serializable dataclasses that *describe* a run (dataset, optimizer, scheduler, loss, dataloader, wandb, training, **and now models**). Data + validation only; imports no torch/moabb/mne/wandb. | [modules/config/0_module_quickstart.md](modules/config/0_module_quickstart.md) | `training_config`, `dataset_config`, `filter_config`, `dataloader_config`, `wandb_training_config`; `*_config` families + `get_optimizer_config` / `get_lr_scheduler_config` / `get_loss_config` / `get_model_config` / `get_pooling_config` + registries (incl. `model/`: `EEGNet_config`, `EEGConformer_config`, `ShallowFBCSPNet_config`, `Deep4Net_config`, `TIDNet_config`, the pooling config family) |
| **dataset** | Data management: download public EEG (moabb), preprocess (optional filter + resample) / epoch (MNE), wrap as torch `Dataset`, plus time/freq inspection plots. Train/test split via moabb session names or a seeded random partition. | [modules/dataset/0_module_quickstart.md](modules/dataset/0_module_quickstart.md) | `EEG_Dataset`, `EEG_Dataset_ChWi`; `download_dataset`, `get_dataset`, `create_train_test_split_indices` (lazy moabb/mne) |
| **model** | torch EEG models (EEGNet family, EEG Conformer, the two Schirrmeister 2017 ConvNets, TIDNet) **plus** a self-contained research subpackage on anti-aliased 1D pooling. | [modules/model/0_module_quickstart.md](modules/model/0_module_quickstart.md) | `get_model` / `MODEL_REGISTRY` (now config-instance driven); `EEGNet`, `EEGNet_Classifier` (consume an `EEGNet_config`); `EEGConformer`, `EEGConformer_Classifier` (convolutional transformer, consume an `EEGConformer_config`, patch-embedding pooling supports `pooling_1d`); `ShallowFBCSPNet`, `Deep4Net`, `TIDNet` (+ their `_Classifier`, jade-native re-implementations whose pooling stages support `pooling_1d`); `braindecode_pooling_wrapper` (swap a braindecode model's pooling for the `pooling_1d` operators); `pooling_1d` (`get_pooling_layer`, avg/blur/max/sinc/dwt) |
| **training** | Config-driven orchestration of the training loop, for **two objectives** (classification and generative/VAE); metrics; the custom losses; optional wandb run + model artifact. | [modules/training/0_module_quickstart.md](modules/training/0_module_quickstart.md) | `train` (builds the model from a `model_config`), `train_model` (trains a prebuilt model), and their wandb counterparts `wandb_train` / `wandb_train_model`; `train_epoch_function`, `validation_epoch_function`; `test`; `setup_logging` (opt-in logger setup); `support_training` (incl. `cross_check_config`), `metrics` |

## End-to-end mental model (how a run flows)

```
        ┌──────────────┐        describes           ┌───────────────┐
        │ jade.config  │ ─────────────────────────▶ │ everything     │
        │ (dataclasses)│                            │ below reads it │
        └──────────────┘                            └───────────────┘
                │                                            │
   dataset_config (+ optional filter_config)   training_config             model_config
                │                    (+ optimizer/scheduler/loss/dataloader/wandb)  (e.g. EEGNet_config)
                ▼                                            │                            │
     jade.dataset: download → optional filter/epoch (MNE)   │                            │
                → EEG_Dataset  [trials, 1, channels, time]  │        jade.model.get_model(model_config) ─▶ nn.Module
                │                                            │                            │  (e.g. EEGNet_Classifier)
                └──────────────┐              ┌─────────────┴──────────────┬─────────────┘
                               ▼              ▼                            ▼
        jade.training.{classifier|vae}.train(training_config, model_config, train_dataset, validation_dataset)
                   • cross_check_config(training_config, model_config) (loss ↔ use_softmax, loss ↔ task), then get_model, then train_model
                   • support_training turns config → torch optimizer/scheduler/loss/DataLoader (dispatch on `name`)
                   • loops epochs: train_epoch_function / validation_epoch_function
                   • metrics (torchmetrics for a classifier, reconstruction error for a VAE); logging via logging (NullHandler)
                   • optional wandb_train / wandb_train_model wrappers (all in wandb_utils): wandb run + model Artifact; test() for evaluation
```

Pick the cycle that matches the model: `classifier` for a `*_Classifier` with a `cross_entropy` / `nll` loss, `vae` for `vEEGNet` with the `elbo` loss. The pairing is checked, so a mistake fails before anything is built.

The linchpin is **`jade.training.support_training`**: it is the *only* place where config dataclasses become live torch objects (optimizer, LR scheduler, loss, DataLoader), dispatching on each config's `name` discriminator.

## Cross-cutting conventions (true across modules)

- **Registry + `get_*` factory pattern.** Interchangeable implementations are selected by a lowercase string `name`/`pooling_type`: a `*_REGISTRY` dict maps the name to a class, and a `get_*` factory builds it. Used for the runtime models (`MODEL_REGISTRY`/`get_model` — now driven by a `model_config` instance, selecting on `config.name`), pooling layers (`POOLING_REGISTRY`/`get_pooling_layer`), and the config families: optimizer/scheduler/loss **and now model** (`MODEL_CONFIG_REGISTRY`/`get_model_config`) and pooling (`POOLING_CONFIG_REGISTRY`/`get_pooling_config`). Config factories are idempotent (a built config passes through) and dict promotion never mutates the caller's dict.
- **Configs are dataclasses rooted at `generic_config`** with recursive `to_dict`/`from_dict`/`to_toml`/`from_toml`/`to_json`/`from_json`. `from_dict` ignores unknown keys; nested dicts are promoted to the right dataclass on load; validation happens in `__post_init__` (raises `ValueError`). `print(config)`/`str(config)` give a pretty multi-line layout (one field per line, nested configs indented further); `repr(config)` stays the compact single line.
- **Optional heavy deps are imported lazily.** `moabb`/`mne` (the `dataset` extra) are pulled in only when the moabb loader is actually used (PEP 562 `__getattr__`); `wandb`/`psutil`/`scipy` are imported lazily where used. So `import jade.dataset` / `import jade.training` stay light.
- **Logging, not prints.** `training` attaches a `logging.NullHandler` to its package logger (library best practice); each module logs via `logging.getLogger(__name__)`, with INFO gated by a `print_var` flag. Users who don't set up their own logger can call the opt-in `jade.training.setup_logging()` ([`logging_utils`](modules/training/logging_utils.md)) to configure a root logger (console + optional file) in one call.
- **Tensor shape contract.** `EEG_Dataset` yields `[trials, 1, channels, time]` for `Conv2d`-style EEGNet; the channel-wise `EEG_Dataset_ChWi` yields `[(trials·channels), 1, time]` for a `Conv1d` autoencoder.

## Dependencies & install

- Core (`pyproject.toml`): `numpy`, `matplotlib`, `pandas`, `toml`, `torch`, `torchvision`, `torchmetrics`.
- Optional extras: `extra` → `dtw-loss-functions`, `wandb`; `dataset` → `mne`, `moabb`; `braindecode` → `braindecode` (only for `jade.model.braindecode_pooling_wrapper`, imported lazily).
- Build backend: `hatchling`; wheel points at `src/jade` (exposes top-level import `jade`).
- Console scripts: declared in `[project.scripts]` and implemented by the `cli` module. Currently `download-dataset-moabb` (→ `jade.cli.cli:download_dataset_moabb`), `create-default-config` (→ `jade.cli.cli:default_config`) and `download-project-runs-metrics` (→ `jade.cli.cli:download_project_runs_metrics`, needs the `extra`/`wandb`). `create-default-config` needs the TOML skeletons under `config/default_config/` to ship as package data — guaranteed by a `force-include` in `pyproject.toml`.

## Known WIP / gotchas to keep in mind

- **Models are now config-driven.** `config.model` provides `EEGNet_config`, `EEGConformer_config`, `ShallowFBCSPNet_config`, `Deep4Net_config`, `TIDNet_config` (and the pooling config family); `get_model` takes a `model_config` instance (or a dict promoted via `get_model_config`) and selects the class on `config.name`. The old `get_model({"model_name": ...})` dict key is gone — the discriminator is `name`. Every model and its `_Classifier` wrapper reads the dataclass attributes directly.
- **`train` vs `train_model` (and their wandb twins).** `train(training_config, model_config, …)` is the standard entry point: it cross-checks the configs, builds the model with `get_model`, then delegates to `train_model(training_config, model, …)` (which trains an already-built model). `wandb_train` mirrors `train` and delegates to `wandb_train_model`, which mirrors `train_model` and wraps it in a wandb run. All four accept **config dataclass instances only** (no dict promotion). `cross_check_config` (in `support_training`) enforces the loss ↔ `use_softmax` coupling and the class-weight ↔ `n_classes` match.
- **`aEEGNet.py` is an attention variant and a WIP stub** with a real bug: `channels_attention_head` subclasses `torch.nn.module` (lowercase — should be `nn.Module`). It is *not* about anti-aliasing.
- **`model/support_models.py` is an empty TODO placeholder.**
- **`pooling_1d` is wired into EEGNet** via the `[pooling]` section of `EEGNet_config` and `support_functions.get_multichannel_pooling` (channel-wise `*_multichannel` wrappers). `pooling_type='default'` keeps the classic `nn.AvgPool2d`. The subpackage is still standalone and self-testable (`python -m jade.model.pooling_1d`).
- **`pooling_1d` also runs on braindecode models** via [`braindecode_pooling_wrapper`](modules/model/braindecode_pooling_extension.md) (`get_model` alias `braindecode`): it builds a braindecode model and swaps each pooling layer for a jade operator of the **same decimation factor**. braindecode is the optional `braindecode` extra, imported lazily. Two gotchas: the model params are a raw `model_kwargs` dict (braindecode validates them, not `jade.config`); and an **overlapping** pool (ShallowFBCSPNet) changes the pooled length, so the wrapper re-sizes the trailing classifier with a dummy forward (non-overlapping models like EEGNet/Deep4Net are shape-preserving). Checked by `test/custom/braindecode_pooling.py`. Note that [`ShallowFBCSPNet`](modules/model/ShallowFBCSPNet.md), [`Deep4Net`](modules/model/Deep4Net.md) and [`TIDNet`](modules/model/TIDNet.md) now also exist as **jade-native** models, which is the preferred route for those three (no optional dependency, validated hyper-parameters, per-stage pooling control); the wrapper remains the way to run the ablation on any *other* braindecode model.
- **`batch_size` lives in `training_config`, not `dataloader_config`** (it's shared by all loaders).
- **Skeleton *option* files are header-less.** The per-option default configs (optimizer / loss / lr_scheduler / filter / wandb under `config/default_config/`) ship **without** their `[section]` header, so `toml.load` returns them flat and they can be nested directly under the parent config's key (`training_config_dict['loss'] = toml.load('nll.toml')`) or pasted under the matching `[section]` in a main file. The **main** skeletons (`training_clf.toml`, `dataset.toml`, `EEGNet.toml`) keep their inline sections (loaded whole via `from_toml`). Keeping a header on an option file re-nests it a level too deep and raises `unknown loss name ''` (or the optimizer/scheduler equivalent). See [cli/default_config.md](modules/cli/default_config.md#option-files-are-header-less-no-section).
- **Loss ↔ model softmax coupling**: `cross_entropy_config` expects logits (`use_softmax=False`); `nll_config` expects log-probs (`use_softmax=True`). Mismatch applies `log_softmax` twice or not at all.
- **Two training objectives are implemented.** `jade.training.classifier` (classification) and `jade.training.vae` (generative), with the same four entry points and the same signatures. A federated-learning submodule is anticipated in docstrings but absent. The classification entry points keep their plain names in `jade.training`; the generative ones are exported with a `vae_` prefix, and the preferred style for new code is the module-qualified call (`from jade.training import vae` then `vae.train_model(...)`).
- **`vEEGNet` is the first generative model.** Its `forward` returns `(x_reconstructed, mu, log_var, z)` rather than class scores, it has `reconstruct` / `generate` instead of `classify`, and its config sets `task = "generative"` (a `ClassVar`, so it never serializes) which makes `cross_check_config` reject a classification loss. The classification branch of the original paper is deliberately out of scope, so `veegnet_classifier` is **not** a registered name — the slot is reserved. Its decoder sizes each upsampling from the shape measured at build time, not from the pooling factor, because upsampling by the factor returns 992 samples for a 1000-sample trial with the default factors.
- **Experimental models (`task = "experimental"`).** Some models need an ad-hoc training procedure that is not in `jade.training`; their config declares `task = "experimental"` (one of `MODEL_TASKS` in `config/model/generic.py`) and `cross_check_config` always rejects them. The first one is [`hvEEGNet_V2`](modules/model/hvEEGNet_V2.md): hvEEGNet wrapped in the [Attention-Channel Map](modules/model/acm.md) (a montage-agnostic virtual headset, theory in `other/notes/channel_map/`), whose forward needs the electrode positions and a channel mask. It is trained by `training/hvEEGNet_V2/` (multi-montage dataset, masked ELBO, its own training cycle), deliberately outside the package. Its config is the first **composite** one (`[acm]` + `[hveegnet]` sections, the inner geometry derived automatically). The ACM layers are components: exported by `jade.model` but not registered.
- **Custom losses live in `jade.training.custom_loss_function`, their configs in `jade.config.loss_functions`.** The ELBO has no `torch.nn` counterpart so it is implemented in `training`, but its `elbo_config` must be in `LOSS_CONFIG_REGISTRY` to be loadable from a `[loss]` TOML section — and `jade.config` stays torch-free. `get_loss_function` dispatches to it with a function-local import.
- **All the wandb code lives in `jade.training.wandb_utils`**, so neither training cycle imports `wandb`. `run_training_with_wandb` takes the training function as its first argument, which is how one implementation serves both cycles while `wandb_train_model` keeps its public signature.

## Full wiki index

See [`0_wiki_index.md`](0_wiki_index.md) for the complete file tree of this wiki with links.
