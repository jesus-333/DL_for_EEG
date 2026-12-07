# hvEEGNet V2: code map

How the files and functions of hvEEGNet V2 (hvEEGNet + Attention-Channel Map) are connected.
Only the connections, not the details: for the math see `../channel_map/channel_map.pdf`, for the implementation choices `../channel_map/channel_map_implementation.pdf`, for each file its page in `llm_wiki_jade/`.

The same diagrams, drawn in TikZ on landscape pages, are in `code_map.tex` (compile with `latexmk -pdf code_map.tex`).

The diagrams are Mermaid: they render on GitHub, in VS Code (built-in preview in recent versions, otherwise the extension "Markdown Preview Mermaid Support") and in Obsidian.

Reading order suggested: 1 → 2 → 3 → 4 → 5 → 6.

| # | View | Question it answers |
|---|---|---|
| 1 | [Files](#1-files-and-imports) | Which files exist and who imports whom |
| 2 | [Launch and training pipeline](#2-launch-and-training-pipeline) | What runs, in which order, from `sbatch` to the saved weights |
| 3 | [Config](#3-config) | How the nested config is built and which fields are derived |
| 4 | [Model](#4-model-construction-and-forward) | How the model is built and what `forward` calls |
| 5 | [Electrode positions](#5-electrode-positions) | Where the positions and the masks come from |
| 6 | [Loss](#6-masked-elbo) | How the masked ELBO reuses jade |

---

## 1. Files and imports

Arrow `A --> B` = A imports / uses B. Grey boxes are existing jade modules reused unchanged.

```mermaid
flowchart LR
    subgraph SCRIPTS["Scripts (training/ and other/)"]
        launch["training/0_launch_sbatch_single_training.sh"]
        prepare["training/0_prepare_config.py"]
        sh["training/hvEEGNet_V2/train_hvEEGNet_V2.sh"]
        reconstruct["other/analysis/hvEEGNet/reconstruct_signal.py"]
    end

    subgraph ADHOC["Ad-hoc training (training/hvEEGNet_V2/)"]
        train["train_hvEEGNet_V2.py"]
        cycle["training_cycle.py"]
        melbo["masked_elbo.py"]
        mmd["multi_montage_dataset.py"]
        mdc["multi_dataset_config.py"]
        check["check_training_pipeline.py"]
    end

    subgraph JADE_NEW["jade: new files"]
        v2["model/hvEEGNet_V2.py"]
        acm["model/acm.py"]
        v2cfg["config/model/hvEEGNet_V2_cfg.py"]
        acmcfg["config/model/acm_cfg.py"]
    end

    subgraph JADE_OLD["jade: reused"]
        hv["model/hvEEGNet.py"]
        hvcfg["config/model/hvEEGNet_cfg.py"]
        dscfg["config/dataset.py"]
        moabb["dataset/moabb_dataset.py"]
        sloss["training/custom_loss_function/support_loss.py"]
        elbo["training/custom_loss_function/elbo.py"]
        stra["training/support_training.py"]
        wandbu["training/wandb_utils.py"]
    end

    launch --> prepare
    launch --> sh
    sh --> train
    prepare --> mdc
    reconstruct --> mdc
    reconstruct --> v2

    train --> mdc
    train --> moabb
    train --> mmd
    train --> v2cfg
    train --> v2
    train --> cycle
    cycle --> melbo
    cycle --> stra
    cycle --> wandbu
    check --> cycle
    check --> mmd
    melbo --> sloss
    melbo --> elbo
    mmd --> acm
    mdc --> dscfg

    v2 --> acm
    v2 --> hv
    v2cfg --> acmcfg
    v2cfg --> hvcfg
    acm --> acmcfg

    classDef reused fill:#e8e8e8,stroke:#888,color:#333
    class hv,hvcfg,dscfg,moabb,sloss,elbo,stra,wandbu reused
```

Registries (not drawn): `jade.model.MODEL_REGISTRY` and `jade.config.model.MODEL_CONFIG_REGISTRY` map `hveegnet_v2` / `hveegnet_acm` to `hvEEGNet_V2` / `hvEEGNet_V2_config`. `acm_config` is **not** registered (it is a component, not a model). `support_training.cross_check_config` rejects the `experimental` task, so `jade.training.vae` refuses this model: that is why the ad-hoc training folder exists.

Tests: `test/custom/acm.py` (ACM alone) and `test/custom/hvEEGNet_V2.py` (model + config). `check_training_pipeline.py` is the smoke test of the training folder, on synthetic data.

---

## 2. Launch and training pipeline

What happens, in order, when a run is launched. Boxes with `( )` are functions.

```mermaid
flowchart TD
    launch["0_launch_sbatch_single_training.sh<br/>choose model, dataset, loss, optimizer ..."]
    prepare["0_prepare_config.py<br/>check every config, save the run folder<br/>dataset.toml, model.toml, training.toml"]
    sh["train_hvEEGNet_V2.sh<br/>SLURM job, export NUMBA_CUDA_USE_NVIDIA_BINDING=1"]
    train["train_hvEEGNet_V2.py"]

    launch --> prepare --> sh --> train

    subgraph DATA["Data (per dataset; the crop uses all of them)"]
        load["load_dataset_config_file()<br/>multi_dataset_config.py<br/>list of (dataset_config, scale_factor)"]
        get["moabb_dataset.get_dataset()<br/>train / test EEG_Dataset<br/>(split by session names or random)"]
        scale["data *= scale_factor<br/>std check across datasets"]
        crop["crop to crop_time_samples<br/>(default: the shortest dataset)<br/>written back in the run dataset.toml"]
        split["random_split()<br/>train / validation"]
        load --> get --> scale --> crop --> split
    end

    concat["multi_montage_dataset(...)<br/>pad to C_max, positions, masks<br/>item = (x, positions, mask, source_index)"]

    subgraph MODEL["Model"]
        cfg["hvEEGNet_V2_config.from_dict()<br/>T from the data"]
        model["hvEEGNet_V2(config)"]
        cfg --> model
    end

    train --> DATA
    split --> concat
    train --> MODEL

    subgraph CYCLE["training_cycle.train_model()"]
        setup["get_dataloader, get_optimizer, get_lr_scheduler<br/>(jade support_training)<br/>masked_elbo_loss(training_config.loss)"]
        epoch_loop["for each epoch:<br/>loss.set_epoch (KL warm-up)"]
        te["train_epoch()<br/>model(x, positions, mask)<br/>loss(output, x, mask)<br/>backward, step"]
        ve["validation_epoch()<br/>same, no grad<br/>+ reconstruction per source dataset"]
        save["save model_k / model_BEST / model_END<br/>log to wandb (optional)"]
        setup --> epoch_loop --> te --> ve --> save
        save -.->|"next epoch"| epoch_loop
    end

    concat --> CYCLE
    model --> CYCLE
```

`0_launch_sbatch_single_training.sh` (and `0_launch_sbatch_multi_training.sh`) and `0_prepare_config.py` are shared with the other models; only the multi-dataset branch of `0_prepare_config.py` is specific to V2.

---

## 3. Config

One TOML with two sections. The user writes `[acm]` and only `T` (+ the non-geometric options) in `[hveegnet]`: the geometry of the inner hvEEGNet is derived.

```mermaid
flowchart TD
    toml["model.toml<br/>name = hveegnet_v2<br/>[acm] ...<br/>[hveegnet] T, ...<br/>[hveegnet.pooling] ..."]
    fromdict["hvEEGNet_V2_config.from_dict()<br/>passes the two sections as raw dicts"]
    post["hvEEGNet_V2_config.__post_init__()"]
    acmcfg["acm_config(**[acm])<br/>validation, angles to concentrations<br/>initial_concentrations(), initial_null_logits() ..."]
    derive["_derive_hveegnet_config(hveegnet_dict, acm)<br/>C = Q (virtual electrodes)<br/>depth_first_layer = H (heads)<br/>c_kernel_2 = (Q, 1)<br/>input_size = (1, H, Q, T)"]
    hvcfg["hvEEGNet_config(**derived dict)<br/>its own validation"]
    out["hvEEGNet_V2_config<br/>.acm  .hveegnet"]

    toml --> fromdict --> post
    post --> acmcfg
    acmcfg --> derive
    post --> derive
    derive --> hvcfg
    acmcfg --> out
    hvcfg --> out
```

The derived values are written into the dict **before** `hvEEGNet_config` is built, because `hvEEGNet_config` checks its geometry when it is created.

---

## 4. Model: construction and forward

### 4a. Construction

```mermaid
flowchart LR
    cfg["hvEEGNet_V2_config"]
    v2["hvEEGNet_V2.__init__()"]
    layers["get_acm_layers(config.acm)"]
    ve["virtual_electrodes<br/>Q positions on the sphere<br/>(parameter or buffer)"]
    enc["acm_encoder"]
    dec["acm_decoder<br/>separate or tied"]
    hv["hvEEGNet(config.hveegnet)<br/>unchanged"]

    cfg --> v2
    v2 --> layers
    layers --> ve
    layers --> enc
    layers --> dec
    ve -.->|"shared"| enc
    ve -.->|"shared (separate only)"| dec
    v2 --> hv
```

### 4b. Forward

`hvEEGNet_V2.forward(x, channel_positions, channel_mask, input_mask)`. Shapes: `B` trials, `C` real channels, `H` heads, `Q` virtual electrodes, `T` time samples.

```mermaid
flowchart TD
    x["x (B, 1, C, T)<br/>positions (B, C, 3), mask (B, C)"]

    subgraph ENC["acm_encoder.forward()"]
        prep_e["_prepare_positions_and_mask()"]
        cmap["compute_map()"]
        logits["compute_logits()<br/>kappa * cos(angle)<br/>+ learned score (optional)"]
        sh_e["real_spherical_harmonics()<br/>(learned score only)"]
        vpos_e["virtual_electrodes()"]
        softmax["masked softmax + null logit<br/>A (B, H, Q, C), gamma (B, H, Q)"]
        mix["y = A x"]
        prep_e --> cmap --> logits
        logits --> vpos_e
        logits --> sh_e
        logits --> softmax --> mix
    end

    y["y (B, H, Q, T)"]
    hv["hvEEGNet.forward(y)<br/>encoder, 3 latent levels, decoder"]
    yr["y_reconstructed (B, H, Q, T)<br/>+ mu, log_var, deltas, z"]

    subgraph DEC["acm_decoder.forward()"]
        prep_d["_prepare_positions_and_mask()"]
        choice{"decoder_type"}
        sep["separate:<br/>compute_map() with kappa'<br/>x = A' y, mean over heads"]
        tied["tied:<br/>_tied_decoding()<br/>_augmented_tied_map()<br/>least squares with A of the encoder"]
        prep_d --> choice
        choice --> sep
        choice --> tied
    end

    xr["x_reconstructed (B, 1, C, T)<br/>0 on the absent channels"]

    x --> ENC --> y --> hv --> yr --> DEC --> xr
    softmax -.->|"A (tied decoder only)"| tied
```

Output tuple of `forward`: `(x_reconstructed, mu_list, log_var_list, delta_mu_list, delta_log_var_list, z_list, y, y_reconstructed, encoder_map, coverage_gap)`. The first six have the layout of hvEEGNet, so the KL code of jade works on them unchanged.

Other methods: `reconstruct()` = `forward()[0]`; `encode()` = `acm_encoder` + `hvEEGNet.encode`; `generate()` = `hvEEGNet.generate` + (separate decoder only) `acm_decoder` on the requested montage.

---

## 5. Electrode positions

```mermaid
flowchart TD
    names["channel names of a dataset<br/>(EEG_Dataset.ch_list)"]
    gcp["get_channel_positions(names, template, on_missing)<br/>acm.py"]
    norm["normalize_channel_name()<br/>strip EEG / -REF, T3 to T7 ..."]
    tmpl["_load_template(template)  (cached)<br/>mne.channels.make_standard_montage"]
    fit["fit_sphere()<br/>center + radius, project to unit sphere"]
    out["positions (C, 3), mask (C,)<br/>mask False = not in the template"]

    names --> gcp
    gcp --> norm
    gcp --> tmpl --> fit
    gcp --> out

    mmd["multi_montage_dataset.__init__()<br/>once per source dataset"]
    layer["_acm_layer.get_channel_positions()<br/>uses config.template"]
    model["hvEEGNet_V2.get_channel_positions()"]
    recon["reconstruct_signal.py"]

    mmd --> gcp
    layer --> gcp
    model --> layer
    recon --> model
```

Two masks travel with the data:

- `channel_mask`: which channels **exist** (False = padding of a mixed batch, or a channel missing from the template). Made by `multi_montage_dataset`, used by the decoder output and by the loss.
- `input_mask`: which channels the **encoder may see** (default = `channel_mask`). The hook for channel dropout (not implemented yet).

---

## 6. Masked ELBO

`masked_elbo.py` copies the structure of jade's ELBO, but computes the reconstruction only on the channels that exist.

```mermaid
flowchart LR
    out["model output<br/>+ x + channel_mask"]
    fwd["masked_elbo_loss.forward()"]
    rec["reconstruction_loss(x_r, x, mask)<br/>keep only the existing (trial, channel) pairs"]
    dtw["support_loss.dtw_reconstruction_loss<br/>soft_dtw / block_dtw<br/>(dtw-loss-functions, numba)"]
    mse["mse / l1<br/>normalized by the number of existing values"]
    kl["support_loss.kl_divergence_hierarchical()<br/>on output[1:5]"]
    w["support_loss.compute_kl_weight()<br/>KL warm-up, via set_epoch()"]
    terms["elbo_terms<br/>(jade elbo.py)"]

    out --> fwd
    fwd --> rec
    rec --> dtw
    rec --> mse
    fwd --> kl
    w --> fwd
    fwd --> terms
```

With no padding and no missing channel, the masked ELBO is equal to jade's ELBO, so a single-dataset run compares with hvEEGNet.
