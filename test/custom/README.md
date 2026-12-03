Custom scripts not intended for `pytest` but to be run in a python terminal (e.g. `ipython`).

The purpose is to run the script and inspect/analyzed the created objects/data.
`pytest` should be used to ensure everything works/compiles without bugs or serious errors. These scripts are intended for hands-on testing/experimenting with jade's various features.

All this scripts required `jade` to be installed. First of all you need `hatchling`. You can easily install it through the command
```
pip install hatchiling
```

After that, to install `jade`, from the root of the repository (where the `src` folder is) run the following command.
```
hatchling build && pip install -e .
```

# List of files
- [`./moabb_dataset_download_and_visualization.py`](moabb_dataset_download_and_visualization.py) : 
    - Download a dataset inside the moabb colection
    - Create an istance of the `EEG_Dataset` class (see the file `dataset_time.py` inside `jade` source code) 
    - Visualize a random sample from the dataset
- [`./vEEGNet.py`](vEEGNet.py) :
    - Build a `vEEGNet` (the variational autoencoder) through `get_model`, for both latent mappings
    - Check that the reconstruction has **exactly** the shape of the input over a sweep of awkward geometries (a number of time samples that no pooling factor divides, a disabled pooling stage, a spatial kernel shorter than the number of channels)
    - Check the reparametrization trick, `reconstruct` / `generate`, the gradient flow with the ELBO, every `pooling_1d` operator, the config round-trip and the guards
- [`./vEEGNet_creation_and_training.py`](vEEGNet_creation_and_training.py) :
    - Create a `vEEGNet` and synthetic data of shape `[N x 1 x C x T]`
    - Train it for a few epochs with the ELBO and a linear KL warm-up (`jade.training.vae`)
    - Check that every term of the loss and both reconstruction metrics are tracked, that the KL weight ramps as expected, that the reconstruction error decreases and that the checkpoints are written
- [`./hvEEGNet.py`](hvEEGNet.py) :
    - Build an `hvEEGNet` (the hierarchical variational autoencoder) through `get_model` and check its output (reconstruction, three latent spaces, two posterior shifts)
    - Check that the reconstruction has **exactly** the shape of the input over a set of geometries, and the `pooling_1d` operators
    - Check the latent mappings (convolutional / linear / LoRA), the extra decoder input `h` and the DTW reconstruction terms of the ELBO
    - Check the hierarchical KL against the general Gaussian KL, the helpers (`reconstruct`, `reconstruct_ignoring_latent_spaces`, `generate`), a training step, the config round-trip and the guards
    - Train it for a few epochs on synthetic data with `jade.training.vae`
- [`./EEG_Dataset_lazy_load.py`](EEG_Dataset_lazy_load.py) :
    - Save synthetic data in a `.npy` file and create an `EEG_Dataset` with `lazy_load = True` (from the path and from a `numpy.memmap`)
    - Check that it returns exactly the same trials and labels of the dataset loaded in memory
    - Check that pickling does not copy the data, a `DataLoader` with several workers, a `ConcatDataset` of lazy datasets, the plot methods and the guards
- [`./acm.py`](acm.py) :
    - Build the Attention-Channel Map encoder/decoder pair (`jade.model.acm.get_acm_layers`) from a single `acm_config`
    - Check the template sphere fit, the spherical harmonics, and reproduce the encoder-map row of Figure 2 of the channel map notes
    - Check masking/padding, per-trial montages, multi-head output, learned score, both decoders (separate and tied/pseudo-inverse), gradient flow and the config round-trip
- [`./hvEEGNet_V2.py`](hvEEGNet_V2.py) :
    - Build `hvEEGNet_V2` (hvEEGNet wrapped in the Attention-Channel Map) and check the composite config (geometry of the inner hvEEGNet derived from the `[acm]` section, TOML round-trip, experimental task)
    - Forward on a batch that mixes two montages (padding + mask) with channel dropout, for several heads, the learned score, learned virtual positions and both decoders, with a training step and the gradient flow through the channel map
    - Check `reconstruct`, `encode` and `generate` (virtual space, two montages; with the tied decoder the montage is ignored with a warning)
