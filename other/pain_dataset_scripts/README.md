Scripts for the pain EEG dataset (varPain, PainLabMunich, TUM — "Intra- and Inter-individual Differences of Pain", BIDS format, DOI 10.17605/OSF.IO/Z2H86).
Everything specific to this dataset lives here, outside `jade` (which must stay dataset agnostic).

Goal of the project: train hvEEGNet on "normal" EEG windows and use its reconstruction error as a proxy for pain.

# List of files

- `pain_dataset.py`: module with the whole data pipeline (read, preprocess, epoch, split, select, reject, normalize, save, load). Imported by the training script.
- `prepare_pain_dataset.py`: command line script that only creates a dataset (to build and inspect it without training).
- `check_pain_dataset.py`: checks of the pipeline on real data (windows compared with an independent recomputation, splits, normalization, cache, invalid configs).
- `config/pain_dataset.toml`: commented default config.
- `examples_filters_and_splits.md`: examples (fictional data) of the selection filters, of every split mode and of the normalization groups.
- `plot/`: figures and tables of the exploratory analysis.

# Pipeline

```
read raw recording -> preprocess (continuous signal) -> epoch -> split -> amplitude rejection -> selection -> normalization -> save
```

1. **Read** the BrainVision files with MNE (`{path_raw_data}/sub-XXX/ses-X/eeg/sub-XXX_ses-X_task-{varPain,RestEyesClosed}_eeg.vhdr`).
2. **Preprocess** the continuous recording (each step optional): drop channels (GSR), add the online reference FCz back, re-reference (average), pick channels, filters (jade `filter_config`), resample. Filtering the continuous signal avoids the edge effects of filtering short windows.
3. **Epoch**: fixed windows aligned to the laser (predefined `pre` = [-1, 0] s, `post` = [0, 1] s, `post_late` = [1, 2] s, plus `custom_normal` / `custom_test` defined by the user), optionally consecutive windows of the resting state recordings (`rest`). Data in µV, float32.
4. **Split** in train / validation / test: by subject, by session, by trial (single- or cross-subject), or none.
5. **Rejection** (optional): windows above a peak-to-peak threshold, only in the chosen splits.
6. **Selection**: one pandas query per split (e.g. train only on `pre` windows, test on everything).
7. **Normalization** (optional): per-channel z-score or robust z-score, per session / subject / global, with statistics from the reference windows of the training split.
8. **Save** in `{path_output}/pain_dataset_{hash}` (the hash identifies the config: a second run with the same config reuses the dataset).

# Usage

Create a dataset (from the root of the repository):

```bash
python other/pain_dataset_scripts/prepare_pain_dataset.py \
    --path_config other/pain_dataset_scripts/config/pain_dataset.toml \
    --path_raw_data ${SCRATCH}/pain_EEG/raw_data \
    --path_output ${SCRATCH}/pain_EEG/datasets \
    --n_jobs 8
```

`--n_jobs` is the number of recordings processed at the same time (one CPU core each); the result does not depend on it.
Each process holds one recording in memory (about 1 GB at 1000 Hz), so `n_jobs` should also fit the RAM of the node.

From python (e.g. in the training script):

```python
import pain_dataset

config       = pain_dataset.load_config("other/pain_dataset_scripts/config/pain_dataset.toml")
path_dataset = pain_dataset.prepare_dataset(config, path_raw_data, path_output, n_jobs = 8)   # Reused if it already exists

train_dataset, train_metadata = pain_dataset.load_split(path_dataset, "train", lazy_load = True)
test_dataset , test_metadata  = pain_dataset.load_split(path_dataset, "test" , lazy_load = True)
```

`load_split` returns a `jade` `EEG_Dataset` (shape `[n, 1, channels, time]`) and its metadata table.
The label of every window is its row in the metadata table, so each reconstruction error can be traced back to subject, session, trial, intensity and rating.

Run the checks (about 1 minute on 4 subjects):

```bash
python other/pain_dataset_scripts/check_pain_dataset.py --path_raw_data data/pain_EEG/raw_data_part1
```

# Content of a dataset folder

| file | content |
|---|---|
| `{split}.npy` | windows `[n, 1, channels, time]`, float32 (µV, or normalized units) |
| `{split}_metadata.csv` | one row per window, same order (`row` = index in the `.npy`) |
| `config.toml` | the full config used |
| `normalization_stats.npz` / `.csv` | center and scale per group and channel, and where they come from (train / calibration) |
| `skipped.csv` | trials, windows and recordings not used, with the reason |
| `dataset_info.json` | machine readable summary (channels, sampling frequency, number of windows, ...) |
| `README.md` | human readable summary |

A split is saved only when it contains at least one window.

# Notes on the data

- **Trial timeline** (laser at 0 s): intensity marker at -3.02 s, laser at 0 s, auditory cue at +2.985 s, verbal rating ~0.5-2 s after the cue, next trial ~8-11 s after the laser. The trial windows must lie in [-3.0, 2.98] s.
- **Resting state files** were written by FieldTrip and contain **only** the 5 minutes of rest (duration = interval between the markers `S 2` and `S 4` in all the 150 files of part 1), but the marker positions were not shifted. The pipeline ignores these markers and uses the whole file.
- The **sampling frequency** is 1000 Hz (the `*_channels.tsv` files wrongly say 500 Hz).
- Expected missing data: see the `README.txt` of the dataset. In part 1, the task recording of sub-077 session 1 is also missing (not listed in the README of the dataset; it may be in another archive).
- MNE reads the data in volts; the pipeline saves µV (hvEEGNet with SoftDTW needs µV).

# Possible future extensions

- **Random crops of the baseline (option D2)**: instead of a fixed `pre` window, save the whole baseline region (e.g. [-3, 0] s) and draw a random window of the model length at every epoch (data augmentation for the normal windows). It needs a (generic) random-crop option in `EEG_Dataset` or a wrapper dataset, because the crop changes at every epoch.
- **Sliding windows inside each trial (option D1)**: several overlapping windows per trial, labelled with their time relative to the laser, to obtain the reconstruction error as a function of time.
- **ICA** for the removal of blinks (no EOG channel is recorded), as a control of the main pipeline.
