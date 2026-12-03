# Pain dataset: preprocessing / epoching pipeline — open questions

Context: the training pipeline for the pain dataset (varPain, TUM) will be

```
read raw recordings -> preprocess -> epoch -> split -> normalize -> save the training data in ${SCRATCH} -> train -> (evaluation, later)
```

The preprocessing/epoching code goes in `other/pain_dataset_scripts/` (outside `jade`, which must stay dataset agnostic). The training script will go in `training/` later.

Every question has a **suggested default**. Write your answer under each `Reply` (e.g. "default ok", or your choice / extra details). Questions **1**, **2** and **4** change the design the most; the others are easy to change later.

Reminder of the trial timeline (laser at t = 0):

```
 -3.02 s        0 s           +2.985 s        ~+3.5–5 s                 ~+8–11 s
 S1–S4 ──────── Laser ─────── Cue (S7) ────── spoken rating ─────────── next S1–S4
 (intensity     (stimulus)    (beep: "rate    (speech, muscle,
  marker)                      now")           movement)
```

---

## 1. Raw data location (HPC)

**1.1** How are the three archives unzipped on the HPC?
- (a) one folder containing all the `sub-*` folders (a single BIDS dataset);
- (b) three folders (`raw_data_part1/2/3`).

The root path(s) will be a command-line argument either way; I only need to know whether to search one folder or several.

*Default: support both (a list of root folders).*

**Reply:** one folder contain all the `sub-*`. The `raw-data-part1` was created just to explore the data on this pc.

**1.2** Is MNE installed in the HPC environment (it is needed to read the BrainVision files)?

*Default: required, through `jade[dataset]`.*

**Reply:** Yes (or I will install it anyway)

---

## 2. Train / validation / test split

The normalization statistics must come from the training data only, so the split happens **inside** this pipeline, before the normalization. Options:
- (a) **by subject**: train / validation / test subjects;
- (b) **by session**: session 1 for training, session 2 (~1 month later) for testing (a test of stability over time);
- (c) **by trial within each session**: a random share of the trials of each session for testing.

*Default: the split is a config option; implement (a) and (c) with a fixed random seed, (b) is easy to add.*

**Reply:** Default is good. Just keep in mind that I want the option to do both single-subject training and cross-subject training.

---

## 3. Preprocessing steps and their order

Proposed order, every step optional and set in the config:
1. channel selection (drop GSR, optionally keep a subset of channels);
2. add FCz back + re-reference (none / average);
3. filter on the **continuous** recording (high-pass, low-pass, band-pass, notch);
4. resample (optional);
5. epoching (cut the windows);
6. optional rejection of windows above an amplitude threshold;
7. normalization.

**3.1** For the filters, reuse `jade`'s `filter_config` and the existing TOMLs in `training/config/starting_config/dataset/filter/`?

*Default: yes (generic and already validated).*

**Reply:** Use default.

**3.2** Amplitude rejection of windows: include it now as an option?

*Default: yes, as an option, off by default.*

**Reply:** Use default.

**3.3** ICA (blink removal): postpone?

*Default: yes, later.*

**Reply:** Use default.

**3.4** Anything to change in the order, or other steps to add?

**Reply:** No.

---

## 4. Windows (epoching)

**4.1 Option A (fixed windows aligned to the laser).** The config lists **several named windows**, e.g. `normal = [-1, 0]` and `test = [0, 1]`. The two setups (normal = pre-laser, or normal = post-laser of no-pain trials) then differ only in the config. A window outside the trial limits (before ~-3 s, or after the cue at +2.985 s) raises a warning or an error.

*Default: yes, named windows; error for windows outside the limits (with a flag to downgrade it to a warning).*

**Reply:** name window is good. Add also `custom-normal` and `custom-train` where I can decide the window start and end. The error for wrong values of the windows is okay.

**4.2 Rest as a special case of A.** Consecutive windows starting from the rest-start marker (`S 2`), with a configurable step, labelled `window = "rest"`.

*Default: implement it, off by default.*

**Reply:** USe default.

**4.3 Option D2 (random crops from the baseline region).** It does not fit "save the dataset, then train" because the crop changes at every epoch. Two ways:
- (i) save the whole baseline region (e.g. `[-3, 0]`) and crop randomly during training (needs a small generic crop option in `EEG_Dataset` or a wrapper);
- (ii) pre-cut several overlapping windows per trial (D1) and save them all.

*Default: implement A now and design the saved format so that (i) can be added later.*

**Reply:** Let's discard it for now. Add a notes somewhere as a possible extension for the future.

---

## 5. Normalization

Options: **none**, or **z-score per channel**, with statistics computed **per session / per subject / over the whole training set**, using only the **reference windows** (e.g. the normal windows of the training split). Optionally robust (median and IQR instead of mean and standard deviation).

*Default: implement these. No min-max.*

**Reply:** Default is good.

---

## 6. Labels and trials

**6.1** The integer label stored in `EEG_Dataset` is the **row index into the saved metadata table** (subject, session, trial, intensity, rating, window name, window start time), so every reconstruction error can be traced back to its rating.

*Default: yes.*

**Reply:** yes.

**6.2** Which windows are used for training (e.g. "normal" in setup 2 = rating 0 or ≤ 10) is a config filter in pandas query syntax, e.g. `train_filter = "window == 'test' and rating <= 10"`.

*Default: yes.*

**Reply:** yes. But also write some kind of example where it show it how it works and the possible output. A simple `md` file with fictional example data is okay.

**6.3** Trials without a laser are skipped. Trials with a missing rating are kept (usable as pre-laser windows) but excluded wherever a rating is needed.

*Default: yes.*

**Reply:** yes.

**6.4** Exclude some subjects up front (e.g. sub-040 very noisy, sub-050 with 33 Hz noise)?

*Default: no exclusions, but an optional exclusion list in the config.*

**Reply:** default is good.

---

## 7. Saved output

**7.1 Format.** Per split: one `.npy` (`[n, 1, C, T]`, float32, µV, ready for `lazy_load`) + one metadata CSV, plus a copy of the config and the normalization statistics (needed later for evaluation).

*Default: yes.*

**Reply:** yes.

**7.2 Cache.** The output folder is named after a hash of the preprocessing config, so a training run with the same config reuses the data already created instead of rebuilding them.

*Default: yes.*

**Reply:** yes. Also save inside the folder some kind of readme/description file that immediately give us the info about the dataset

**7.3 Parallelism.** Sessions processed in parallel, with the number of processes as an argument.

*Default: yes.*

**Reply:** okay? I do not know what does it means concretely. If you want to create the script in a way that can operate on multiple data together it's fine for me if everything run smoothly

---

## 8. Code organization

**8.1** In `other/pain_dataset_scripts/`: one module with the functions (read, preprocess, epoch, split, normalize, save) + a small command-line script that runs only the data preparation (so a dataset can be built and inspected without training). The future training script in `training/` imports the module.

*Default: yes.*

**Reply:** yes.

**8.2** The config is a dedicated TOML, separate from `jade`'s `dataset_config` (which is specific to moabb).

*Default: yes.*

**Reply:** yes.

---

## 9. Other details / notes

No additional notes.
