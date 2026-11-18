# Examples: selection filters, splits and normalization

All the examples use **fictional data**. They show what the options of `config/pain_dataset.toml` select and how the windows end up in the splits.
The real behavior is the one of `pain_dataset.py` (`select_windows`, `assign_splits`, `compute_normalization_stats`).

The order of the operations is:

```
epoch every recording -> assign every window to a split -> amplitude rejection -> selection (one filter per split) -> normalization -> save
```

So the split is decided first (on all the windows), and then each split keeps only the windows that pass its own filter.

---

## 1. The metadata table

Every window has one row in the metadata table. These are the columns that can be used in the filters:

| column | meaning |
|---|---|
| `subject` | `'sub-001'`, `'sub-002'`, ... |
| `session` | `'ses-1'` or `'ses-2'` |
| `task` | `'varPain'` (trial windows) or `'RestEyesClosed'` (rest windows) |
| `trial` | trial number inside the recording (for the rest windows: the number of the window) |
| `intensity` | laser intensity, 1 to 4 (empty for the rest windows) |
| `rating` | verbal pain rating, 0 to 100 (empty when missing and for the rest windows) |
| `window` | `'pre'`, `'post'`, `'post_late'`, `'custom_normal'`, `'custom_test'` or `'rest'` |
| `window_start_s`, `window_end_s` | start and end of the window in seconds (relative to the laser, or to the start of the rest recording) |
| `ptp_max_uV` | largest peak-to-peak amplitude over the channels, in µV, before the normalization |

Fictional example with two subjects, one session, two trials each and the windows `pre` and `post`:

| row | subject | session | trial | intensity | rating | window |
|---|---|---|---|---|---|---|
| 0 | sub-001 | ses-1 | 1 | 1 | 0 | pre |
| 1 | sub-001 | ses-1 | 1 | 1 | 0 | post |
| 2 | sub-001 | ses-1 | 2 | 4 | 60 | pre |
| 3 | sub-001 | ses-1 | 2 | 4 | 60 | post |
| 4 | sub-002 | ses-1 | 1 | 2 | 5 | pre |
| 5 | sub-002 | ses-1 | 1 | 2 | 5 | post |
| 6 | sub-002 | ses-1 | 2 | 3 | *(missing)* | pre |
| 7 | sub-002 | ses-1 | 2 | 3 | *(missing)* | post |

---

## 2. Selection filters

The filters are [pandas queries](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.query.html), written as strings in the `[selection]` section (one per split) and in `normalization.reference`.
An empty string keeps every window.

| filter | rows selected | comment |
|---|---|---|
| `""` | 0, 1, 2, 3, 4, 5, 6, 7 | everything |
| `"window == 'pre'"` | 0, 2, 4, 6 | **setup 1**: normal = before the laser |
| `"window == 'post' and rating <= 10"` | 1, 5 | **setup 2**: normal = after the laser, no / almost no pain. Row 7 is excluded: its rating is missing |
| `"window == 'post' and rating == 0"` | 1 | setup 2 with the strict definition of no pain |
| `"window == 'post' and rating >= 40"` | 3 | painful trials |
| `"window == 'post' and not (rating <= 10)"` | 3, 7 | **careful**: a missing rating fails `rating <= 10`, so `not (...)` is True and row 7 is selected |
| `"window == 'post' and rating > 10"` | 3 | the safe way to write the previous one |
| `"intensity == 4"` | 2, 3 | both windows of the trials at the highest intensity |
| `"intensity in [1, 2]"` | 0, 1, 4, 5 | list of values |
| `"subject == 'sub-002'"` | 4, 5, 6, 7 | one subject |
| `"subject in ['sub-001', 'sub-002'] and window == 'pre'"` | 0, 2, 4, 6 | combination |
| `"rating != rating"` | 6, 7 | only the windows with a missing rating (a missing value is not equal to itself) |
| `"window == 'pre' or rating == 0"` | 0, 1, 2, 4, 6 | `or` |

Rules to remember:
- strings between single quotes inside the double quotes of TOML: `train = "window == 'pre'"`;
- any condition on `rating` (or `intensity`) is False for a missing value, so the windows without a rating disappear (and the rest windows too, which have no rating);
- a filter on a column that does not exist raises an error that lists the available columns.

---

## 3. Splits

Fictional dataset for this section: 4 subjects (`sub-001` ... `sub-004`), 2 sessions each, 10 trials per session, windows `pre` and `post`.
The two windows of the same trial always end up in the same split, in every mode.
The fractions are rounded to the closest integer (e.g. `0.25 * 4 subjects = 1 subject`, `0.2 * 10 trials = 2 trials`).
The random draws depend on `split.seed` (same seed = same split), so the subjects / trials written below are only an example.

### 3.1 Everything in train (`mode = "none"`)

```toml
[split]
mode = "none"
```

| | train | validation | test |
|---|---|---|---|
| subjects | all 4 | - | - |
| trials | all | - | - |

Useful to create a dataset for an analysis, or when the evaluation will be done on another dataset.

### 3.2 Cross-subject, random subjects (`mode = "subject"`)

```toml
[split]
mode = "subject"
validation_fraction = 0.25
test_fraction = 0.25
```

| | train | validation | test |
|---|---|---|---|
| subjects (example) | sub-001, sub-003 | sub-004 | sub-002 |
| sessions | both | both | both |
| trials | all | all | all |

The model never sees the test subjects: this measures how well it generalizes to new people.

### 3.3 Cross-subject, chosen subjects (`mode = "subject"` with lists)

```toml
[split]
mode = "subject"
train_subjects = [1, 2]
validation_subjects = ["sub-003"]
test_subjects = [4]
```

| | train | validation | test |
|---|---|---|---|
| subjects | sub-001, sub-002 | sub-003 | sub-004 |

When at least one list is not empty the fractions are ignored. Subjects not listed are not used (with a warning).
**Leave-one-subject-out**: one dataset per subject `k`, with `test_subjects = [k]` and the other subjects in `train_subjects` (a short loop in the training / launch script, one config per subject).

### 3.4 Across sessions (`mode = "session"`)

```toml
[split]
mode = "session"
train_sessions = [1]
test_sessions = [2]
validation_fraction = 0.1
```

| | train | validation | test |
|---|---|---|---|
| subjects | all 4 | all 4 | all 4 |
| sessions | ses-1 | ses-1 | ses-2 |
| trials | 9 per subject (example: all but trial 7) | 1 per subject (example: trial 7) | all 10 of ses-2 |

Train on the first session and test on the second one (~1 month later): it measures the stability over time.
The validation trials are drawn from the training sessions. `test_fraction` is not used.

### 3.5 Single subject, split by trial (`mode = "trial"`)

```toml
[data]
subjects = [1]

[split]
mode = "trial"
validation_fraction = 0.1
test_fraction = 0.2
```

| | train | validation | test |
|---|---|---|---|
| subjects | sub-001 | sub-001 | sub-001 |
| trials per session | 7 | 1 | 2 |

The trials are drawn separately inside each recording, so both sessions contribute to every split.

### 3.6 Single subject, across sessions (`mode = "session"` with one subject)

```toml
[data]
subjects = [1]

[split]
mode = "session"
train_sessions = [1]
test_sessions = [2]
```

| | train | validation | test |
|---|---|---|---|
| subjects | sub-001 | sub-001 | sub-001 |
| sessions | ses-1 (9 trials) | ses-1 (1 trial) | ses-2 (10 trials) |

### 3.7 Cross-subject, split by trial (`mode = "trial"` with many subjects)

```toml
[split]
mode = "trial"
validation_fraction = 0.1
test_fraction = 0.2
```

| | train | validation | test |
|---|---|---|---|
| subjects | all 4 | all 4 | all 4 |
| trials per session | 7 | 1 | 2 |

One model for all the subjects, tested on unseen trials of the **same** subjects (easier than 3.2, because the model has seen every person).

### 3.8 Summary

| what you want | `data.subjects` | `split.mode` |
|---|---|---|
| single-subject, test on other trials | one subject | `trial` |
| single-subject, test on the other session | one subject | `session` |
| cross-subject, test on new subjects | many / all | `subject` (random or lists) |
| cross-subject, test on new trials of the same subjects | many / all | `trial` |
| cross-subject, test on the other session | many / all | `session` |
| leave-one-subject-out | all | `subject` with `test_subjects = [k]` |
| no split | any | `none` |

---

## 4. Split + selection together

The selection is applied **after** the split, so the two options are independent.
Example: setup 2 (normal = post-laser windows with rating ≤ 10), cross-subject.

```toml
[split]
mode = "subject"
test_fraction = 0.25
validation_fraction = 0.25

[selection]
train = "window == 'post' and rating <= 10"
validation = "window == 'post' and rating <= 10"
test = ""
```

Result with the fictional subjects of section 3 (example draw):

| split | subjects | windows saved |
|---|---|---|
| train | sub-001, sub-003 | only the `post` windows of their trials with rating ≤ 10 |
| validation | sub-004 | only the `post` windows of its trials with rating ≤ 10 |
| test | sub-002 | **all** its windows (`pre` and `post`, every rating), to compare the reconstruction error of painful and non painful trials |

With setup 1 the only difference is `train = validation = "window == 'pre'"`.

---

## 5. Normalization groups

`normalization.group` decides which windows share the same per-channel statistics, `normalization.reference` which windows are used to compute them.

| `group` | statistics computed on | example groups |
|---|---|---|
| `session` | each recording session of each subject | `sub-001_ses-1`, `sub-001_ses-2`, ... |
| `subject` | each subject (both sessions together) | `sub-001`, `sub-002`, ... |
| `global` | all the training data together | `global` |

The statistics of a group come from its reference windows **in the training split**.
When a group has no reference window in the training split, the statistics come from its own reference windows, whatever their split (marked as `calibration` in `normalization_stats.csv`).
Example with `mode = "subject"`, `group = "session"`, `reference = "window == 'pre'"`:

| group | statistics from | source |
|---|---|---|
| `sub-001_ses-1` (train subject) | the `pre` windows of sub-001, ses-1 | train |
| `sub-002_ses-1` (test subject) | the `pre` windows of sub-002, ses-1 (test split) | calibration |

The calibration uses only the windows defined as normal (no information on the rating), like a short baseline recording before using the model on a new person.
With `group = "global"` there is no calibration: every window is normalized with the statistics of the training split.

---

## 6. Windows

```toml
[windows]
use = ["pre", "post"]              # predefined: pre = [-1, 0], post = [0, 1], post_late = [1, 2]

# Custom windows: listed in `use`, start and end set here (seconds, relative to the laser)
# use = ["custom_normal", "custom_test"]
# custom_normal = [-2.0, -1.0]
# custom_test = [0.2, 1.2]

[windows.rest]
use = false                        # true: also cut the resting state recordings in consecutive windows (window = 'rest')
length = 1.0
step = 1.0                         # 0.5 = 50 % overlap
```

- All the windows (rest included) must have the same length.
- The trial windows must lie in [-3.0, 2.98] s (before: previous trial; after: auditory cue and verbal rating), unless `allow_outside_trial_limits = true`.
- New predefined windows can be added to `PREDEFINED_WINDOWS` in `pain_dataset.py`.
- With the rest windows enabled, `selection` and `normalization.reference` can use `window == 'rest'` (e.g. normalize with the rest statistics, or train only on rest windows).
