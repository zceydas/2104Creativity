# 2104 Creativity — EEG & Behavioral Analysis

Analysis code for the 2104 Creativity study. In this within-subject psilocybin
experiment, participants performed verbal creativity tasks (Remote Associates
Test, RAT, and Alternate Uses Task, AUT) while EEG was recorded.

Each participant completed three sessions:

* **Baseline:** always Session 1 / `ses-0`. Working memory capacity (WMC) and
  spontaneous eye blink rate (EBR) were measured here.
* **Placebo** and **Psilocybin (10 mg/70 kg):** counterbalanced across
  Sessions 2–3 (`ses-1`, `ses-2`). Condition order is defined per participant
  in `Allocations.xlsx`, **not** by session number.

**Primary contrast throughout: psilocybin vs placebo.** Baseline always comes
first and carries practice effects (placebo exceeds baseline by about 0.4–0.7
SD on RAT accuracy and AUT originality). It is therefore used as a covariate,
not as a comparison condition.

---

## Repository structure

```
2104Creativity/
├── BehavioralDataAnalysis/
│   ├── PrimaryAnalysis.Rmd          # MAIN behavioural analysis (R)
│   ├── PROTOCOL_DEVIATIONS.md       # logged deviations and how they are handled
│   ├── classify_aut_all_items.py    # AUT response -> category coding (LLM)
│   ├── FlexibilityCalculator.m      # AUT flexibility (# categories per item)
│   ├── FullDataset.Rmd / .nb.html   # legacy exploratory notebook (change scores)
│   ├── 2104Creativity.ipynb         # legacy notebook (same content, with outputs)
│   └── legacy/SortAUTRATresults.m   # superseded; row-misalignment risk
└── EEG_analysis/
    ├── RAT_preprocessing.m          # BDF -> cleaned .set (task switch: RAT / AUT)
    ├── build_QC_table.m             # rebuild QC_summary.csv from PostICA sets
    ├── RAT_eeg_features.m           # MAIN feature extraction (windows, ROIs, LZc, spectra)
    ├── fit_aperiodic.py             # 1/f fitting of ROI spectra (FOOOF)
    ├── EEG_stats.Rmd                # EEG statistics + brain-behaviour (R)
    ├── utils/                       # event parsing, trial windows, Welch, Hilbert, LZ76
    └── legacy/                      # RAT_bandpower_analysis_1.m, RAT_brain_behavior.m
```

---

## Behavioural analysis: `PrimaryAnalysis.Rmd`

Inputs (paths in the YAML header): `Data/Raw/EBRWMC_Updated.csv` (one row per
participant × session), `Data/Raw/aut_all_items_coded.csv` (AUT item set per
session), and optionally a trial-level RAT file.

* **Model for each outcome** (placebo and psilocybin rows only):
  `y ~ Dose * (EBR + WMC) + y_baseline + Period + (1 | Participant)`, plus
  `ItemSet` for AUT outcomes.
  * The two drug sessions used different AUT item sets, which differ by about
    1 SD in originality.
  * EBR and WMC are baseline values, standardized across participants.
  * Outcomes are in baseline-SD units.
* **Moderator outliers:** winsorized at ±3 SD (fixed in the header). Results
  are also shown with raw and rank-normal moderators, and with
  leave-one-participant-out stability.
* **Primary outcomes:** RAT accuracy and AUT originality. Secondary outcomes
  are BH-FDR corrected.
* **Also included:**
  * practice-effect table;
  * fluency-adjusted flexibility and originality;
  * insight analysis (dose × answer type: accurate vs inaccurate; "false
    insight");
  * carry-over check;
  * exploratory inverted-U (Dose × EBR²);
  * trial-level RAT models (accuracy, solution time, insight vs analytic),
    which run when a trial file is supplied.
* **Data handling:**
  * `999` = missing.
  * An insight mean of `0` means no trials of that type, so it is treated as
    missing.
  * AUT drug-session data for participants in `aut_exclude_ids` are removed
    (see `PROTOCOL_DEVIATIONS.md`).

---

## EEG analysis

Requires **MATLAB** + **EEGLAB** (clean_rawdata, ICLabel, cleanline,
zapline-plus) for preprocessing and feature extraction. The aperiodic fitting
needs Python with `fooof`; the statistics need R.

### 1. `RAT_preprocessing.m`

1. Import BDF and keep the 64 scalp channels.
2. Resample to 512 Hz.
3. Narrow cleanline at 60 Hz.
4. `clean_rawdata` channel and window rejection (channels are not
   interpolated yet).
5. **Speech-aware ICA:** trained on non-speech data, on a **1-Hz high-passed
   copy**, with the weights applied to the 0.25-Hz data.
6. ICLabel removal of muscle, eye and line components.
7. Interpolate channels and average-reference.
8. Conditional Zapline-plus.

`TASK = 'RAT' | 'AUT'` selects the recordings. The AUT speech-marker codes
must be filled in before running `AUT`. Output goes to a new run folder
(`run_20261123_ica1hz`); earlier runs are kept.

### 2. `RAT_eeg_features.m`

Per trial (see `utils/rat_trial_windows.m`):

| Window | Definition |
|---|---|
| `think` | prompt (202) + 0.5 s → keypress (203) − 0.5 s. Skips the visual evoked response and pre-articulatory preparation. |
| `preresp` | last 2 s of the think window (response-locked) |
| `fix` | pre-trial fixation (200 → 201), used as the task baseline |

Windows shorter than 1 s, or containing a `boundary` (data removed by ASR),
are dropped. Trials are numbered by their **original** position (via
`EEG.urevent`) so they can be joined to trial-level behaviour.

Features:

* band power (absolute dB, and dB relative to the session's fixation
  spectrum) per channel and per ROI. ROIs: FM = Fz/FCz/Cz; POST = posterior;
  RTEMP = right temporal; ALL.
* Lempel-Ziv complexity in fixed 2-s segments (Schartner et al. 2017
  normalisation).
* ROI spectra for aperiodic fitting.
* A trial-level table.

Set `ONLY_SUBJECTS` for a quick test run before the full batch.

### 3. `fit_aperiodic.py`

`python fit_aperiodic.py <features>/eeg_roi_spectra.csv` fits the aperiodic
exponent and offset, and the theta and alpha peak power above the 1/f
background, from 2–40 Hz.

### 4. `EEG_stats.Rmd`

* **Psilocybin vs placebo for each feature:** baseline covariate and period
  are included.
* **Primary feature:** frontal-midline theta during the think window,
  relative to fixation. All other features are secondary, with BH-FDR.
* **Brain–behaviour:** the psilocybin − placebo change in EEG features against
  the psilocybin − placebo change in behaviour. The primary test is FM theta
  vs RAT accuracy, reported with Spearman, Pearson, a Bayes factor and
  leave-one-out stability.

### Event codes (RAT)

| Code | Name | Meaning |
|---|---|---|
| 200 | fixationstart | fixation onset |
| 201 | fixationend | fixation offset |
| 202 | ideacode | RAT prompt presented (thinking begins) |
| 203 | speakcode | participant presses to respond aloud |
| 204 | insightcode | insight rating begins (speech finished) |

---

## Workflow

1. `RAT_preprocessing.m` → `build_QC_table.m` → review QC and set `EXCLUDE`.
2. `RAT_eeg_features.m` (first with `ONLY_SUBJECTS`, then the full batch).
3. `python fit_aperiodic.py .../features/eeg_roi_spectra.csv`
4. Copy `features/` next to the behavioural data, then knit `EEG_stats.Rmd`.
5. Knit `PrimaryAnalysis.Rmd` for the behavioural results.

## Open items

* Trial-level RAT behaviour (per-session Excel files on SharePoint), which
  enables the insight vs analytic and correct vs incorrect analyses (behaviour
  and EEG).
* AUT speech-marker codes, so the AUT EEG can be preprocessed (task-related
  alpha, LZc during idea generation).
* Cluster-based permutation statistics for topographies.
* Human validation of LLM category coding on drug-session AUT items (baseline
  brick: ICC 0.60–0.75 vs two human coders).
