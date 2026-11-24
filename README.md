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
4. `clean_rawdata`:
   * bad-channel removal (channels are not interpolated yet);
   * ASR burst repair, done in place.
5. **Bad time windows are flagged, not cut.** The window criterion (25% of
   channels, z = 7) is computed with `clean_windows` and stored in
   `EEG.etc.bad_sample_mask`, together with `clean_sample_mask` for the QC
   scripts. Cutting data deleted the event markers inside it, so whole RAT
   trials were lost, two to three times more often in psilocybin sessions.
   Now the timeline and every marker stay intact, and analyses skip the
   flagged samples.
6. **Speech-aware ICA:** trained without speech periods or flagged stretches,
   on a **1-Hz high-passed copy**, with the weights applied to the 0.25-Hz
   data.
7. ICLabel removal of muscle, eye and line components.
8. Interpolate channels and average-reference.
9. Conditional Zapline-plus.

The task is chosen with an environment variable, `EEG_TASK=RAT` (default) or
`EEG_TASK=AUT`; `EEG_ONLY_SUBJECTS="10 12"` runs a quick test. For the AUT
(codes 100/101/102/103), speech regions run from each voice-key onset (103)
to 1 s after the next 102, because the task stops every recording after
about 1 s (see `check_aut_events.m`). Output goes to a new run folder
(`run_20261123_ica1hz`); earlier runs are kept. In QC, `pct_samples_removed`
now means the percentage of samples *flagged*.

### 2. `RAT_eeg_features.m`

Per trial (see `utils/rat_trial_windows.m`):

| Window | Definition |
|---|---|
| `think_all` | Thinking epoch after **every test** prompt (the 5 practice prompts are excluded): prompt (202) + 0.5 s → keypress (203) − 0.5 s if the participant responded, or → end of the response period if they didn't. The end of the response period is the rating screen (204), the next fixation (200), the next prompt, or `TIME_LIMIT_S` (30 s, the task deadline). |
| `think_resp` | The same epochs, responded trials only. |
| `preresp` | The last 2 s before keypress − 0.5 s (responded trials). |
| `fix` | Pre-trial fixation (200 + 0.5 s → 201; the cross is shown for 4–5 s), used as the task baseline. |

Timing is taken from the task code (`RATgame/RATtrialstructure.m`):

* **Trial sequence:** 200 → 4–5 s fixation → 201 → 202 at once (the words
  appear on the next frame).
* **Response:** 203 is the space-bar press. Speech follows while the bar is
  held, then there is a 2-s wait, then 204 (insight rating, 1–6).
* **Timeouts:** the deadline is 30 s from 202.
* **Practice:** 5 practice trials, with the same codes, come before the 30
  test trials.

* Thinking epochs are split at `boundary` events (data removed by ASR), and
  every unbroken piece of at least 1 s is used.
* Trials are numbered by their **original** position (via `EEG.urevent`), so
  they can be joined to trial-level behaviour.
* Every session is extracted. Exclusions are applied in `EEG_stats.Rmd`.
* `eeg_session_info.csv` reports, per session: the number of prompts,
  responses and usable epochs; the drop reasons (`too_short`, `fragmented`,
  `no_end`, `too_long`); and the RTs.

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

* **Two complementary analyses of the thinking epoch:**
  * **Analysis 1:** all trials, every session with usable data.
  * **Analysis 2:** responded trials only, sessions with at least 10 usable
    epochs.
* **Data-quality rules,** fixed before the results were seen:
  * Exclude a session if more than 16 of 64 channels were interpolated.
  * Drop an ROI if more than half of its channels were interpolated.
  * Trial minimums apply per window.
  * Each session's exclusion and reason is written to `eeg_exclusions.csv`.
  * Sessions with file names to confirm against the run sheets are flagged,
    not excluded.
* **Models:** psilocybin vs placebo for each feature, with baseline and
  period as covariates.
* **Primary feature:** frontal-midline theta, relative to fixation. All other
  features are secondary, with BH-FDR.
* **Brain–behaviour:** the psilocybin − placebo change in EEG features
  against the psilocybin − placebo change in behaviour. The primary test is
  FM theta vs RAT accuracy, in Analysis 1.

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
* AUT EEG: preprocessing is set up (`EEG_TASK=AUT`); the AUT feature script
  is still to be written (task-related alpha, LZc during idea generation).
* Cluster-based permutation statistics for topographies.
* Human validation of LLM category coding on drug-session AUT items (baseline
  brick: ICC 0.60–0.75 vs two human coders).
