# 2104 Creativity: analysis code

Analysis code for a within-subject study of psilocybin (10 mg/70 kg) and
verbal creativity. Thirty participants performed the Remote Associates Test
(RAT; convergent thinking) and the Alternate Uses Task (AUT; divergent
thinking) while EEG was recorded (BioSemi, 64 channels).

Each participant completed three sessions:

* **Baseline**, always session 1 (`ses-0`): working memory capacity (WMC) and
  spontaneous eye blink rate (EBR) were also measured.
* **Placebo** and **psilocybin**, counterbalanced over sessions 2 and 3
  (`ses-1`, `ses-2`). The condition of each session is given by the
  allocation table, not by the session number.

All analyses compare psilocybin with placebo. Because baseline always comes
first and carries practice effects, the participant's baseline score is a
covariate rather than a comparison condition.

The data are not part of this repository.

## Repository

```
BehavioralDataAnalysis/
  PrimaryAnalysis.Rmd          session-level behaviour: drug effects, moderation, insight (R)
  RAT_trial_analysis.R         trial-level RAT behaviour (R)
  collect_rat_trials.py / .m   stack the RAT TestResults files from the data folders
  build_rat_scored.py          trial table from the hand-scored RAT files
  correct_session_table.py     session table corrected from the trial-level data (logged)
  classify_aut_all_items.py    AUT response -> category coding (OpenAI model)
  FlexibilityCalculator.m      AUT flexibility from the coded responses
  PROTOCOL_DEVIATIONS.md       deviations and data-file issues, and their handling
EEG_analysis/
  eeg_config.m                 paths (environment variables or eeg_config_local.m)
  EEG_preprocessing.m          BDF -> cleaned EEGLAB sets (EEG_TASK=RAT or AUT)
  check_aut_events.m           AUT event-marker check (voice-key timing)
  build_QC_table.m             rebuild the QC table from the cleaned sets
  RAT_eeg_features.m           RAT features (band power, LZc, spectra)
  AUT_eeg_features.m           AUT features (idea-generation windows)
  fit_aperiodic.py             aperiodic (1/f) fits of the ROI spectra (FOOOF)
  eeg_topography_stats.py      channel-wise cluster tests of the drug effect on band power
  RAT_emg_check.m              muscle-artifact check: spectra to 200 Hz, low-pass LZc, residual muscle ICs
  emg_check_stats.R            statistics of the muscle-artifact check (R)
  EEG_stats.Rmd                RAT EEG statistics and brain-behaviour tests (R)
  AUT_EEG_stats.Rmd            AUT EEG statistics, muscle check, idea-level analysis (R)
  utils/                       event parsing, analysis windows, Welch spectra, LZc
figures/
  make_figures.py              Results figures 1-7 and Supplementary Fig. S1
```

## Data layout

The R and Python scripts read their inputs relative to the project folder
that contains the repository:

```
<project>/
  <this repository>/
  Data/Raw/
    EBRWMC_Updated.csv         one row per participant x session (scores, EBR, WMC)
    aut_all_items_coded.csv    coded AUT responses (Subject, Session, Dose, item, response, category)
    RAT_trials_scored.csv      trial-level RAT table (build_rat_scored.py)
  qc/
    QC_summary_ica1hz.csv      QC_summary.csv of the RAT preprocessing run
    QC_summary_AUT_all.csv     QC_summary.csv of the AUT preprocessing run
  analysis/
    features/                  RAT_eeg_features.m output + eeg_aperiodic.csv
    aut_features/              AUT_eeg_features.m output + aut_aperiodic.csv
```

Outputs are written to `analysis/<analysis name>/` and the figures to
`Paper/Results_figures/`. Other locations can be passed as Rmd parameters, e.g.
`rmarkdown::render("PrimaryAnalysis.Rmd", params = list(data_file = "..."))`.

The EEG scripts read the raw data folder (`sub-*/ses-*/`), the allocation
table and the EEGLAB location from `EEG_analysis/eeg_config.m`: set the
environment variables listed there, or copy `eeg_config_local_template.m` to
`eeg_config_local.m` (not tracked) and fill in the paths.

## Pipeline

**Behaviour**

1. RAT trial table: `build_rat_scored.py <folder with scored TestResults files> EBRWMC_Updated.csv RAT_trials_scored.csv`,
   then `correct_session_table.py EBRWMC_Updated.csv RAT_trials_scored.csv aut_all_items_coded.csv`
   (recomputes the RAT session scores from the trial table and fills missing
   AUT fluency from the transcribed responses; the original table is kept as a
   backup and every change is logged).
2. AUT scoring: originality with the Ocsai model (external); flexibility with
   `classify_aut_all_items.py` (category per response) and
   `FlexibilityCalculator.m` (distinct categories per item, averaged over the
   three items of a session).
3. `PrimaryAnalysis.Rmd`: session-level models.
4. `Rscript RAT_trial_analysis.R <RAT_trials_scored.csv> <EBRWMC_Updated.csv> <project>/analysis/rat_trial`.

**EEG** (MATLAB; run once per task)

1. `EEG_TASK=RAT matlab -batch "EEG_preprocessing"` (and `EEG_TASK=AUT`).
2. `matlab -batch "RAT_eeg_features"`, `matlab -batch "AUT_eeg_features"`.
3. `python fit_aperiodic.py <features>/eeg_roi_spectra.csv` (and
   `aut_roi_spectra.csv`).
4. Copy the feature folders and QC tables into the layout above; knit
   `EEG_stats.Rmd` and `AUT_EEG_stats.Rmd`.
5. `python EEG_analysis/eeg_topography_stats.py` (scalp maps; needs the exclusion
   tables written by the two Rmd files).
6. Muscle-artifact check: `matlab -batch "RAT_emg_check"` (copy its `features_emg/`
   folder into `analysis/`), `python fit_aperiodic.py <spectra.csv> <out.csv> 2 30`
   and `... 2 25` for the RAT and AUT spectra (`eeg_aperiodic_2_30.csv`, etc.),
   then `Rscript emg_check_stats.R`.

**Figures:** `python figures/make_figures.py`.

## Methods summary

**Session-level behaviour** (`PrimaryAnalysis.Rmd`). For each outcome, in
baseline-SD units: `y ~ Dose + y_baseline + Period (+ ItemSet) + (1 | participant)`
over the two drug sessions, in all participants (AUT models include the item
set given in that session). Moderation: `Dose x M`, with M = baseline WMC or
EBR (z-scored, winsorized at ±3 SD), each in its own model; raw and
rank-normal moderators and leave-one-participant-out fits as robustness
checks; both moderators together as a sensitivity analysis. RAT accuracy and
AUT originality are primary; the five secondary outcomes are BH-FDR
corrected. Data rules: `999` = missing; EBR of 0 (eyes closed) = missing; an
insight mean of 0 (no trials of that type) = missing; AUT drug sessions of
participant 16 excluded (`PROTOCOL_DEVIATIONS.md`).

**Trial-level RAT** (`RAT_trial_analysis.R`, exploratory). (Generalized)
linear mixed models with `Dose + Period + ItemSet + (1 + Dose | participant) + (1 | item)`
for answering (a transcribed answer within 30 s), correct solutions, accuracy
of answers given, log response time, insight ratings, and insight solutions
(rating >= 4 among correct answers).

**EEG preprocessing** (`EEG_preprocessing.m`, EEGLAB 2024.2). Resampling to
512 Hz; CleanLine at 60 Hz; clean_rawdata (0.25-Hz high-pass, bad-channel
rejection, ASR burst repair); bad time windows flagged rather than removed,
so that all event markers are kept; ICA (runica) trained on a 1-Hz
high-passed copy without speech periods or flagged windows; ICLabel removal
of muscle, eye and line-noise components (p >= 0.8); spherical interpolation;
average reference; Zapline-plus only where 60-Hz noise remained.

**EEG features.** RAT: thinking epoch from 0.5 s after the prompt to 0.5 s
before the response key press (or the 30-s deadline); AUT: silent
idea-generation intervals between voice-key responses (gaps of at least 1 s,
trimmed 1 s after the green "+" and 0.5 s before speech onset). Flagged data
are skipped and pieces of at least 1 s used. Band power from Welch spectra
(1-s Hann windows, 50% overlap), absolute and relative to the pre-trial
fixation; Lempel-Ziv complexity of the median-binarized analytic amplitude in
2-s segments, normalized by shuffled sequences (after Schartner et al., 2017);
aperiodic exponent and periodic power from FOOOF (2-40 Hz; fits with
R² < 0.9 discarded). Regions: frontal midline (Fz, FCz, Cz), posterior (Pz,
POz, Oz, P3, P4, PO3, PO4, O1, O2), right temporal (T8, TP8, FT8, C6, CP6),
bilateral temporal (AUT muscle check) and all channels.

**EEG statistics.** `feature ~ Dose + baseline + Period + (1 | participant)`;
sessions with more than 16 interpolated channels are excluded, and a region
is dropped for a session if more than half of its channels were
interpolated. Scalp maps: channel-wise psilocybin - placebo differences with
cluster-based permutation tests (5,000 permutations). Muscle-artifact check:
power at 70-110 and 130-170 Hz as a muscle index, kept ICLabel muscle
components, LZc after 30- and 45-Hz low-pass filtering, and the aperiodic
exponent refitted over 2-30 and 2-25 Hz and adjusted for 70-110 Hz power. Brain-behaviour: Spearman correlation of psilocybin - placebo
differences, with Bayes factors and leave-one-out checks.

## Outputs and the paper

| Paper | Output |
|---|---|
| Table 1 | `behavioral_primary/descriptives_by_condition.csv`, `rat_trial/RAT_trial_descriptives.csv` |
| Table 2, Fig. 1 | `behavioral_primary/drug_effect_all_participants.csv`, `moderators_single_models.csv` |
| Table 3, Fig. 2 | `rat_trial/RAT_trial_models.csv`, `RAT_trial_session_means.csv` |
| Fig. 4 | `behavioral_primary/moderators_single_models.csv`, `moderators_simple_effects.csv`, `moderators_single_loo.csv` |
| Table 4, Figs. 5-6 | `eeg_stats/eeg_psilocybin_vs_placebo.csv`, `eeg_brain_behaviour.csv`, `topography_clusters.csv` |
| Results (muscle activity), Fig. S1 | `emg_check/emg_check_models.csv`, `emg_check_links.csv` |
| Table 5, Fig. 7 | `aut_eeg_stats/aut_eeg_psilocybin_vs_placebo.csv`, `aut_muscle_check.csv`, `aut_idea_switch_models.csv`, `aut_response_timing.csv`, `eeg_stats/topography_clusters.csv` |

## Requirements

* MATLAB (R2024b used) with EEGLAB 2024.2 and the plugins biosig,
  clean_rawdata, ICLabel, CleanLine, firfilt, dipfit (channel locations) and
  Zapline-plus.
* R (4.3) with rmarkdown, dplyr, tidyr, ggplot2, patchwork, lme4, lmerTest,
  emmeans, ordinal and BayesFactor.
* Python 3 with pandas, numpy, scipy, matplotlib, openpyxl, fooof (1.1), mne (1.x) and,
  for the category coding, openai.
