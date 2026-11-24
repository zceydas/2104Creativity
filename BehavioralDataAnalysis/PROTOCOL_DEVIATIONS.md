# 2104 Creativity: protocol deviations and data-file issues

| Participant | Session | Task / data | Issue | Handling |
|---|---|---|---|---|
| 16 | 3 (placebo) | AUT | Given the same item set (bottle, cord, paperclip) as in Session 2 (psilocybin) instead of book/tin can/towel. About 16 of 46 Session 3 responses repeat Session 2 ideas. Confirmed administration error. | AUT data from both drug sessions excluded (`aut_exclude_ids` in PrimaryAnalysis.Rmd). Baseline AUT and all RAT data retained. |
| 30 | 1 (baseline) | RAT EEG | Recording saved as `sub-21040021_ses-0_RAT.bdf` in subject 30's folder. BDF start 14.07.23 11:06:57 matches `TestResults1_subject30_14-Jul-2023.xlsx` (subject 21's own baseline: 12.07.23 10:10:33); all 30 trials match subject 30's responses and RTs (median RT difference 0.002 s). | Subject 30's own recording, mislabelled. Kept. |
| 30 | 2 | RAT behaviour | A scored copy of `TestResults2_subject30_17-Jul-2023.xlsx` is stored in subject 21's `ses-1` folder; an unscored copy is in subject 30's own `ses-1` folder. | Use subject 30's folder for trial data; the scored copy in 21's folder is the source of per-trial accuracy for this session. |
| 75 | 1 (baseline) | RAT EEG | Two recordings: `…-RAT` (22 prompts, aborted) and `…-RAT-2` (35 prompts, complete). The task writes results only at the end, so behaviour comes from the complete run; its first ~17 test items had already been seen in the aborted run. | EEG uses `RAT-2` only (`EXCLUDE_FILES` in RAT_eeg_features.m). Baseline enters analyses only as a covariate. |
| 17, 18 | 1 (baseline) | RAT EEG | File names `…_ses0_RAT1` and `…_ses-prep_RAT`. | Checked; valid baseline recordings. |
| 12 | 1 (baseline) | RAT EEG | Only 15 of 35 prompts recorded. | Session-level features from 15 trials; trial numbers may be offset, so check before trial-level joining. |
| several | — | RAT scoring | Hand-scored trial files (SharePoint) vs `EBRWMC_Updated.csv` totals: 12 S1 18 vs 17, 12 S2 17 vs 16, 57 S3 13 vs 12, 60 S1 12 vs 15, 74 S1 11 vs 999 (missing in table). 46 S1 and 47 S1 carry two scoring blocks that differ by one trial. | Treated as entry errors: the table's RAT columns were recomputed from the trial files (`correct_rat_table.py`; original kept as `EBRWMC_Updated_original_backup.csv`, every change in `EBRWMC_RAT_corrections.csv`). This also fills 74 S1 and the missing insight means for 75, and corrects insight means for 35 S3, 45 S3, 47 S1. For 45/46/47 the scoring block matching the table is used (`build_rat_scored.py`). |
| 40, 53 | 40 S3, 53 S2 | RAT scoring | No scored copy on SharePoint (raw task output only). | Excluded from trial-level accuracy analyses until scored. |
| 19 | 1, 2 | RAT | Key pressed on 25 (S1) and 18 (S2) trials, but only 7 and 14 transcribed answers. | "Answered" is defined from the transcription, not the key press. |
| 21, 30 | 1 (baseline) | Eye blink rate | EBR recorded as 0: participants kept their eyes closed despite instructions. | No valid EBR; treated as missing. Drug effects and WMC moderation use all participants; EBR moderation uses the 28 with a valid EBR (each moderator in its own model; joint model as sensitivity). |

Identified 2026-11-23/24 from `Data/Raw/aut_all_items_coded.csv`, `qc/QC_summary_ica1hz.csv`, `analysis/features/eeg_session_info.csv`, BDF headers and `Data/Raw/RAT_trials.csv`.

**Validation:** EEG trial events match the behavioural `TestResults` files in 74 of 75 sessions (responses agree on all 30 trials; RTs within milliseconds). The only mismatch is the misfiled subject 30 file in subject 21's folder.
