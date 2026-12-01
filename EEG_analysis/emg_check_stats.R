# emg_check_stats.R
# Tests whether the psilocybin effects on the RAT EEG reflect scalp-muscle
# (EMG) activity, using the output of RAT_emg_check.m.
#
# 1. Muscle index: power at 70-110 and 130-170 Hz (little neural signal at the
#    scalp; line harmonics avoided) and 30-45 Hz, per region and window.
# 2. Kept independent components classified mainly as muscle (below the 0.8
#    removal threshold).
# 3. Lempel-Ziv complexity after low-pass filtering at 30 and 45 Hz.
# 4. Aperiodic exponent fitted over 2-40, 2-30 and 2-25 Hz (RAT and AUT).
# 5. LZc and exponent with 70-110 Hz power (all channels) as a covariate.
# 6. Across participants: psilocybin - placebo change in high-frequency power
#    vs the changes in 30-45 Hz power, LZc and exponent (Spearman).
# Models: value ~ Dose + baseline + Period + (1 | participant), as in
# EEG_stats.Rmd, with the same session and region exclusions.
#
# Usage:  Rscript emg_check_stats.R [project folder]   (default ../..)
# Inputs (under <project>/analysis/):
#   features_emg/emg_roi_spectra.csv, emg_lzc_lowpass.csv, emg_ic_residual.csv  (RAT_emg_check.m)
#   features/eeg_aperiodic.csv, eeg_aperiodic_2_30.csv, eeg_aperiodic_2_25.csv (fit_aperiodic.py)
#   aut_features/aut_aperiodic*.csv, features/eeg_session_lzc.csv
#   eeg_stats/eeg_exclusions.csv, aut_eeg_stats/aut_eeg_exclusions.csv          (EEG_stats.Rmd, AUT_EEG_stats.Rmd)
#   <project>/qc/QC_summary_ica1hz.csv                                         (interpolated channels)
# The 2-30 and 2-25 Hz fits:  python fit_aperiodic.py <spectra.csv> <out.csv> 2 30
# Outputs: analysis/emg_check/emg_check_models.csv, emg_check_links.csv
suppressPackageStartupMessages({library(dplyr); library(tidyr); library(lme4); library(lmerTest)})

args <- commandArgs(trailingOnly = TRUE)
PROJ <- if (length(args)) args[1] else "../.."
A   <- function(...) file.path(PROJ, "analysis", ...)
out_dir <- A("emg_check"); dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
MIN_R2 <- 0.9

dose_of <- c(baseline = "Baseline", placebo = "Placebo", drug = "Psilocybin")
rd <- function(f) read.csv(f) %>% mutate(Participant.ID = factor(subjNum),
  Dose = factor(dose_of[condition], levels = c("Baseline", "Placebo", "Psilocybin")),
  Session = as.integer(sub("ses-", "", session)) + 1)

# ---- exclusions: sessions (EEG_stats.Rmd, Analysis 1) and regions with > half of channels interpolated
exA <- read.csv(A("eeg_stats/eeg_exclusions.csv")) %>% filter(!A_excluded)
exU <- read.csv(A("aut_eeg_stats/aut_eeg_exclusions.csv")) %>% filter(!excluded)
qc  <- read.csv(file.path(PROJ, "qc/QC_summary_ica1hz.csv")) %>%
  mutate(subjNum = as.integer(sub("sub-2104", "", subject)), chan_removed = coalesce(chan_removed, ""))
roi_chans <- list(FM = c("Fz","FCz","Cz"), POST = c("Pz","POz","Oz","P3","P4","PO3","PO4","O1","O2"),
                  RTEMP = c("T8","TP8","FT8","C6","CP6"), LTEMP = c("T7","TP7","FT7","C5","CP5"),
                  FP = c("Fp1","Fpz","Fp2","AF7","AF8"), CENT = c("Cz","C1","C2","CPz","CP1","CP2"))
roi_bad <- bind_rows(lapply(names(roi_chans), function(r) qc %>% rowwise() %>%
    mutate(roi = r, bad = mean(roi_chans[[r]] %in% strsplit(chan_removed, " +")[[1]]) > 0.5) %>%
    ungroup() %>% select(subjNum, session, roi, bad))) %>%
  group_by(subjNum, session, roi) %>% summarise(bad = any(bad), .groups = "drop")
keep_rat <- function(d) d %>% semi_join(exA, by = c("subjNum", "session")) %>%
  left_join(roi_bad, by = c("subjNum", "session", "roi")) %>% filter(!coalesce(bad, FALSE)) %>% select(-bad)
keep_aut <- function(d) d %>% semi_join(exU, by = c("subjNum", "session"))

# one value per session (weighted mean over files of a session)
per_session <- function(d, value, w = NULL) {
  d$w_ <- if (is.null(w)) 1 else pmax(d[[w]], 1)
  d %>% group_by(Participant.ID, subjNum, session, Dose, Session) %>%
    summarise(value = weighted.mean(.data[[value]], w_), .groups = "drop")
}

fit <- function(d, label, covar = NULL) {
  bl <- d %>% filter(Dose == "Baseline") %>% select(Participant.ID, BL = value)
  dd <- d %>% filter(Dose != "Baseline") %>% droplevels() %>% left_join(bl, by = "Participant.ID") %>%
    mutate(BL_c = BL - mean(BL, na.rm = TRUE), Period = factor(Session)) %>% filter(!is.na(value), !is.na(BL_c))
  form <- "value ~ Dose + BL_c + Period + (1 | Participant.ID)"
  if (!is.null(covar)) {
    dd <- dd %>% left_join(covar, by = c("Participant.ID", "session")) %>% filter(!is.na(cov)) %>% mutate(cov = cov - mean(cov))
    form <- sub("Period", "Period + cov", form)
  }
  s <- coef(summary(lmer(as.formula(form), data = dd)))["DosePsilocybin", ]
  w <- dd %>% select(Participant.ID, Dose, value) %>% pivot_wider(names_from = Dose, values_from = value) %>%
    filter(!is.na(Placebo), !is.na(Psilocybin))
  data.frame(check = label, covariate = !is.null(covar), n = n_distinct(dd$Participant.ID),
             placebo = mean(dd$value[dd$Dose == "Placebo"]), psilocybin = mean(dd$value[dd$Dose == "Psilocybin"]),
             b = s[["Estimate"]], se = s[["Std. Error"]], df = s[["df"]], t = s[["t value"]], p = s[["Pr(>|t|)"]],
             d_z = mean(w$Psilocybin - w$Placebo) / sd(w$Psilocybin - w$Placebo)) %>%
    mutate(lo = b - qt(.975, df) * se, hi = b + qt(.975, df) * se)
}
rois <- c("ALL", names(roi_chans))
res <- list()

# ---- 1. band power from the 1-200 Hz spectra
spec <- keep_rat(rd(A("features_emg/emg_roi_spectra.csv")))
bands <- list("30-45 Hz" = c(30, 45), "70-110 Hz" = c(70, 110), "130-170 Hz" = c(130, 170))
bp <- bind_rows(lapply(names(bands), function(b) spec %>% filter(freq >= bands[[b]][1], freq < bands[[b]][2]) %>%
  group_by(Participant.ID, subjNum, session, Dose, Session, file, window, roi, n_trials) %>%
  summarise(power_dB = 10 * log10(mean(power)), .groups = "drop") %>% mutate(band = b)))
bp_s <- function(b, r, win) per_session(bp %>% filter(band == b, roi == r, window == win), "power_dB", "n_trials")
for (b in names(bands)) for (win in c("think_all", "fix")) for (r in rois)
  res[[length(res) + 1]] <- fit(bp_s(b, r, win), sprintf("power %s, %s, %s (dB)", b, win, r))
hf <- bp_s("70-110 Hz", "ALL", "think_all") %>% select(Participant.ID, session, cov = value)

# ---- 2. kept muscle components
ic <- rd(A("features_emg/emg_ic_residual.csv")) %>% semi_join(exA, by = c("subjNum", "session"))
for (v in c("n_ic_kept", "n_kept_muscle_max", "sum_muscle_prob_kept"))
  res[[length(res) + 1]] <- fit(per_session(ic, v), paste("kept ICs:", v))

# ---- 3. LZc: broadband (paper) and low-pass
lz_b <- keep_rat(rd(A("features/eeg_session_lzc.csv")) %>% filter(window == "think_all"))
lz_f <- keep_rat(rd(A("features_emg/emg_lzc_lowpass.csv")))
lz_s <- function(r, cut = NA) if (is.na(cut)) per_session(lz_b %>% filter(roi == r), "lzc", "n_segments") else
  per_session(lz_f %>% filter(roi == r, lowpass_hz == cut), "lzc", "n_segments")
for (r in rois) {
  if (r %in% lz_b$roi) res[[length(res) + 1]] <- fit(lz_s(r), paste("LZc broadband,", r))
  for (cut in c(45, 30)) res[[length(res) + 1]] <- fit(lz_s(r, cut), sprintf("LZc low-pass %d Hz, %s", cut, r))
}
res[[length(res) + 1]] <- fit(lz_s("ALL"), "LZc broadband, ALL", covar = hf)
res[[length(res) + 1]] <- fit(lz_s("ALL", 30), "LZc low-pass 30 Hz, ALL", covar = hf)

# ---- 4-5. aperiodic exponent over three fit ranges
ap_rat <- function(rng) keep_rat(rd(A(sprintf("features/eeg_aperiodic%s.csv", rng))) %>%
  filter(window == "think_all", roi == "ALL", r_squared >= MIN_R2)) %>% per_session("exponent")
ap_aut <- function(rng) keep_aut(rd(A(sprintf("aut_features/aut_aperiodic%s.csv", rng))) %>%
  filter(window == "think", roi == "ALL", r_squared >= MIN_R2)) %>% per_session("exponent")
for (rng in c("", "_2_30", "_2_25")) {
  lab <- if (rng == "") "2-40 Hz" else sub("_(\\d+)_(\\d+)", "\\1-\\2 Hz", rng)
  res[[length(res) + 1]] <- fit(ap_rat(rng), paste("RAT exponent", lab, "ALL"))
  res[[length(res) + 1]] <- fit(ap_rat(rng), paste("RAT exponent", lab, "ALL"), covar = hf)
  res[[length(res) + 1]] <- fit(ap_aut(rng), paste("AUT exponent", lab, "ALL"))
}
models <- bind_rows(res)
write.csv(models, file.path(out_dir, "emg_check_models.csv"), row.names = FALSE)

# ---- 6. across participants
change <- function(d) d %>% filter(Dose != "Baseline") %>% select(Participant.ID, Dose, value) %>%
  pivot_wider(names_from = Dose, values_from = value) %>% transmute(Participant.ID, d = Psilocybin - Placebo) %>% filter(!is.na(d))
X <- list("70-110 Hz RTEMP" = change(bp_s("70-110 Hz", "RTEMP", "think_all")),
          "70-110 Hz ALL"   = change(bp_s("70-110 Hz", "ALL", "think_all")))
Y <- list("30-45 Hz RTEMP" = change(bp_s("30-45 Hz", "RTEMP", "think_all")),
          "LZc broadband ALL" = change(lz_s("ALL")), "LZc low-pass 30 Hz ALL" = change(lz_s("ALL", 30)),
          "exponent 2-40 Hz ALL" = change(ap_rat("")))
links <- bind_rows(lapply(names(X), function(x) bind_rows(lapply(names(Y), function(y) {
  j <- inner_join(X[[x]], Y[[y]], by = "Participant.ID")
  ct <- cor.test(j$d.x, j$d.y, method = "spearman", exact = FALSE)
  data.frame(x = x, y = y, n = nrow(j), rho = unname(ct$estimate), p = ct$p.value)
}))))
write.csv(links, file.path(out_dir, "emg_check_links.csv"), row.names = FALSE)

options(width = 200)
print(models %>% select(check, covariate, n, b, lo, hi, t, p, d_z) %>% mutate(across(where(is.numeric), ~ signif(.x, 3))), row.names = FALSE)
print(links %>% mutate(across(where(is.numeric), ~ signif(.x, 3))), row.names = FALSE)
