# =====================================================================
# RAT_trial_analysis.R -- trial-level RAT behaviour (psilocybin vs placebo)
# ---------------------------------------------------------------------
# Input : RAT_trials_scored.csv from build_rat_scored.py (hand-scored trial
#         files), plus EBRWMC_Updated.csv for baseline EBR / WMC.
# Usage : Rscript RAT_trial_analysis.R <RAT_trials_scored.csv> <EBRWMC_Updated.csv> <out_dir>
#
# Trial outcomes (drug sessions):
#   answered   gave a (transcribed) answer within the 30-s limit        all trials
#   correct    gave the correct answer                                  all trials
#   precision  correct | answered                                       answered trials
#   logRT      log time to answer                                       answered trials
#   insight    insight rating 1-6                                       answered trials
#   insight_sol  "insight" solution (rating >= 4) vs analytic, among correct trials
# Every model: Dose + Period + ItemSet + (1 + Dose | participant) + (1 | item).
# The by-participant Dose slope is needed: without it, trial-level models treat
# 30 trials per session as independent evidence about the drug effect and give
# p-values that are too small (especially for participant-level moderators).
# Main term = Dose. Checks: random-intercept-only fit; baseline covariate;
# Dose x WMC and Dose x EBR, each in its own model (and jointly);
# leave-one-participant-out; insight ~ Dose x correctness; insight ~ Dose x RT;
# ordinal insight model; insight cut-off >= 5. All trial-level analyses are
# exploratory. Confidence intervals are Wald 95% intervals.
#
# Outputs (out_dir): RAT_trial_results.txt (printed log), RAT_trial_descriptives.csv
# (session proportions, mean +- SD by condition), RAT_trial_session_means.csv,
# RAT_trial_models.csv, RAT_trial_LOO.csv, RAT_trials_clean.csv
# =====================================================================
suppressMessages({library(dplyr); library(lme4); library(lmerTest); library(ordinal)})
a <- commandArgs(TRUE)
trial_file <- a[1]; sess_file <- a[2]; out_dir <- a[3]
INSIGHT_CUT <- 4                       # rating >= 4 on the 1-6 scale = insight
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
sink(file.path(out_dir, "RAT_trial_results.txt"), split = TRUE)

d <- read.csv(trial_file, check.names = FALSE, na.strings = c("NA")) %>%
  mutate(ID = factor(`Participant.ID`), Item = factor(Solution),
         logRT = log(RT), ses_folder = paste0("ses-", Session - 1))
stopifnot(all(count(d, ID, Session)$n == 30))
cat("Trials:", nrow(d), "| participants:", n_distinct(d$ID), "| sessions:", nrow(distinct(d, ID, Session)), "\n")
print(table(d$Dose, d$Session))

sets <- d %>% group_by(ID, Session) %>%
  summarise(key = paste(sort(unique(as.character(Item))), collapse = ","), .groups = "drop")
lab <- sets %>% count(key, sort = TRUE) %>% mutate(ItemSet = paste0("set", row_number()))
d <- d %>% left_join(sets, by = c("ID", "Session")) %>% left_join(lab[c("key", "ItemSet")], by = "key") %>%
  select(-key) %>% mutate(ItemSet = factor(ItemSet))
cat("\nItem sets by session:\n"); print(table(d$ItemSet, d$Session))

# ---- baseline moderators and baseline performance
s <- read.csv(sess_file, check.names = FALSE) %>% rename(ID = `Participant ID`) %>% mutate(ID = factor(ID))
wz <- function(x) pmax(pmin(as.numeric(scale(x)), 3), -3)
# EBR of 0 = eyes kept closed despite instructions (no valid blink rate) -> missing
s$EBR[!is.na(s$EBR) & s$EBR == 0] <- NA
mods <- s %>% filter(Dose == "Baseline") %>% transmute(ID, EBR_win = wz(EBR), WMC_win = wz(WMC))
blv <- d %>% filter(Dose == "Baseline") %>% group_by(ID) %>%
  summarise(answered_BL = mean(Answered), correct_BL = mean(Correct),
            precision_BL = mean(Correct[Answered == 1]),
            logRT_BL = mean(logRT[Answered == 1]), insight_BL = mean(Insight[Answered == 1]),
            insight_sol_BL = mean(Insight[Correct == 1] >= INSIGHT_CUT), .groups = "drop") %>%
  mutate(across(-ID, ~ as.numeric(scale(.x))))

# ---- descriptives
desc <- d %>% group_by(Dose) %>% summarise(
  sessions = n_distinct(ID), answered = mean(Answered), correct = mean(Correct),
  precision = mean(Correct[Answered == 1]), median_RT = median(RT[Answered == 1]),
  insight_correct = mean(Insight[Correct == 1]),
  insight_incorrect = mean(Insight[Answered == 1 & Correct == 0]),
  insight_noanswer = mean(Insight[Answered == 0]),
  pct_insight_solutions = mean(Insight[Correct == 1] >= INSIGHT_CUT), .groups = "drop")
cat("\nDescriptives (proportions of trials; RT in s; insight 1-6):\n"); print(as.data.frame(desc), digits = 3)
pp <- d %>% group_by(ID, Session, Dose) %>% summarise(answered = mean(Answered), correct = mean(Correct),
        precision = mean(Correct[Answered == 1]), rt = median(RT[Answered == 1]),
        insight = mean(Insight[Answered == 1]), insight_sol = mean(Insight[Correct == 1] >= INSIGHT_CUT),
        .groups = "drop")
write.csv(pp, file.path(out_dir, "RAT_trial_session_means.csv"), row.names = FALSE)
# mean +- SD over sessions (participants) per condition
pd <- pp %>% group_by(Dose) %>%
  summarise(sessions = n(), across(c(answered, correct, precision, rt),
                                   list(mean = ~ mean(.x, na.rm = TRUE), sd = ~ sd(.x, na.rm = TRUE))),
            .groups = "drop")
cat("
Session proportions, mean and SD over sessions:\n"); print(as.data.frame(pd), digits = 3)
write.csv(pd, file.path(out_dir, "RAT_trial_descriptives.csv"), row.names = FALSE)

# Session-level check (one value per session; no trial-level assumptions)
ps <- pp %>% filter(Dose != "Baseline") %>% mutate(Dose = factor(Dose, levels = c("Placebo", "Psilocybin")))
cat("\nSession-level check, psilocybin - placebo (proportion of trials):\n")
for (v in c("answered", "correct", "precision")) {
  cf <- coef(summary(lmer(as.formula(paste(v, "~ Dose + factor(Session) + (1|ID)")), data = ps)))["DosePsilocybin", ]
  w <- ps %>% select(ID, Dose, all_of(v)) %>% tidyr::pivot_wider(names_from = Dose, values_from = all_of(v)) %>% na.omit()
  cat(sprintf("  %-9s %+.3f  p = %.3f | %d paired participants, lower under psilocybin in %d, Wilcoxon p = %.3f\n",
              v, cf[1], cf[5], nrow(w), sum(w$Psilocybin < w$Placebo),
              wilcox.test(w$Psilocybin, w$Placebo, paired = TRUE, exact = FALSE)$p.value))
}

# ---- models (drug sessions only)
dd <- d %>% filter(Dose %in% c("Placebo", "Psilocybin")) %>% droplevels() %>%
  mutate(Dose = factor(Dose, levels = c("Placebo", "Psilocybin")), Period = factor(Session),
         insight_sol = as.integer(Insight >= INSIGHT_CUT)) %>%
  left_join(mods, by = "ID") %>% left_join(blv, by = "ID")
da <- dd %>% filter(Answered == 1) %>%
  mutate(zlogRT = as.numeric(scale(logRT)), Outcome = factor(ifelse(Correct == 1, "correct", "incorrect")))
dc <- dd %>% filter(Correct == 1)
cat("\nDrug-session participants:", n_distinct(dd$ID), "| with both drug sessions:",
    sum(table(distinct(dd, ID, Dose)$ID) == 2), "| with baseline:", sum(unique(dd$ID) %in% blv$ID), "\n")

gc <- glmerControl(optimizer = "bobyqa")
fit <- function(kind, f, data)
  if (kind == "glmer") glmer(f, data = data, family = binomial, control = gc) else lmer(f, data = data)
base <- . ~ Dose + Period + ItemSet + (1 + Dose|ID) + (1|Item)
specs <- list(   # kind, response, data, baseline covariate
  answered    = list("glmer", "Answered",    dd, "answered_BL"),
  correct     = list("glmer", "Correct",     dd, "correct_BL"),
  precision   = list("glmer", "Correct",     da, "precision_BL"),
  logRT       = list("lmer",  "logRT",       da, "logRT_BL"),
  insight     = list("lmer",  "Insight",     da, "insight_BL"),
  insight_sol = list("glmer", "insight_sol", dc, "insight_sol_BL"))
row <- function(m, term, outcome, model) {
  cf <- coef(summary(m)); p <- grep("^Pr", colnames(cf))
  data.frame(outcome, model, term, estimate = cf[term, 1], se = cf[term, 2],
             lo = cf[term, 1] - qnorm(0.975) * cf[term, 2], hi = cf[term, 1] + qnorm(0.975) * cf[term, 2],
             stat = cf[term, grep("value$", colnames(cf))], p = cf[term, p],
             n_obs = nobs(m), n_id = ngrps(m)[["ID"]])
}
res <- list(); loo <- list()
for (o in names(specs)) {
  sp <- specs[[o]]
  f0 <- update(base, as.formula(paste(sp[[2]], "~ .")))
  m <- fit(sp[[1]], f0, sp[[3]])
  cat("\n=====", o, "=====\n"); print(summary(m)$coefficients, digits = 3)
  res[[length(res) + 1]] <- row(m, "DosePsilocybin", o, "primary")
  fi <- update(f0, . ~ . - (1 + Dose | ID) + (1 | ID))
  res[[length(res) + 1]] <- row(fit(sp[[1]], fi, sp[[3]]), "DosePsilocybin", o, "random intercept only")
  fb <- update(f0, as.formula(paste(". ~ . +", sp[[4]])))
  res[[length(res) + 1]] <- row(fit(sp[[1]], fb, sp[[3]]), "DosePsilocybin", o, "+ baseline covariate")
  # Each moderator in its own model (WMC: all participants; EBR: valid EBR only),
  # and both together as a sensitivity analysis
  for (md in c("WMC_win", "EBR_win")) {
    ms <- fit(sp[[1]], update(f0, as.formula(paste(". ~ . + Dose *", md))), filter(sp[[3]], !is.na(.data[[md]])))
    res[[length(res) + 1]] <- row(ms, paste0("DosePsilocybin:", md), o, "moderator (own model)")
  }
  mm <- fit(sp[[1]], update(f0, . ~ . + Dose * (EBR_win + WMC_win)), sp[[3]])
  for (t in c("DosePsilocybin:EBR_win", "DosePsilocybin:WMC_win"))
    res[[length(res) + 1]] <- row(mm, t, o, "moderators (joint)")
  loo[[o]] <- bind_rows(lapply(levels(droplevels(sp[[3]]$ID)), function(i) {
    cf <- coef(summary(fit(sp[[1]], f0, filter(sp[[3]], ID != i))))
    data.frame(outcome = o, term = "DosePsilocybin", dropped = i, estimate = cf["DosePsilocybin", 1],
               p = cf["DosePsilocybin", grep("^Pr", colnames(cf))])
  }))
}

# Insight by answer type: are correct answers rated more insightful than errors,
# and does psilocybin change that (the "insight gap" / false insight)?
m_g <- lmer(Insight ~ Dose * Outcome + Period + ItemSet + (1 + Dose|ID) + (1|Item), data = da)
cat("\n===== insight ~ Dose x correct/incorrect =====\n"); print(summary(m_g)$coefficients, digits = 3)
for (t in c("Outcomeincorrect", "DosePsilocybin:Outcomeincorrect"))
  res[[length(res) + 1]] <- row(m_g, t, "insight", "Dose x answer type")
# Insight vs speed of answering
m_c <- lmer(Insight ~ Dose * zlogRT + Period + ItemSet + (1 + Dose|ID) + (1|Item), data = da)
cat("\n===== insight ~ Dose x RT =====\n"); print(summary(m_c)$coefficients, digits = 3)
for (t in c("zlogRT", "DosePsilocybin:zlogRT")) res[[length(res) + 1]] <- row(m_c, t, "insight", "Dose x logRT")
# Ordinal check of the insight rating, and a stricter insight cut-off
m_o <- clmm(ordered(Insight) ~ Dose + Period + ItemSet + (1 + Dose|ID) + (1|Item), data = da)
co <- coef(summary(m_o))["DosePsilocybin", ]
res[[length(res) + 1]] <- data.frame(outcome = "insight", model = "ordinal (clmm)", term = "DosePsilocybin",
  estimate = co[1], se = co[2], lo = co[1] - qnorm(0.975) * co[2], hi = co[1] + qnorm(0.975) * co[2],
  stat = co[3], p = co[4], n_obs = nrow(da), n_id = n_distinct(da$ID))
m_s <- glmer(I(Insight >= 5) ~ Dose + Period + ItemSet + (1 + Dose|ID) + (1|Item), data = dc, family = binomial, control = gc)
res[[length(res) + 1]] <- row(m_s, "DosePsilocybin", "insight_sol", "cut-off >= 5")

# Leave-one-participant-out for the moderator effects reported in the paper
for (x in list(c("insight", "WMC_win"), c("correct", "EBR_win"))) {
  sp <- specs[[x[1]]]; tm <- paste0("DosePsilocybin:", x[2])
  f <- update(base, as.formula(paste(sp[[2]], "~ . + Dose *", x[2])))
  dat <- filter(sp[[3]], !is.na(.data[[x[2]]]))
  r <- bind_rows(lapply(levels(droplevels(dat$ID)), function(i) {
    cf <- coef(summary(fit(sp[[1]], f, filter(dat, ID != i))))
    data.frame(outcome = x[1], term = tm, dropped = i, estimate = cf[tm, 1], p = cf[tm, grep("^Pr", colnames(cf))])
  }))
  loo[[paste(x, collapse = " x ")]] <- r
}

R <- bind_rows(res); rownames(R) <- NULL
# odds ratios (binary outcomes) and ratios (log RT): exponentiated estimate and CI
R <- R %>% mutate(exp_estimate = exp(estimate), exp_lo = exp(lo), exp_hi = exp(hi))
cat("\n===== Summary (binary outcomes: log-odds, exp_* = odds ratio; logRT: log s, exp_* = ratio; insight: rating points) =====\n")
print(R, digits = 3)
L <- bind_rows(loo) %>% mutate(term = coalesce(term, "DosePsilocybin"))
cat("\nLeave-one-participant-out range:\n")
print(as.data.frame(L %>% group_by(outcome, term) %>% summarise(min = min(estimate), max = max(estimate),
      same_sign = length(unique(sign(estimate))) == 1, p_max = max(p, na.rm = TRUE),
      most_influential = dropped[which.max(coalesce(p, -1))], .groups = "drop")), digits = 3)
write.csv(R, file.path(out_dir, "RAT_trial_models.csv"), row.names = FALSE)
write.csv(L, file.path(out_dir, "RAT_trial_LOO.csv"), row.names = FALSE)
# Trial table for joining to eeg_trial_features.csv (subject x ses_folder x test_trial)
write.csv(d %>% transmute(Participant.ID = ID, ses_folder, Session, Dose, test_trial = TrialNo, Item, ItemSet,
                          KeyPressed, Answered, Correct, RT, Insight, Response, source_file),
          file.path(out_dir, "RAT_trials_clean.csv"), row.names = FALSE)
sink()
