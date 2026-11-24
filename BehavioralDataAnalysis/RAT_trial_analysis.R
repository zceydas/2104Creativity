# =====================================================================
# RAT_trial_analysis.R -- trial-level RAT behaviour (psilocybin vs placebo)
# ---------------------------------------------------------------------
# Input : RAT_trials.csv from collect_rat_trials.(py|m), plus EBRWMC_Updated.csv
#         for baseline EBR / WMC and session-level accuracy.
# Usage : Rscript RAT_trial_analysis.R <RAT_trials.csv> <EBRWMC_Updated.csv> <out_dir>
#
# Questions answerable without per-trial accuracy scoring:
#   1. Do participants respond (press to answer) on fewer trials under psilocybin?
#   2. Are responses slower (log RT, responded trials)?
#   3. Do responses feel more/less insightful (rating 1-6, responded trials)?
#   4. Does the usual coupling of fast responses with high insight change?
# Every model: Dose + Period + ItemSet + (1 | participant) + (1 | item).
# Primary = Dose main effect. Secondary: with the participant's baseline value
# as covariate; Dose x (EBR + WMC); leave-one-participant-out.
# =====================================================================
suppressMessages({library(dplyr); library(lme4); library(lmerTest); library(ordinal)})
a <- commandArgs(TRUE)
trial_file <- a[1]; sess_file <- a[2]; out_dir <- a[3]
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
sink(file.path(out_dir, "RAT_trial_results.txt"), split = TRUE)

d <- read.csv(trial_file, check.names = FALSE) %>%
  filter(!is.na(TrialNo)) %>%                                  # drop summary rows
  # subject 30's session-2 file misfiled in subject 21's ses-1 folder
  filter(!(`Participant.ID` == 21 & grepl("subject30", source_file))) %>%
  mutate(ID = factor(`Participant.ID`),
         Dose = recode(Dose, "10mg/70kg" = "Psilocybin"),
         Item = factor(tolower(trimws(Solution))),
         Responded = as.integer(Recordtime > 0),
         logRT = log(RT))
stopifnot(all(count(d, ID, Session)$n == 30))
cat("Trials:", nrow(d), "| participants:", n_distinct(d$ID), "\n")
print(table(d$Dose, d$Session, useNA = "ifany"))
cat("Participants without a dose (not in allocation, dropped):",
    paste(unique(d$ID[is.na(d$Dose) | d$Dose == ""]), collapse = ", "), "\n")
d <- d %>% filter(!is.na(Dose), Dose != "")

# item set = the 30 solutions a participant saw in that session
sets <- d %>% group_by(ID, Session) %>%
  summarise(key = paste(sort(unique(as.character(Item))), collapse = ","), .groups = "drop")
lab <- sets %>% count(key, sort = TRUE) %>% mutate(ItemSet = paste0("set", row_number()))
d <- d %>% left_join(sets, by = c("ID", "Session")) %>% left_join(lab[c("key","ItemSet")], by = "key") %>%
  select(-key) %>% mutate(ItemSet = factor(ItemSet))
cat("\nItem sets by session:\n"); print(table(d$ItemSet, d$Session))

# ---- baseline moderators and baseline performance
s <- read.csv(sess_file, check.names = FALSE) %>% rename(ID = `Participant ID`) %>% mutate(ID = factor(ID))
wz <- function(x) pmax(pmin(as.numeric(scale(x)), 3), -3)
mods <- s %>% filter(Dose == "Baseline") %>% transmute(ID, EBR_win = wz(EBR), WMC_win = wz(WMC))
blv <- d %>% filter(Dose == "Baseline") %>% group_by(ID) %>%
  summarise(resp_BL = mean(Responded), logRT_BL = mean(logRT[Responded == 1]),
            ins_BL = mean(Insight[Responded == 1]), .groups = "drop") %>%
  mutate(across(-ID, ~ as.numeric(scale(.x))))

# ---- check: responses >= scored correct answers in the session-level file
chk <- d %>% group_by(ID, Session, Dose) %>% summarise(n_resp = sum(Responded), .groups = "drop") %>%
  left_join(s %>% select(ID, Session, RAT_Accuracy), by = c("ID", "Session")) %>%
  mutate(RAT_Accuracy = ifelse(RAT_Accuracy == 999, NA, RAT_Accuracy))       # 999 = missing
cat("\nSessions where scored accuracy exceeds responses (should be 0):",
    sum(chk$RAT_Accuracy > chk$n_resp, na.rm = TRUE), "of", sum(!is.na(chk$RAT_Accuracy)), "\n")
cat("Correlation responses vs RAT_Accuracy across sessions:",
    round(cor(chk$n_resp, chk$RAT_Accuracy, use = "complete.obs"), 2), "\n")

# ---- descriptives
desc <- d %>% group_by(Dose) %>% summarise(
  sessions = n_distinct(ID), resp_rate = mean(Responded),
  median_RT_resp = median(RT[Responded == 1]),
  insight_resp = mean(Insight[Responded == 1]), insight_noresp = mean(Insight[Responded == 0]),
  .groups = "drop")
cat("\nDescriptives:\n"); print(as.data.frame(desc), digits = 3)
pp <- d %>% group_by(ID, Dose) %>% summarise(resp = mean(Responded),
        rt = median(RT[Responded == 1]), ins = mean(Insight[Responded == 1]), .groups = "drop")
write.csv(pp, file.path(out_dir, "RAT_trial_participant_means.csv"), row.names = FALSE)

# ---- models (drug sessions only)
dd <- d %>% filter(Dose %in% c("Placebo", "Psilocybin")) %>% droplevels() %>%
  mutate(Dose = factor(Dose, levels = c("Placebo", "Psilocybin")), Period = factor(Session)) %>%
  left_join(mods, by = "ID") %>% left_join(blv, by = "ID")
dr <- dd %>% filter(Responded == 1) %>% mutate(zlogRT = as.numeric(scale(logRT)))
cat("\nDrug-session participants:", n_distinct(dd$ID), "| with both drug sessions:",
    sum(table(unique(dd[c("ID","Dose")])$ID) == 2), "| with baseline:", sum(unique(dd$ID) %in% blv$ID), "\n")

gc <- glmerControl(optimizer = "bobyqa")
fit <- function(kind, f, data) {
  if (kind == "glmer") glmer(f, data = data, family = binomial, control = gc) else lmer(f, data = data)
}
specs <- list(
  responded = list("glmer", Responded ~ Dose + Period + ItemSet + (1|ID) + (1|Item), dd, "resp_BL"),
  logRT     = list("lmer",  logRT     ~ Dose + Period + ItemSet + (1|ID) + (1|Item), dr, "logRT_BL"),
  insight   = list("lmer",  Insight   ~ Dose + Period + ItemSet + (1|ID) + (1|Item), dr, "ins_BL"))
row <- function(m, term, outcome, model) {
  cf <- coef(summary(m)); p <- grep("^Pr", colnames(cf))
  data.frame(outcome, model, term, estimate = cf[term, 1], se = cf[term, 2], p = cf[term, p],
             n_obs = nobs(m), n_id = ngrps(m)[["ID"]])
}
res <- list(); loo <- list()
for (o in names(specs)) {
  sp <- specs[[o]]
  m <- fit(sp[[1]], sp[[2]], sp[[3]]); res[[length(res)+1]] <- row(m, "DosePsilocybin", o, "primary")
  cat("\n=====", o, "=====\n"); print(summary(m)$coefficients, digits = 3)
  fb <- update(sp[[2]], as.formula(paste(". ~ . +", sp[[4]])))
  res[[length(res)+1]] <- row(fit(sp[[1]], fb, sp[[3]]), "DosePsilocybin", o, "+ baseline covariate")
  fm <- update(sp[[2]], . ~ . + Dose * (EBR_win + WMC_win))
  mm <- fit(sp[[1]], fm, sp[[3]])
  for (t in c("DosePsilocybin", "DosePsilocybin:EBR_win", "DosePsilocybin:WMC_win"))
    res[[length(res)+1]] <- row(mm, t, o, "moderators")
  est <- sapply(levels(droplevels(sp[[3]]$ID)), function(i)
    fixef(fit(sp[[1]], sp[[2]], filter(sp[[3]], ID != i)))[["DosePsilocybin"]])
  loo[[o]] <- data.frame(outcome = o, dropped = names(est), estimate = est)
}
# insight vs RT coupling, and ordinal check for insight
m_c <- lmer(Insight ~ Dose * zlogRT + Period + ItemSet + (1|ID) + (1|Item), data = dr)
cat("\n===== insight ~ Dose x RT =====\n"); print(summary(m_c)$coefficients, digits = 3)
for (t in c("zlogRT", "DosePsilocybin:zlogRT")) res[[length(res)+1]] <- row(m_c, t, "insight", "Dose x logRT")
m_o <- clmm(ordered(Insight) ~ Dose + Period + ItemSet + (1|ID) + (1|Item), data = dr)
co <- coef(summary(m_o))["DosePsilocybin", ]
res[[length(res)+1]] <- data.frame(outcome = "insight", model = "ordinal (clmm, log-odds)",
  term = "DosePsilocybin", estimate = co[1], se = co[2], p = co[4], n_obs = nrow(dr), n_id = n_distinct(dr$ID))

# Is lower accuracy explained by fewer attempts? Session-level split of
# RAT_Accuracy (correct / 30) into attempts (responses / 30) and precision
# (correct / responses), from the session-level scored counts.
ps <- chk %>% filter(Dose %in% c("Placebo", "Psilocybin"), !is.na(RAT_Accuracy)) %>%
  mutate(Dose = factor(Dose, levels = c("Placebo", "Psilocybin")), Period = factor(Session),
         wrong = n_resp - RAT_Accuracy)
m_acc <- glmer(cbind(RAT_Accuracy, 30 - RAT_Accuracy) ~ Dose + Period + (1|ID), data = ps, family = binomial, control = gc)
m_pre <- glmer(cbind(RAT_Accuracy, wrong) ~ Dose + Period + (1|ID), data = ps, family = binomial, control = gc)
cat("\nSession-level: correct/30 and correct/responses (precision), psilocybin vs placebo\n")
print(ps %>% group_by(Dose) %>% summarise(sessions = n(), correct = mean(RAT_Accuracy),
      responses = mean(n_resp), precision = mean(RAT_Accuracy / pmax(n_resp, 1))), digits = 3)
res[[length(res)+1]] <- row(m_acc, "DosePsilocybin", "accuracy (correct/30)", "session-level binomial")
res[[length(res)+1]] <- row(m_pre, "DosePsilocybin", "precision (correct/responses)", "session-level binomial")

R <- bind_rows(res); rownames(R) <- NULL
cat("\n===== Summary (psilocybin - placebo; responded in log-odds, logRT in log s, insight in rating points) =====\n")
print(R, digits = 3)
L <- bind_rows(loo)
cat("\nLeave-one-participant-out range of the Dose estimate:\n")
print(L %>% group_by(outcome) %>% summarise(min = min(estimate), max = max(estimate),
      all_same_sign = length(unique(sign(estimate))) == 1), digits = 3)
write.csv(R, file.path(out_dir, "RAT_trial_models.csv"), row.names = FALSE)
write.csv(L, file.path(out_dir, "RAT_trial_LOO.csv"), row.names = FALSE)
# trial table ready for joining to eeg_trial_features.csv (subject x ses_folder x TrialNo = test_trial)
write.csv(d %>% select(Participant.ID = ID, ses_folder, Session, Dose, test_trial = TrialNo, Item, ItemSet,
                       Responded, RT, Insight, Accuracy, source_file),
          file.path(out_dir, "RAT_trials_clean.csv"), row.names = FALSE)
sink()
