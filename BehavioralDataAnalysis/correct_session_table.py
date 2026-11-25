"""Correct the session table (EBRWMC_Updated.csv) from the trial-level data.

Usage: python3 correct_session_table.py EBRWMC_Updated.csv RAT_trials_scored.csv [aut_all_items_coded.csv]

The original table is kept as EBRWMC_Updated_original_backup.csv (written once,
never overwritten) and the corrections are always applied to that original;
every changed cell is listed in EBRWMC_corrections.csv.

RAT (from the hand-scored trial files): RAT_Accuracy = number correct;
RAT_Accurate_Insight = mean insight on correct trials; RAT_Inaccurate_Insight =
mean on answered (transcribed) incorrect trials; RAT_N/A_Insight = mean on
trials without a transcribed answer. A mean over no trials keeps the table's
convention (0). Sessions without scored trial data are left unchanged.

AUT fluency (optional third file): fluency = the number of transcribed
responses of the session. This reproduces the table in 83 sessions; it fills
two sessions without a score (999) and corrects four sessions with a lower
count (see PROTOCOL_DEVIATIONS.md).
"""
import sys, os, shutil
import numpy as np, pandas as pd

table, trials = sys.argv[1:3]
aut_file = sys.argv[3] if len(sys.argv) > 3 else None
backup = table.replace(".csv", "_original_backup.csv")
if not os.path.exists(backup):
    shutil.copy2(table, backup)
s = pd.read_csv(backup)                       # always correct from the original
key = s.columns[0]
out = s.copy()
log = []

def set_cell(i, col, val, source):
    old = s.at[i, col]
    out.at[i, col] = val
    log.append(dict(participant=s.at[i, key], session=s.at[i, "Session"], dose=s.at[i, "Dose"],
                    column=col, old=old, new=val, source=source))

# ---- RAT
t = pd.read_csv(trials, keep_default_na=False)
def mean_or0(x): return float(x.mean()) if len(x) else 0.0
rat = {}
for (sub, ses), d in t.groupby(["Participant.ID", "Session"]):
    rat[(sub, ses)] = {
        "RAT_Accuracy": int(d.Correct.sum()),
        "RAT_Accurate_Insight": mean_or0(d.Insight[d.Correct == 1]),
        "RAT_Inaccurate_Insight": mean_or0(d.Insight[(d.Answered == 1) & (d.Correct == 0)]),
        "RAT_N/A_Insight": mean_or0(d.Insight[d.Answered == 0])}
for i, r in s.iterrows():
    v = rat.get((r[key], r["Session"]))
    if v is None: continue
    for col, val in v.items():
        old = float(r[col])
        same = np.isclose(old, val, atol=0.011) or (old == 999 and val == 0 and col != "RAT_Accuracy")
        if not same:
            set_cell(i, col, int(val) if col == "RAT_Accuracy" else round(val, 4), "RAT trial files")

# ---- AUT fluency
if aut_file:
    n_resp = pd.read_csv(aut_file).groupby(["Subject", "Session"]).size()
    for i, r in s.iterrows():
        k = (r[key], r["Session"])
        if k in n_resp.index and r["AUT_Fluency"] != n_resp[k]:
            set_cell(i, "AUT_Fluency", int(n_resp[k]), "AUT transcribed responses")

out.to_csv(table, index=False)
L = pd.DataFrame(log)
L.to_csv(os.path.join(os.path.dirname(table), "EBRWMC_corrections.csv"), index=False)
print(L.to_string(index=False) if len(L) else "no changes")
