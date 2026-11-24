"""Correct the RAT columns of EBRWMC_Updated.csv from the hand-scored trial data.

Usage: python3 correct_rat_table.py EBRWMC_Updated.csv RAT_trials_scored.csv
The original is kept as EBRWMC_Updated_original_backup.csv (written once, never
overwritten); every changed cell is listed in EBRWMC_RAT_corrections.csv.
Rules (from the trial files): RAT_Accuracy = number correct; RAT_Accurate_Insight
= mean insight on correct trials; RAT_Inaccurate_Insight = mean on answered
(transcribed) incorrect trials; RAT_N/A_Insight = mean on trials without a
transcribed answer. A mean over no trials keeps the table's convention (0).
Sessions without scored trial data are left unchanged.
"""
import sys, os, shutil
import numpy as np, pandas as pd

table, trials = sys.argv[1:3]
backup = table.replace(".csv", "_original_backup.csv")
if not os.path.exists(backup):
    shutil.copy2(table, backup)
s = pd.read_csv(backup)                       # always correct from the original
key = s.columns[0]
t = pd.read_csv(trials, keep_default_na=False)

def mean_or0(x): return float(x.mean()) if len(x) else 0.0
new = {}
for (sub, ses), d in t.groupby(["Participant.ID", "Session"]):
    new[(sub, ses)] = {
        "RAT_Accuracy": int(d.Correct.sum()),
        "RAT_Accurate_Insight": mean_or0(d.Insight[d.Correct == 1]),
        "RAT_Inaccurate_Insight": mean_or0(d.Insight[(d.Answered == 1) & (d.Correct == 0)]),
        "RAT_N/A_Insight": mean_or0(d.Insight[d.Answered == 0])}

log = []
out = s.copy()
for i, r in s.iterrows():
    v = new.get((r[key], r["Session"]))
    if v is None: continue
    for col, val in v.items():
        old = float(r[col])
        same = np.isclose(old, val, atol=0.011) or (old == 999 and val == 0 and col != "RAT_Accuracy")
        if not same:
            out.at[i, col] = round(val, 4) if col != "RAT_Accuracy" else int(val)
            log.append(dict(participant=r[key], session=r["Session"], dose=r["Dose"], column=col, old=old, new=out.at[i, col]))
out.to_csv(table, index=False)
L = pd.DataFrame(log)
L.to_csv(os.path.join(os.path.dirname(table), "EBRWMC_RAT_corrections.csv"), index=False)
print(L.to_string(index=False) if len(L) else "no changes")
