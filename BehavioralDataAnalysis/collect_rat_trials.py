"""Collect trial-level RAT results into one long table.

Finds every  <root>/sub-*/ses-*/RATtask_ID_*_SessionNo*_Data Folder/TestResults*.xlsx
(the files written by RATgame/RATtask.m) and stacks them, adding participant,
EEG session folder (ses-0/1/2), task session number (1/2/3) and dose.

Columns written by RATtask.m: TrialNo (presentation order, 1-30 = the EEG
test_trial), Example1-3, Solution, ReadTime, RT (s from prompt to keypress, or to
the 30-s deadline), Recordtime (0 = no response / timeout), TaskType, Insight
(1-6). Any extra columns added later (e.g. accuracy scoring) are kept as is.

Usage:
  python3 collect_rat_trials.py /data2/2104/source_data /data2/2104/AnalysisScripts/Allocations.xlsx RAT_trials.csv
Outputs:
  RAT_trials.csv              one row per trial
  RAT_trials_files.csv        one row per file found (for checking duplicates)
Needs: pandas, openpyxl  (python3 -m pip install --user pandas openpyxl)
"""
import re
import sys
from pathlib import Path
import pandas as pd


def main(root, alloc_xlsx, out_csv):
    root = Path(root)
    files = sorted(root.glob("sub-*/ses-*/RATtask_ID_*_Data Folder/TestResults*.xlsx"))
    files = [f for f in files if not f.name.startswith("~$")]          # skip Excel lock files
    print(f"Found {len(files)} TestResults files")

    alloc = pd.read_excel(alloc_xlsx)
    alloc.columns = [c.strip() for c in alloc.columns]
    pid_col = next(c for c in alloc.columns if "partic" in c.lower())
    dose_col = next(c for c in alloc.columns if "dose" in c.lower())
    ses_col = next(c for c in alloc.columns if "session" in c.lower())
    dose_of = {(int(r[pid_col]), int(r[ses_col])): str(r[dose_col]) for _, r in alloc.iterrows()}

    tables, inventory = [], []
    for f in files:
        sub = int(re.search(r"sub-\d{4}(\d{4})", str(f)).group(1))
        ses_folder = re.search(r"/(ses-\d+)/", str(f)).group(1)
        m = re.search(r"SessionNo(\d+)", f.parent.name)
        task_session = int(m.group(1)) if m else None
        try:
            d = pd.read_excel(f)
        except Exception as err:                                      # unreadable file
            inventory.append(dict(file=str(f), subject=sub, ses_folder=ses_folder,
                                  task_session=task_session, n_rows=None, error=str(err)[:100]))
            continue
        d.insert(0, "Participant.ID", sub)
        d.insert(1, "ses_folder", ses_folder)
        d.insert(2, "Session", task_session)
        d.insert(3, "Dose", dose_of.get((sub, task_session)))
        d["source_file"] = f.name
        tables.append(d)
        inventory.append(dict(file=str(f), subject=sub, ses_folder=ses_folder,
                              task_session=task_session, n_rows=len(d),
                              columns="|".join(map(str, d.columns[4:-1])), error=""))

    inv = pd.DataFrame(inventory)
    inv.to_csv(out_csv.replace(".csv", "_files.csv"), index=False)
    out = pd.concat(tables, ignore_index=True)
    if "Recordtime" in out:
        out["Responded"] = out["Recordtime"].fillna(0) > 0
    out.to_csv(out_csv, index=False)

    # ---- checks printed for review
    print(f"Wrote {len(out)} trials from {len(tables)} files -> {out_csv}")
    print("\nColumns:", list(out.columns))
    dup = inv.groupby(["subject", "ses_folder"]).size()
    print("\nSessions with more than one TestResults file:")
    print(dup[dup > 1].to_string() if (dup > 1).any() else "  none")
    short = inv[inv["n_rows"].fillna(0) != 30]
    print("\nFiles without exactly 30 trials:")
    print(short[["subject", "ses_folder", "n_rows", "file"]].to_string(index=False) if len(short) else "  none")
    bad_ses = inv[inv["task_session"] != inv["ses_folder"].str[-1].astype(int) + 1]
    print("\nFolder / SessionNo mismatches (expected SessionNo = ses + 1):")
    print(bad_ses[["subject", "ses_folder", "task_session", "file"]].to_string(index=False) if len(bad_ses) else "  none")
    print("\nMissing dose (not in allocation file):", int(out["Dose"].isna().sum()), "trials")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
