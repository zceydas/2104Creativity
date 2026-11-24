"""Build the scored trial-level RAT table from the SharePoint TestResults files.

Usage: python3 build_rat_scored.py "<folder with TestResults*.xlsx>" EBRWMC_Updated.csv RAT_trials_scored.csv

The download holds two copies of most sessions: the raw task output and the
hand-scored copy (extra columns: transcribed response, Accuracy 1/0/999, then
summary rows). For each participant x session the scored copy is used.
Answered = a response was transcribed (Accuracy 0/1 with a non-empty, non-"N/A"
transcription); Correct = Accuracy == 1. Accuracy 999 = no answer.
"""
import sys, re, glob, os
import openpyxl, pandas as pd

folder, sess_csv, out_csv = sys.argv[1:4]
s = pd.read_csv(sess_csv); s.columns = [c.strip() for c in s.columns]
s["Dose"] = s["Dose"].replace({"10mg/70kg": "Psilocybin"})
dose = {(r["Participant ID"], r["Session"]): r["Dose"] for _, r in s.iterrows()}
tab_acc = {(r["Participant ID"], r["Session"]): r["RAT_Accuracy"] for _, r in s.iterrows()}
study = set(s["Participant ID"])

cands = {}
for f in sorted(glob.glob(os.path.join(folder, "TestResults*.xlsx"))):
    m = re.match(r"TestResults(\d+)_subject(\d+)_(\d\d-\w{3}-\d{4})", os.path.basename(f))
    ses, sub = int(m.group(1)), int(m.group(2))
    rows = list(openpyxl.load_workbook(f, data_only=True, read_only=True).active.iter_rows(values_only=True))
    h = [str(c).strip() if c is not None else "" for c in rows[0]]
    tr = [r for r in rows[1:] if r and r[0] is not None and str(r[0]).strip() != ""]
    seen = {}                                   # some files repeat a header (e.g. two "Accuracy")
    for i, c in enumerate(h):
        if c in seen: seen[c] += 1; h[i] = f"{c}_{seen[c]}"
        else: seen[c] = 0
    d = pd.DataFrame([list(r[:len(h)]) for r in tr], columns=h)
    # Scoring block = transcription column (header sometimes blank) + Accuracy.
    # Three files carry a second, re-scored block (e.g. "Accuracy_1"); when the two
    # disagree, use the one whose total matches EBRWMC_Updated.csv (else the first).
    acc_cols = [c for c in h if re.fullmatch(r"Accuracy(_\d+)?", c)]
    n_scored, rc, note = 0, None, ""
    if acc_cols:
        sums = {c: int((d[c] == 1).sum()) for c in acc_cols}
        ac = acc_cols[0]
        if len(set(sums.values())) > 1:
            ac = next((c for c in acc_cols if sums[c] == tab_acc.get((sub, ses))), acc_cols[0])
            note = f"two scorings disagree {sums}; used {ac}"
        rc = h[h.index(ac) - 1]
        d["Accuracy"] = d[ac]
        n_scored = int(d["Accuracy"].isin([0, 1, 999]).sum())
    cands.setdefault((sub, ses), []).append((n_scored, f, d, rc, note))

rows, log = [], []
for (sub, ses), lst in sorted(cands.items()):
    if sub not in study:
        log.append(dict(subject=sub, session=ses, status="not in study sample", file="")); continue
    n_scored, f, d, rc, note = max(lst, key=lambda t: t[0])
    if n_scored < 30:
        log.append(dict(subject=sub, session=ses, status=f"not scored ({n_scored}/30)", file=os.path.basename(f))); continue
    resp = d[rc].astype(str).str.strip() if rc is not None else pd.Series([""] * len(d))
    empty = resp.str.upper().isin(["", "N/A", "NA", "NONE", "NAN"])
    out = pd.DataFrame({
        "Participant.ID": sub, "Session": ses, "Dose": dose.get((sub, ses)),
        "TrialNo": d["TrialNo"].astype(int), "Example1": d["Example1"], "Example2": d["Example2"],
        "Example3": d["Example3"], "Solution": d["Solution"].astype(str).str.strip().str.lower(),
        "RT": d["RT"], "Recordtime": d["Recordtime"], "Insight": d["Insight"],
        "KeyPressed": (d["Recordtime"].fillna(0) > 0).astype(int),
        "Response": resp.where(~empty, ""), "Accuracy": d["Accuracy"],
        "Answered": (d["Accuracy"].isin([0, 1]) & ~empty).astype(int),
        "Correct": (d["Accuracy"] == 1).astype(int), "source_file": os.path.basename(f)})
    rows.append(out)
    ta = tab_acc.get((sub, ses))
    log.append(dict(subject=sub, session=ses, status="ok", note=note, file=os.path.basename(f),
                    n_correct=int(out.Correct.sum()), table_accuracy=ta,
                    matches_table=(ta == out.Correct.sum()), n_answered=int(out.Answered.sum()),
                    n_keypress=int(out.KeyPressed.sum()),
                    accuracy0_without_response=int(((d["Accuracy"] == 0) & empty).sum())))
T = pd.concat(rows, ignore_index=True)
T.to_csv(out_csv, index=False)
L = pd.DataFrame(log); L.to_csv(out_csv.replace(".csv", "_log.csv"), index=False)
print(f"{len(T)} trials, {T['Participant.ID'].nunique()} participants, {len(rows)} sessions -> {out_csv}")
print(L[L.status != "ok"].to_string(index=False))
ok = L[L.status == "ok"]
print("\nCorrect count differs from EBRWMC_Updated.csv:")
print(ok[~ok.matches_table.astype(bool)][["subject", "session", "n_correct", "table_accuracy", "file"]].to_string(index=False))
print("\nDouble-scored files:")
print(ok[ok.note != ""][["subject", "session", "note"]].to_string(index=False))
print("\nSessions where Accuracy 0 is used without a transcribed response (no-answer coded 0):")
print(ok[ok.accuracy0_without_response > 0][["subject", "session", "accuracy0_without_response", "n_answered", "n_keypress"]].to_string(index=False))
print("\nKey presses without a transcribed answer, by session (top):")
ok = ok.assign(gap=ok.n_keypress - ok.n_answered)
print(ok.sort_values("gap", ascending=False).head(8)[["subject", "session", "n_keypress", "n_answered", "gap"]].to_string(index=False))
