"""Results figures (Fig. 1-7, Supplementary Fig. S1) from the analysis outputs.

Usage:
  python make_figures.py [--project DIR] [--out DIR]

--project is the folder holding Data/ and analysis/ (default: two levels above
this script, as for the R analyses; see README). Inputs:
  Data/Raw/EBRWMC_Updated.csv                          session table
  analysis/behavioral_primary/drug_effect_all_participants.csv   (PrimaryAnalysis.Rmd)
  analysis/rat_trial/RAT_trial_session_means.csv       (RAT_trial_analysis.R)
  analysis/eeg_stats/eeg_feature_values.csv            (EEG_stats.Rmd)
  analysis/aut_eeg_stats/aut_eeg_feature_values.csv    (AUT_EEG_stats.Rmd)
  analysis/eeg_stats/topography_channels.csv           (eeg_topography_stats.py)
  analysis/features/eeg_roi_spectra.csv, eeg_aperiodic.csv, and the AUT
  equivalents in analysis/aut_features/              (feature scripts, fit_aperiodic.py)
  analysis/features_emg/emg_roi_spectra.csv            (RAT_emg_check.m; Fig. S1, skipped if absent)
Figures are written to --out (default: <project>/Paper/Results_figures).
Needs: pandas, numpy, scipy, matplotlib, mne.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

AUT_EXCLUDE = [16]      # protocol deviation: same AUT item set in both drug sessions
PLA, PSI, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#2b2b29", "#a3a29a", "#e8e7e2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#5f5e5a", "axes.labelcolor": INK,
                     "xtick.color": "#5f5e5a", "ytick.color": "#5f5e5a", "axes.linewidth": 0.8})
rng = np.random.default_rng(2104)   # jitter


def paired(ax, wide, title, ylab, scale=1, fmt="{:.0f}", labels=True):
    """Placebo vs psilocybin per participant (lines), points, and mean +- SEM."""
    for _, r in wide.dropna().iterrows():
        ax.plot([0, 1], [r.Placebo * scale, r.Psilocybin * scale], color=MUTED, lw=0.7, alpha=0.6, zorder=1)
    for x, c, col in [(0, PLA, "Placebo"), (1, PSI, "Psilocybin")]:
        v = wide[col].dropna() * scale
        ax.scatter(x + rng.uniform(-.04, .04, len(v)), v, s=14, color=c, alpha=0.55, edgecolor="none", zorder=2)
        m, se = v.mean(), v.std() / np.sqrt(len(v))
        xm = x - .16 if x == 0 else x + .16
        ax.errorbar(xm, m, yerr=se, fmt="o", color=c, ms=7, mec="white", mew=1.5, capsize=0, lw=2, zorder=3)
        if labels:
            ax.text(xm - .06 if x == 0 else xm + .06, m, fmt.format(m), ha="right" if x == 0 else "left",
                    va="center", color=INK, fontsize=8.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Placebo", "Psilocybin"]); ax.set_xlim(-.55, 1.55)
    ax.set_title(title, fontsize=9.5, loc="left", color=INK); ax.set_ylabel(ylab)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)


def session_table(path):
    s = pd.read_csv(path)
    s.columns = [c.strip() for c in s.columns]
    s = s.replace(999, np.nan)
    s["Dose"] = s["Dose"].replace({"10mg/70kg": "Psilocybin"})
    s.loc[s["Participant ID"].isin(AUT_EXCLUDE) & (s.Dose != "Baseline"),
          ["AUT_Originality", "AUT_Fluency", "AUT_Flexibility"]] = np.nan
    return s


def drug_wide(d, value, index):
    return d[d.Dose != "Baseline"].pivot_table(index=index, columns="Dose", values=value)


def fig1_effects(k, out):
    lab = {"RAT_Accuracy": "RAT accuracy*", "AUT_Originality": "AUT originality*", "AUT_Fluency": "AUT fluency",
           "AUT_Flexibility": "AUT flexibility", "RAT_Accurate_Insight": "Insight, correct answers",
           "RAT_Inaccurate_Insight": "Insight, incorrect answers", "RAT_N.A_Insight": "Insight, no answer"}
    k = k.set_index("outcome").loc[list(lab)]
    fig, ax = plt.subplots(figsize=(6.0, 3.2)); y = np.arange(len(k))[::-1]
    ax.axvline(0, color=MUTED, lw=0.8, ls="--")
    for yi, (o, r) in zip(y, k.iterrows()):
        primary = np.isnan(r.p_fdr)
        p = r.p if primary else r.p_fdr
        col = PSI if p < .05 else INK
        ax.plot([r.lo, r.hi], [yi, yi], color=col, lw=2, solid_capstyle="round")
        ax.scatter(r.estimate, yi, s=40, color=col, edgecolor="white", lw=1.2, zorder=3)
        ax.text(1.02, yi, ("p" if primary else "p(FDR)") + (f" = {p:.3f}" if p >= .001 else " < .001"),
                transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([lab[o] for o in k.index])
    ax.set_xlabel("Psilocybin − placebo (baseline SD), 95% CI")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xlim(-1.2, 0.9)
    fig.tight_layout(); fig.subplots_adjust(right=0.78); fig.savefig(out / "Fig1_effects.png", dpi=300); plt.close(fig)


def fig2_rat_trials(tr, out):
    fig, axs = plt.subplots(1, 4, figsize=(9.2, 3.0))
    w = lambda v: drug_wide(tr, v, "ID")
    paired(axs[0], w("correct"), "a  Correct solutions", "% of trials", 100)
    paired(axs[1], w("answered"), "b  Answers given", "% of trials", 100)
    paired(axs[2], w("precision"), "c  Accuracy of answers given", "% of answers", 100)
    paired(axs[3], w("rt"), "d  Time to answer", "Median RT (s)", 1, "{:.1f}")
    fig.tight_layout(); fig.savefig(out / "Fig2_RAT.png", dpi=300); plt.close(fig)


def fig3_aut(s, out):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0))
    w = lambda v: drug_wide(s, v, "Participant ID")
    paired(axs[0], w("AUT_Originality"), "a  Originality", "Mean originality score", 1, "{:.2f}")
    paired(axs[1], w("AUT_Fluency"), "b  Fluency", "Number of uses")
    paired(axs[2], w("AUT_Flexibility"), "c  Flexibility", "Number of categories", 1, "{:.1f}")
    fig.tight_layout(); fig.savefig(out / "Fig3_AUT.png", dpi=300); plt.close(fig)


def fig4_moderators(s, out):
    """Psilocybin - placebo (baseline SD) against the baseline moderator."""
    b = s[s.Dose == "Baseline"].set_index("Participant ID")
    b_ebr = b[b.EBR > 0]   # EBR of 0: eyes kept closed, no valid blink rate

    def diff(v):
        w = drug_wide(s, v, "Participant ID")
        return (w.Psilocybin - w.Placebo) / b[v].std()
    panels = [("RAT_Accuracy", "WMC", "a  RAT accuracy × WMC (predicted)", "Baseline working memory capacity"),
              ("AUT_Originality", "EBR", "b  AUT originality × EBR (predicted)", "Baseline eye blink rate (blinks/min)"),
              ("RAT_Accurate_Insight", "WMC", "c  Insight, correct answers × WMC", "Baseline working memory capacity")]
    fig, axs = plt.subplots(1, 3, figsize=(9.2, 3.1))
    for ax, (v, m, t, xl) in zip(axs, panels):
        base = b_ebr if m == "EBR" else b
        d = pd.DataFrame({"x": base[m], "y": diff(v)}).dropna()
        ax.axhline(0, color=MUTED, lw=0.8, ls="--")
        ax.scatter(d.x, d.y, s=22, color=INK, alpha=0.75, edgecolor="white", lw=0.6, zorder=3)
        if m == "EBR":   # label the participant with the highest blink rate (see text)
            i = d.x.idxmax()
            ax.annotate(f"P{i}", (d.loc[i, "x"], d.loc[i, "y"]), xytext=(-18, 6), textcoords="offset points",
                        fontsize=7.5, color="#5f5e5a")
        sl, ic = np.polyfit(d.x, d.y, 1); xs = np.linspace(d.x.min(), d.x.max(), 50)
        ax.plot(xs, ic + sl * xs, color=PSI, lw=2)
        ax.set_title(t, fontsize=9, loc="left", color=INK); ax.set_xlabel(xl)
        ax.set_ylabel("Psilocybin − placebo (baseline SD)")
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(out / "Fig4_moderators.png", dpi=300); plt.close(fig)


def eeg_figure(f, panels, zero_line, topo, spectra, task, name, out):
    """EEG figure: (a-d) paired features, (e-h) scalp maps of the psilocybin - placebo
    difference, (i-j) power spectra with aperiodic fits and the periodic component."""
    import mne
    from matplotlib.gridspec import GridSpec
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    fig = plt.figure(figsize=(9.6, 9.0))
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1, 1.05, 1.0], hspace=0.42, wspace=0.45)
    gmap = GridSpecFromSubplotSpec(2, 4, subplot_spec=gs[1, :], height_ratios=[1, 0.06], hspace=0.25, wspace=0.15)
    w = lambda feat: drug_wide(f[f.feature == feat], "value", "subjNum")
    for i, (feat, title, ylab) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        paired(ax, w(feat), title, ylab, labels=False)
        if i in zero_line:
            ax.axhline(0, color=MUTED, lw=0.8, ls="--", zorder=0)
    # scalp maps
    t = topo[topo.task == task]
    montage = mne.channels.make_standard_montage("biosemi64")
    maps = [("theta", "rel_fix_dB", "Theta, rel. fixation"), ("alpha", "rel_fix_dB", "Alpha, rel. fixation"),
            ("theta", "power_dB", "Theta, absolute"), ("alpha", "power_dB", "Alpha, absolute")]
    for j, (band, measure, title) in enumerate(maps):
        d = t[(t.band == band) & (t.measure == measure)].set_index("channel")
        info = mne.create_info(list(d.index), 512, "eeg")
        info.set_montage(montage)
        ax = fig.add_subplot(gmap[0, j])
        lim = 1.5 if measure == "rel_fix_dB" else 2.0
        im, _ = mne.viz.plot_topomap(d.mean_diff.to_numpy(), info, axes=ax, show=False, cmap="RdBu_r",
                                     vlim=(-lim, lim), mask=d.in_cluster.to_numpy(), contours=0, sensors=True,
                                     mask_params=dict(marker="o", markerfacecolor="w", markeredgecolor="k",
                                                      markersize=3.5))
        ax.set_title(f"{'efgh'[j]}  {title}", fontsize=9.5, loc="left", color=INK)
        if j in (1, 3):   # one horizontal colour bar under each pair of maps
            cax = fig.add_subplot(gmap[1, j - 1:j + 1])
            pos = cax.get_position()
            cax.set_position([pos.x0 + pos.width * 0.2, pos.y0, pos.width * 0.6, pos.height])
            cb = fig.colorbar(im, cax=cax, orientation="horizontal")
            cb.set_label("Psilocybin − placebo (dB)", fontsize=8); cb.ax.tick_params(labelsize=7.5)
    # spectra
    sp, apf = spectra
    keep = set(w("Aperiodic exponent (all)").dropna().index)
    sp = sp[sp.subjNum.isin(keep) & sp.freq.between(2, 40)]
    sp = sp.groupby(["subjNum", "condition", "freq"], as_index=False).power.mean()
    apf = apf[apf.subjNum.isin(keep)].groupby(["subjNum", "condition"])[["offset", "exponent"]].mean()
    freqs = np.arange(2, 41)
    ax1, ax2 = fig.add_subplot(gs[2, :2]), fig.add_subplot(gs[2, 2:])
    for cond, col, lab in [("placebo", PLA, "Placebo"), ("drug", PSI, "Psilocybin")]:
        s_ = sp[sp.condition == cond].pivot(index="subjNum", columns="freq", values="power")
        logp = np.log10(s_.to_numpy())
        a_ = apf.xs(cond, level="condition").loc[s_.index]
        fit = a_.offset.to_numpy()[:, None] - a_.exponent.to_numpy()[:, None] * np.log10(freqs)[None, :]
        for ax, y in [(ax1, logp), (ax2, logp - fit)]:
            m, se = y.mean(0), y.std(0, ddof=1) / np.sqrt(len(y))
            ax.fill_between(freqs, m - se, m + se, color=col, alpha=0.2, lw=0)
            ax.plot(freqs, m, color=col, lw=1.8, label=lab)
        ax1.plot(freqs, fit.mean(0), color=col, lw=1.2, ls="--")
    ax1.set_xscale("log"); ax1.minorticks_off()
    ax1.set_xticks([2, 4, 8, 13, 20, 30, 40]); ax1.set_xticklabels(["2", "4", "8", "13", "20", "30", "40"])
    ax1.set_ylabel("log$_{10}$ power (µV²/Hz)")
    ax1.set_title("i  Power spectrum, all channels", fontsize=9.5, loc="left", color=INK)
    ax1.text(0.03, 0.04, f"dashed: aperiodic fit\nn = {len(keep)}", transform=ax1.transAxes, fontsize=8, color=INK)
    ax2.axhline(0, color=MUTED, lw=0.8)
    ax2.set_ylabel("log$_{10}$ power above aperiodic fit")
    ax2.set_title("j  Periodic component", fontsize=9.5, loc="left", color=INK)
    ax1.legend(frameon=False, fontsize=8.5)
    for ax in (ax1, ax2):
        ax.set_xlabel("Frequency (Hz)"); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.savefig(out / name, dpi=300, bbox_inches="tight"); plt.close(fig)


def spectra_inputs(P, task):
    if task == "RAT":
        sp = pd.read_csv(P / "analysis/features/eeg_roi_spectra.csv")
        ap = pd.read_csv(P / "analysis/features/eeg_aperiodic.csv")
        win = "think_all"
    else:
        sp = pd.read_csv(P / "analysis/aut_features/aut_roi_spectra.csv")
        ap = pd.read_csv(P / "analysis/aut_features/aut_aperiodic.csv")
        win = "think"
    sp = sp[(sp.window == win) & (sp.roi == "ALL") & sp.condition.isin(["placebo", "drug"])]
    ap = ap[(ap.window == win) & (ap.roi == "ALL") & ap.condition.isin(["placebo", "drug"]) & (ap.r_squared >= 0.9)]
    return sp, ap


def fig6_brain_behaviour(f, s, out):
    rat = drug_wide(s, "RAT_Accuracy", "Participant ID")
    th = drug_wide(f[f.feature == "FM theta (rel. fixation)"], "value", "subjNum")
    d = pd.DataFrame({"x": th.Psilocybin - th.Placebo, "y": rat.Psilocybin - rat.Placebo}).dropna()
    rho, p = stats.spearmanr(d.x, d.y)
    fig, ax = plt.subplots(figsize=(3.6, 3.3))
    ax.axhline(0, color=MUTED, lw=0.8, ls="--"); ax.axvline(0, color=MUTED, lw=0.8, ls="--")
    ax.scatter(d.x, d.y, s=24, color=INK, alpha=0.75, edgecolor="white", lw=0.6, zorder=3)
    sl, ic = np.polyfit(d.x, d.y, 1); xs = np.linspace(d.x.min(), d.x.max(), 50)
    ax.plot(xs, ic + sl * xs, color=PSI, lw=2)
    ax.text(0.03, 0.97, f"ρ = {rho:.2f}, p = {p:.2f}\nn = {len(d)}", transform=ax.transAxes, va="top",
            fontsize=8.5, color=INK)
    ax.set_xlabel("Δ FM theta, psilocybin − placebo (dB)"); ax.set_ylabel("Δ RAT correct, psilocybin − placebo")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(out / "Fig6_brain_behaviour.png", dpi=300); plt.close(fig)
    return len(d), rho, p


def figS1_muscle(P, out):
    """Psilocybin - placebo power difference up to 200 Hz by region (muscle-artifact check)."""
    f = P / "analysis/features_emg/emg_roi_spectra.csv"
    if not f.exists():
        print("Fig. S1 skipped: run RAT_emg_check.m first"); return
    s = pd.read_csv(f)
    ex = pd.read_csv(P / "analysis/eeg_stats/eeg_exclusions.csv")
    s = s[s.condition.isin(["placebo", "drug"])]
    s = s[~(s.subjNum.astype(str) + s.session).isin((ex.subjNum.astype(str) + ex.session)[ex.A_excluded])]
    s = s.assign(w=s.n_trials.clip(lower=1)); s = s.assign(pw=s.power * s.w)
    g = s.groupby(["subjNum", "condition", "window", "roi", "freq"])[["pw", "w"]].sum()
    g["lp"] = np.log10(g.pw / g.w)
    d = g.lp.unstack("condition"); d = (d["drug"] - d["placebo"]).dropna().rename("diff").reset_index()
    d = d[~d.freq.apply(lambda fr: any(abs(fr - h) <= 3 for h in (60, 120, 180)))]   # line frequency and harmonics
    cols = {"RTEMP": "#C44E52", "FM": "#4C72B0", "FP": "#DD8452", "CENT": "#8172B3", "POST": "#55A868"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a, win, title in [(ax[0], "fix", "a  Fixation"), (ax[1], "think_all", "b  Thinking (all trials)")]:
        for roi, c in cols.items():
            x = d[(d.window == win) & (d.roi == roi)].groupby("freq")["diff"]
            m = (x.mean() * 10).reindex(range(1, 201)); se = (x.sem() * 10).reindex(range(1, 201))
            a.plot(m.index, m, color=c, label=roi, lw=1.3)
            a.fill_between(m.index, m - 1.96 * se, m + 1.96 * se, color=c, alpha=.12, lw=0)
        a.axhline(0, color="k", lw=.6); a.axvspan(30, 45, color="0.92", zorder=0); a.set_xscale("log")
        a.set_xticks([2, 5, 10, 20, 45, 100, 200]); a.set_xticklabels([2, 5, 10, 20, 45, 100, 200])
        a.set_title(title, loc="left"); a.set_xlabel("Frequency (Hz; line-noise bins removed)")
    ax[0].set_ylabel("Psilocybin − placebo (dB)"); ax[1].legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(out / "FigS1_muscle.png", dpi=300); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    P = a.project
    out = a.out or P / "Paper" / "Results_figures"
    out.mkdir(parents=True, exist_ok=True)

    s = session_table(P / "Data/Raw/EBRWMC_Updated.csv")
    fig1_effects(pd.read_csv(P / "analysis/behavioral_primary/drug_effect_all_participants.csv"), out)
    fig2_rat_trials(pd.read_csv(P / "analysis/rat_trial/RAT_trial_session_means.csv"), out)
    fig3_aut(s, out)
    fig4_moderators(s, out)

    topo = pd.read_csv(P / "analysis/eeg_stats/topography_channels.csv")   # eeg_topography_stats.py
    rat_eeg = pd.read_csv(P / "analysis/eeg_stats/eeg_feature_values.csv")
    rat_eeg = rat_eeg[rat_eeg.analysis.str.startswith("1")]           # Analysis 1: all trials
    eeg_figure(rat_eeg, [("FM theta (rel. fixation)", "a  Frontal-midline theta", "dB relative to fixation"),
                         ("LZc (all channels)", "b  Signal complexity (LZc)", "Normalized LZc"),
                         ("Aperiodic exponent (all)", "c  Aperiodic exponent", "Exponent (2–40 Hz)"),
                         ("Posterior alpha (rel. fixation)", "d  Posterior alpha", "dB relative to fixation")],
               zero_line=[0, 3], topo=topo, spectra=spectra_inputs(P, "RAT"), task="RAT", name="Fig5_EEG.png", out=out)
    n, rho, p = fig6_brain_behaviour(rat_eeg, s, out)
    aut_eeg = pd.read_csv(P / "analysis/aut_eeg_stats/aut_eeg_feature_values.csv")
    eeg_figure(aut_eeg, [("LZc (all channels)", "a  Signal complexity (LZc)", "Normalized LZc"),
                         ("Posterior alpha (rel. fixation)", "b  Posterior alpha", "dB relative to fixation"),
                         ("FM theta (rel. fixation)", "c  Frontal-midline theta", "dB relative to fixation"),
                         ("FM theta (absolute dB)", "d  Frontal-midline theta", "Absolute power (dB)")],
               zero_line=[1, 2], topo=topo, spectra=spectra_inputs(P, "AUT"), task="AUT", name="Fig7_AUT_EEG.png", out=out)
    figS1_muscle(P, out)
    print(f"Figures written to {out} (brain-behaviour: n = {n}, rho = {rho:.3f}, p = {p:.3f})")


if __name__ == "__main__":
    main()
