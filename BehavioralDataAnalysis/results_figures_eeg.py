import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
exec(open("/home/claude/results/figs.py").read().split("# Figure 2")[0])   # shared style + paired()
O = "/home/claude/results/fig/"
f = pd.read_csv("/home/claude/eeg75/stats/eeg_feature_values.csv")
f = f[f.analysis.str.startswith("1")]
def wide(feat): 
    d = f[(f.feature==feat) & (f.Dose!="Baseline")]
    return d.pivot_table(index="subjNum", columns="Dose", values="value")
fig, axs = plt.subplots(1,4, figsize=(9.2,3.0))
paired(axs[0], wide("FM theta (rel. fixation)"), "a  Frontal-midline theta", "dB relative to fixation", 1, "{:.2f}")
paired(axs[1], wide("LZc (all channels)"), "b  Signal complexity (LZc)", "Normalized LZc", 1, "{:.3f}")
paired(axs[2], wide("Aperiodic exponent (all)"), "c  Aperiodic exponent", "Exponent (2–40 Hz)", 1, "{:.2f}")
paired(axs[3], wide("Posterior alpha (rel. fixation)"), "d  Posterior alpha", "dB relative to fixation", 1, "{:.2f}")
for ax in (axs[0], axs[3]): ax.axhline(0, color="#a3a29a", lw=0.8, ls="--", zorder=0)
for ax in axs:
    ax.set_xlim(-0.55, 1.55)
    for tx in list(ax.texts): tx.remove()   # values are in Table 4
fig.tight_layout(); fig.savefig(O+"Fig5_EEG.png", dpi=300); plt.close(fig)

# Figure 6: primary brain-behaviour test
s = pd.read_csv("/mnt/user-data/uploads/2104_Creativity/Data/Raw/EBRWMC_Updated.csv"); s.columns=[c.strip() for c in s.columns]
s = s.replace(999, np.nan); s["Dose"] = s["Dose"].replace({"10mg/70kg":"Psilocybin"})
rat = s[s.Dose!="Baseline"].pivot(index="Participant ID", columns="Dose", values="RAT_Accuracy")
th = wide("FM theta (rel. fixation)")
d = pd.DataFrame({"x": th.Psilocybin - th.Placebo, "y": rat.Psilocybin - rat.Placebo}).dropna()
rho, p = stats.spearmanr(d.x, d.y)
fig, ax = plt.subplots(figsize=(3.6,3.3))
ax.axhline(0, color="#a3a29a", lw=0.8, ls="--"); ax.axvline(0, color="#a3a29a", lw=0.8, ls="--")
ax.scatter(d.x, d.y, s=24, color=INK, alpha=0.75, edgecolor="white", lw=0.6, zorder=3)
sl, ic = np.polyfit(d.x, d.y, 1); xs = np.linspace(d.x.min(), d.x.max(), 50); ax.plot(xs, ic+sl*xs, color=PSI, lw=2)
ax.text(0.03, 0.97, f"ρ = {rho:.2f}, p = {p:.2f}\nn = {len(d)}", transform=ax.transAxes, va="top", fontsize=8.5, color=INK)
ax.set_xlabel("Δ FM theta, psilocybin − placebo (dB)"); ax.set_ylabel("Δ RAT correct, psilocybin − placebo")
ax.grid(color="#e8e7e2", lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(O+"Fig6_brain_behaviour.png", dpi=300); plt.close(fig)
print(len(d), round(rho,3), round(p,3))
