import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
exec(open("/home/claude/results/figs.py").read().split("# Figure 2")[0])   # shared style + paired()
O = "/home/claude/results/fig/"
f = pd.read_csv("/home/claude/aut/stats/aut_eeg_feature_values.csv")
def wide(feat):
    d = f[(f.feature==feat) & (f.Dose!="Baseline")]
    return d.pivot_table(index="subjNum", columns="Dose", values="value")
fig, axs = plt.subplots(1,4, figsize=(9.2,3.0))
paired(axs[0], wide("LZc (all channels)"), "a  Signal complexity (LZc)", "Normalized LZc")
paired(axs[1], wide("Posterior alpha (rel. fixation)"), "b  Posterior alpha", "dB relative to fixation")
paired(axs[2], wide("FM theta (rel. fixation)"), "c  Frontal-midline theta", "dB relative to fixation")
paired(axs[3], wide("FM theta (absolute dB)"), "d  Frontal-midline theta", "Absolute power (dB)")
for ax in axs[1:3]: ax.axhline(0, color="#a3a29a", lw=0.8, ls="--", zorder=0)
for ax in axs:
    ax.set_xlim(-0.55, 1.55)
    for tx in list(ax.texts): tx.remove()
fig.tight_layout(); fig.savefig(O+"Fig7_AUT_EEG.png", dpi=300); plt.close(fig)
print("ok")
