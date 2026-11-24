import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#5f5e5a","axes.labelcolor":"#2b2b29","xtick.color":"#5f5e5a","ytick.color":"#5f5e5a","axes.linewidth":0.8})
PLA, PSI, INK, MUTED = "#2a78d6", "#eb6834", "#2b2b29", "#a3a29a"
O = "/home/claude/results/fig/"
s = pd.read_csv("/mnt/user-data/uploads/2104_Creativity/Data/Raw/EBRWMC_Updated.csv"); s.columns=[c.strip() for c in s.columns]
s = s.replace(999, np.nan); s["Dose"] = s["Dose"].replace({"10mg/70kg":"Psilocybin"})
s.loc[(s["Participant ID"]==16)&(s.Dose!="Baseline"), ["AUT_Originality","AUT_Fluency","AUT_Flexibility"]] = np.nan
tr = pd.read_csv("/home/claude/rattrial3/RAT_trial_session_means.csv")

def paired(ax, wide, title, ylab, scale=1, fmt="{:.0f}"):
    w = wide.dropna()
    for _, r in w.iterrows(): ax.plot([0,1],[r.Placebo*scale, r.Psilocybin*scale], color=MUTED, lw=0.7, alpha=0.6, zorder=1)
    for x,c,col in [(0,PLA,"Placebo"),(1,PSI,"Psilocybin")]:
        v = wide[col].dropna()*scale
        ax.scatter(np.full(len(v),x)+np.random.uniform(-.04,.04,len(v)), v, s=14, color=c, alpha=0.55, edgecolor="none", zorder=2)
        m, se = v.mean(), v.std()/np.sqrt(len(v))
        ax.errorbar(x+(-.16 if x==0 else .16), m, yerr=se, fmt="o", color=c, ms=7, mec="white", mew=1.5, capsize=0, lw=2, zorder=3)
        ax.text(x+(-.16 if x==0 else .16)+(-.06 if x==0 else .06), m, fmt.format(m), ha="right" if x==0 else "left", va="center", color=INK, fontsize=8.5)
    ax.set_xticks([0,1]); ax.set_xticklabels(["Placebo","Psilocybin"]); ax.set_xlim(-.55,1.55)
    ax.set_title(title, fontsize=9.5, loc="left", color=INK); ax.set_ylabel(ylab); ax.grid(axis="y", color="#e8e7e2", lw=0.6); ax.set_axisbelow(True)

# Figure 2: RAT decomposition (session means of trial data)
fig, axs = plt.subplots(1,4, figsize=(9.2,3.0))
wide = lambda v: tr[tr.Dose!="Baseline"].pivot(index="ID", columns="Dose", values=v)
paired(axs[0], wide("correct"), "a  Correct solutions", "% of trials", 100)
paired(axs[1], wide("answered"), "b  Answers given", "% of trials", 100)
paired(axs[2], wide("precision"), "c  Accuracy of answers given", "% of answers", 100)
paired(axs[3], wide("rt"), "d  Time to answer", "Median RT (s)", 1, "{:.1f}")
fig.tight_layout(); fig.savefig(O+"Fig2_RAT.png", dpi=300); plt.close(fig)

# Figure 3: AUT
fig, axs = plt.subplots(1,3, figsize=(7.2,3.0))
W = lambda v: s[s.Dose!="Baseline"].pivot(index="Participant ID", columns="Dose", values=v)
paired(axs[0], W("AUT_Originality"), "a  Originality", "Mean originality score", 1, "{:.2f}")
paired(axs[1], W("AUT_Fluency"), "b  Fluency", "Number of uses")
paired(axs[2], W("AUT_Flexibility"), "c  Flexibility", "Number of categories", 1, "{:.1f}")
fig.tight_layout(); fig.savefig(O+"Fig3_AUT.png", dpi=300); plt.close(fig)

# Figure 1: forest plot of psilocybin - placebo (baseline SD), session-level models
k = pd.read_csv("/home/claude/prim_v2/drug_effect_all_participants.csv").copy()   # drug effect, all participants, no moderators
from scipy import stats
k["lo"] = k.estimate - stats.t.ppf(.975,k.df)*k.se; k["hi"] = k.estimate + stats.t.ppf(.975,k.df)*k.se
lab = {"RAT_Accuracy":"RAT accuracy*","AUT_Originality":"AUT originality*","AUT_Fluency":"AUT fluency","AUT_Flexibility":"AUT flexibility",
       "RAT_Accurate_Insight":"Insight, correct answers","RAT_Inaccurate_Insight":"Insight, incorrect answers","RAT_N.A_Insight":"Insight, no answer"}
order = ["RAT_Accuracy","AUT_Originality","AUT_Fluency","AUT_Flexibility","RAT_Accurate_Insight","RAT_Inaccurate_Insight","RAT_N.A_Insight"]
k = k.set_index("outcome").loc[order]
fig, ax = plt.subplots(figsize=(6.0,3.2)); y = np.arange(len(k))[::-1]
ax.axvline(0, color="#a3a29a", lw=0.8, ls="--")
for yi,(o,r) in zip(y,k.iterrows()):
    sig = (r.p_fdr if not np.isnan(r.p_fdr) else r.p) < .05
    ax.plot([r.lo,r.hi],[yi,yi], color=PSI if sig else INK, lw=2, solid_capstyle="round")
    ax.scatter(r.estimate, yi, s=40, color=PSI if sig else INK, edgecolor="white", lw=1.2, zorder=3)
    p = r.p_fdr if not np.isnan(r.p_fdr) else r.p
    ax.text(1.02, yi, ("p" if np.isnan(r.p_fdr) else "p(FDR)")+(f" = {p:.3f}" if p>=.001 else " < .001"), transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK)
ax.set_yticks(y); ax.set_yticklabels([lab[o] for o in k.index]); ax.set_xlabel("Psilocybin − placebo (baseline SD), 95% CI")
ax.grid(axis="x", color="#e8e7e2", lw=0.6); ax.set_axisbelow(True); ax.set_xlim(-1.2,0.9)
fig.tight_layout(); fig.subplots_adjust(right=0.78); fig.savefig(O+"Fig1_effects.png", dpi=300); plt.close(fig)

# Figure 4: moderators (psilocybin - placebo in baseline SD vs baseline moderator)
b = s[s.Dose=="Baseline"].set_index("Participant ID")
b_ebr = b[b.EBR > 0]   # EBR 0 = eyes kept closed: no valid blink rate (participants 21, 30)
def diff(v):
    w = s[s.Dose!="Baseline"].pivot(index="Participant ID", columns="Dose", values=v)
    return (w.Psilocybin - w.Placebo)/s[s.Dose=="Baseline"][v].std()
panels = [("RAT_Accuracy","WMC","a  RAT accuracy × WMC (predicted)","Baseline working memory capacity"),
          ("AUT_Originality","EBR","b  AUT originality × EBR (predicted)","Baseline eye blink rate (blinks/min)"),
          ("RAT_Accurate_Insight","WMC","c  Insight, correct answers × WMC","Baseline working memory capacity")]
fig, axs = plt.subplots(1,3, figsize=(9.2,3.1))
for ax,(v,m,t,xl) in zip(axs,panels):
    base = b_ebr if m == "EBR" else b   # each moderator: all participants with valid data for it
    d = pd.DataFrame({"x":base[m], "y":diff(v)}).dropna()
    ax.axhline(0, color="#a3a29a", lw=0.8, ls="--")
    ax.scatter(d.x, d.y, s=22, color=INK, alpha=0.75, edgecolor="white", lw=0.6, zorder=3)
    if 18 in d.index and m=="EBR": ax.annotate("P18", (d.loc[18,"x"], d.loc[18,"y"]), xytext=(-18,6), textcoords="offset points", fontsize=7.5, color="#5f5e5a")
    sl, ic = np.polyfit(d.x, d.y, 1); xs = np.linspace(d.x.min(), d.x.max(), 50)
    ax.plot(xs, ic+sl*xs, color=PSI, lw=2)
    ax.set_title(t, fontsize=9, loc="left", color=INK); ax.set_xlabel(xl); ax.set_ylabel("Psilocybin − placebo (baseline SD)")
    ax.grid(color="#e8e7e2", lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(O+"Fig4_moderators.png", dpi=300); plt.close(fig)
print("ok")
