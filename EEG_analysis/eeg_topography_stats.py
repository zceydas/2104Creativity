"""Scalp distribution of the psilocybin - placebo difference in band power.

For each task, band and measure (absolute power, power relative to fixation),
the per-channel psilocybin - placebo difference is tested across participants
with a cluster-based permutation test (paired, two-tailed; cluster-forming
threshold p < .05; 5000 sign-flip permutations; channel adjacency from the
BioSemi 64 layout). Same windows and session exclusions as the ROI analyses:
RAT thinking epochs of all trials (Analysis 1), AUT idea-generation windows.

Usage:  python eeg_topography_stats.py [--project DIR]
Inputs (under DIR/analysis/): features/eeg_channel_bandpower.csv,
  aut_features/aut_channel_bandpower.csv, eeg_stats/eeg_exclusions.csv,
  aut_eeg_stats/aut_eeg_exclusions.csv
Outputs: eeg_stats/topography_channels.csv (mean difference, t and cluster
  membership per channel) and eeg_stats/topography_clusters.csv (one row per
  cluster with p < .2).
Needs: pandas, numpy, scipy, mne
"""
import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne.stats import permutation_cluster_1samp_test
from scipy import stats

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
MEASURES = {"rel_fix_dB": "relative to fixation", "power_dB": "absolute"}


def load(analysis, task):
    if task == "RAT":
        d = pd.read_csv(analysis / "features/eeg_channel_bandpower.csv")
        ex = pd.read_csv(analysis / "eeg_stats/eeg_exclusions.csv")
        ex, window = ex[ex.A_excluded], "think_all"
    else:
        d = pd.read_csv(analysis / "aut_features/aut_channel_bandpower.csv")
        ex = pd.read_csv(analysis / "aut_eeg_stats/aut_eeg_exclusions.csv")
        ex, window = ex[ex.excluded], "think"
    d = d[(d.window == window) & (d.condition.isin(["placebo", "drug"]))]
    d = d[~(d.subjNum.astype(str) + d.session).isin(ex.subjNum.astype(str) + ex.session)]
    # a session recorded in several files: mean over files
    return d.groupby(["subjNum", "condition", "channel", "band"], as_index=False)[list(MEASURES)].mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    analysis = ap.parse_args().project / "analysis"
    montage = mne.channels.make_standard_montage("biosemi64")
    ch_rows, cl_rows = [], []
    for task in ["RAT", "AUT"]:
        d = load(analysis, task)
        for band in BANDS:
            for col in MEASURES:
                w = d[d.band == band].pivot_table(index=["subjNum", "channel"], columns="condition", values=col)
                diff = (w["drug"] - w["placebo"]).unstack("channel").dropna()   # participants x channels
                chans = list(diff.columns)
                info = mne.create_info(chans, 512, "eeg")
                info.set_montage(montage)
                adjacency, _ = mne.channels.find_ch_adjacency(info, "eeg")
                X = diff.to_numpy()
                t_obs, clusters, p_clu, _ = permutation_cluster_1samp_test(
                    X, threshold=stats.t.ppf(0.975, len(X) - 1), n_permutations=5000, adjacency=adjacency,
                    tail=0, out_type="mask", rng=2104, verbose=False)
                in_sig = np.zeros(len(chans), bool)
                for c, p in zip(clusters, p_clu):
                    if p < 0.05:
                        in_sig |= c
                    if p < 0.2:
                        cl_rows.append(dict(task=task, band=band, measure=col, n=len(X), n_channels=int(c.sum()),
                                            sign="+" if t_obs[c].mean() > 0 else "-", p=p,
                                            channels=" ".join(np.array(chans)[c])))
                for k, ch in enumerate(chans):
                    ch_rows.append(dict(task=task, band=band, measure=col, channel=ch, n=len(X),
                                        mean_diff=X[:, k].mean(), t=t_obs[k], in_cluster=bool(in_sig[k])))
    out = analysis / "eeg_stats"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ch_rows).to_csv(out / "topography_channels.csv", index=False)
    cl = pd.DataFrame(cl_rows)
    cl.to_csv(out / "topography_clusters.csv", index=False)
    print(cl.drop(columns="channels").to_string(index=False))


if __name__ == "__main__":
    main()
