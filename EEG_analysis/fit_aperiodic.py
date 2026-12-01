"""Fit aperiodic (1/f) + periodic components to ROI spectra (FOOOF / specparam).

Input : eeg_roi_spectra.csv from RAT_eeg_features.m (or aut_roi_spectra.csv from AUT_eeg_features.m)
        columns: subject, subjNum, session, condition, window, roi, freq, power, n_trials
Output: eeg_aperiodic.csv, one row per subject x session x window x ROI:
        aperiodic exponent and offset, fit quality, and the largest periodic
        peak (centre frequency, power above the aperiodic fit) in theta and
        alpha. Peak power here is *above the 1/f background*, so it is not
        confounded by psilocybin's broadband power reduction.

Usage : python fit_aperiodic.py path/to/eeg_roi_spectra.csv [out.csv] [fmin fmax]
        (fit range, default 2-40 Hz; e.g. 2 30 for the muscle-artifact check)
Needs : pip install fooof  (FOOOF 1.1; the same model is in `specparam`)
"""
import sys
import numpy as np
import pandas as pd
from fooof import FOOOF

FREQ_RANGE = (2, 40)          # avoid the 1-Hz edge of the 0.25-Hz high-pass
SETTINGS = dict(peak_width_limits=(2, 8), max_n_peaks=4, min_peak_height=0.1,
                aperiodic_mode="fixed", verbose=False)
BANDS = {"theta": (4, 8), "alpha": (8, 13)}
KEYS = ["subject", "subjNum", "session", "condition", "window", "roi"]


def band_peak(peaks, lo, hi):
    """Largest peak (CF, PW, BW) whose centre frequency lies in [lo, hi)."""
    if peaks is None or len(peaks) == 0:
        return np.nan, 0.0, np.nan          # no peak = 0 periodic power
    p = peaks[(peaks[:, 0] >= lo) & (peaks[:, 0] < hi)]
    if len(p) == 0:
        return np.nan, 0.0, np.nan
    best = p[np.argmax(p[:, 1])]
    return best[0], best[1], best[2]


def main(in_csv, out_csv, freq_range=FREQ_RANGE):
    spec = pd.read_csv(in_csv)
    # A session recorded in more than one file appears more than once per
    # frequency: combine the files, weighting each by its number of trials.
    ncol = "n_trials" if "n_trials" in spec else "n_windows"   # RAT: n_trials; AUT: n_windows
    spec["w"] = spec[ncol].clip(lower=1)
    spec["pw"] = spec["power"] * spec["w"]
    spec = (spec.groupby(KEYS + ["freq"], sort=False, as_index=False)[["pw", "w"]].sum()
                .assign(power=lambda d: d["pw"] / d["w"]))
    rows = []
    for key, g in spec.groupby(KEYS, sort=False):
        g = g.sort_values("freq")
        freqs, power = g["freq"].to_numpy(float), g["power"].to_numpy(float)
        ok = np.isfinite(power) & (power > 0)
        row = dict(zip(KEYS, key))
        if ok.sum() < 10:
            rows.append(row)
            continue
        fm = FOOOF(**SETTINGS)
        try:
            fm.fit(freqs[ok], power[ok], freq_range)
        except Exception as err:          # record the failure, keep going
            row.update(fit_failed=str(err)[:120])
            rows.append(row)
            continue
        offset, exponent = fm.get_params("aperiodic_params")
        row.update(offset=offset, exponent=exponent,
                   r_squared=fm.get_params("r_squared"), fit_error=fm.get_params("error"),
                   n_peaks=len(fm.peak_params_))
        for b, (lo, hi) in BANDS.items():
            cf, pw, bw = band_peak(fm.peak_params_, lo, hi)
            row.update({f"{b}_cf": cf, f"{b}_pw": pw, f"{b}_bw": bw})
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    print(f"Wrote {len(out)} fits to {out_csv}")
    bad = out["r_squared"] < 0.9 if "r_squared" in out else pd.Series(dtype=bool)
    if bad.any():
        print(f"Warning: {int(bad.sum())} fits with R^2 < 0.9; inspect before analysis.")


if __name__ == "__main__":
    in_csv = sys.argv[1] if len(sys.argv) > 1 else "eeg_roi_spectra.csv"
    out_csv = sys.argv[2] if len(sys.argv) > 2 else in_csv.replace("roi_spectra", "aperiodic")
    rng_ = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else FREQ_RANGE
    main(in_csv, out_csv, rng_)
