function [flag, resid_db] = line_noise_flag(f, pdb, noisefreq, winHz, threshDb)
% LINE_NOISE_FLAG  Zapline-plus coarse detection rule on a channel-averaged
% log spectrum: peak power within +-1 Hz of noisefreq minus the baseline of a
% winHz-wide window (mean of its lower half); flagged if above threshDb.
half = winHz/2;
win  = (f >= noisefreq-half) & (f <= noisefreq+half);
if ~any(win), flag = false; resid_db = NaN; return; end
pk = (f >= noisefreq-1) & (f <= noisefreq+1);
w  = pdb(win);
base = mean(w(w <= median(w)));
resid_db = max(pdb(pk)) - base;
flag = resid_db > threshDb;
end
