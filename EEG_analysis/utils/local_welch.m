function [pxx, f] = local_welch(x, fs, winSec, overlapFrac)
% LOCAL_WELCH  Welch PSD with a Hann window (no Signal Processing Toolbox).
% Requires numel(x) >= winSec*fs; shorter inputs return NaN so that every
% estimate has the same frequency resolution.
x = double(x(:)');
win = round(winSec * fs);
nbins = floor(win/2) + 1;
f = (0:nbins-1) * (fs / win);
if numel(x) < win, pxx = nan(1, nbins); return; end
w = 0.5 - 0.5*cos(2*pi*(0:win-1)/(win-1)); U = sum(w.^2);
step = max(1, round(win * (1 - overlapFrac)));
starts = 1:step:(numel(x) - win + 1);
acc = zeros(1, nbins);
for s = starts
    seg = x(s:s+win-1); seg = (seg - mean(seg)) .* w;
    X = fft(seg, win); P = (abs(X(1:nbins)).^2) / (fs * U);
    P(2:end-1) = 2 * P(2:end-1);
    acc = acc + P;
end
pxx = acc / numel(starts);
end
