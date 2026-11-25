function [f, pdb] = psd_snapshot(EEG, chans, winSec, overlap)
% PSD_SNAPSHOT  Channel-averaged Welch spectrum (dB) of a whole recording,
% used for preprocessing QC.
data = EEG.data;
if ndims(data) == 3, data = reshape(data, size(data,1), []); end
chans = chans(chans >= 1 & chans <= size(data,1));
psdSum = []; f = [];
for c = chans
    [pxx, fv] = local_welch(double(data(c,:)), EEG.srate, winSec, overlap);
    if isempty(psdSum), psdSum = zeros(1, numel(pxx)); f = fv; end
    psdSum = psdSum + pxx;
end
pdb = 10*log10(psdSum / numel(chans) + eps);
end
