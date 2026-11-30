function P = piece_spectra(data, pieces, fs, winS, ovlp, fgrid)
% PIECE_SPECTRA  Welch spectrum per window on fgrid (linear power):
% windows x channels x frequencies. pieces{t} is a k x 2 matrix of
% [start end] samples; a window's spectrum is the length-weighted mean of the
% spectra of its pieces.
nT = numel(pieces); nC = size(data, 1);
P = nan(nT, nC, numel(fgrid));
for t = 1:nT
    pc = pieces{t};
    acc = zeros(nC, numel(fgrid)); wsum = 0;
    for k = 1:size(pc, 1)
        seg = data(:, pc(k,1):pc(k,2));
        len = size(seg, 2);
        for c = 1:nC
            [pxx, f] = local_welch(seg(c,:), fs, winS, ovlp);
            acc(c,:) = acc(c,:) + len * interp1(f, pxx, fgrid, 'linear', NaN);
        end
        wsum = wsum + len;
    end
    if wsum > 0, P(t,:,:) = reshape(acc / wsum, 1, nC, numel(fgrid)); end
end
end
