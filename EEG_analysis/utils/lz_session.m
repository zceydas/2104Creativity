function [lz, nSeg] = lz_session(X, pieceList, segLen, roiIdx, nShuffle)
% LZ_SESSION  Lempel-Ziv complexity per window and ROI.
%   pieceList{t} : k x 2 [start end] samples of window t
%   Each piece is cut into non-overlapping segments of segLen samples; LZc is
%   computed per channel and segment, averaged over segments, then over the
%   channels of each ROI.
%   lz   : windows x ROIs (NaN if a window has no complete segment)
%   nSeg : windows x 1 number of segments
nW = numel(pieceList); nC = size(X, 1);
lz = nan(nW, numel(roiIdx)); nSeg = zeros(nW, 1);
for t = 1:nW
    pcs = pieceList{t};
    chLZ = zeros(nC, 0);
    for pc = 1:size(pcs, 1)
        for sg = 1:floor((pcs(pc,2) - pcs(pc,1) + 1) / segLen)
            a0 = pcs(pc,1) + (sg-1)*segLen;
            seg = double(X(:, a0:a0+segLen-1));
            v = zeros(nC, 1);
            for c = 1:nC, v(c) = lzc_normalized(seg(c,:), nShuffle); end
            chLZ(:, end+1) = v; %#ok<AGROW>
        end
    end
    nSeg(t) = size(chLZ, 2);
    if nSeg(t) > 0
        chMean = mean(chLZ, 2);
        for r = 1:numel(roiIdx)
            if ~isempty(roiIdx{r}), lz(t, r) = mean(chMean(roiIdx{r})); end
        end
    end
end
end
