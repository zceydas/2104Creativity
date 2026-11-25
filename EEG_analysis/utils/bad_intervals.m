function bad = bad_intervals(EEG, E)
% BAD_INTERVALS  Sample intervals [start end] (n x 2) to exclude from analysis:
%   * stretches flagged bad during preprocessing and kept in the data
%     (EEG.etc.bad_sample_mask, true = bad, one value per sample)
%   * 'boundary' events, i.e. discontinuities where data were removed, as
%     zero-length intervals [b b] so that no window spans them
bLat = round(E.lats(E.isBoundary(:)'));
bad = [bLat(:) bLat(:)];
if isfield(EEG.etc, 'bad_sample_mask') && numel(EEG.etc.bad_sample_mask) == EEG.pnts
    m = logical(EEG.etc.bad_sample_mask(:))';
    d = diff([false m false]);
    starts = find(d == 1); ends = find(d == -1) - 1;
    bad = [bad; starts(:) ends(:)];
end
bad = sortrows(max(bad, 1));
end
