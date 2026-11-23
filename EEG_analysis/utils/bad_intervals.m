function bad = bad_intervals(EEG, E)
% BAD_INTERVALS  Sample intervals [start end] (n x 2) to exclude from analysis:
%   * 'boundary' events (data were cut out here; files from the earlier
%     preprocessing run) -> zero-length intervals [b b]
%   * stretches flagged bad but KEPT in the data (current preprocessing stores
%     them in EEG.etc.bad_sample_mask, true = bad, same length as the data)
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
