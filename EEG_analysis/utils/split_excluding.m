function pcs = split_excluding(a, b, excl, minLen)
% SPLIT_EXCLUDING  Pieces of the sample interval [a, b] that avoid every
% excluded interval.
%
%   pcs = split_excluding(a, b, excl, minLen)
%
%   excl   : n x 2 [start end] samples to avoid (sorted by start)
%   minLen : minimum piece length in samples; pieces must be longer than
%            minLen samples to be kept
%   pcs    : k x 2 [start end] samples of the remaining pieces
pcs = zeros(0, 2);
cur = a;
if ~isempty(excl)
    for k = find(excl(:,1) <= b & excl(:,2) >= a)'
        if excl(k,1) - 1 - cur >= minLen, pcs(end+1,:) = [cur, excl(k,1) - 1]; end %#ok<AGROW>
        cur = max(cur, excl(k,2) + 1);
    end
end
if b - cur >= minLen, pcs(end+1,:) = [cur, b]; end
end
