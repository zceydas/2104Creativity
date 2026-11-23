function v = lzc_normalized(x, nShuffle)
% LZC_NORMALIZED  Single-channel Lempel-Ziv complexity as in Schartner et al.
% (2017): binarize the analytic amplitude at its median, compute LZ76, and
% divide by the mean LZ76 of nShuffle random permutations of the same binary
% sequence (1 = as complex as a shuffled sequence). Use fixed-length segments
% so that values are comparable across conditions.
if nargin < 2, nShuffle = 3; end
a = analytic_amplitude(x);
b = a > median(a);
cs = zeros(1, nShuffle);
for r = 1:nShuffle
    cs(r) = lz76(b(randperm(numel(b))));
end
v = lz76(b) / mean(cs);
end
