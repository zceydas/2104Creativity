function v = lzc_normalized(x, nShuffle)
% LZC_NORMALIZED  Single-channel Lempel-Ziv complexity (LZc), after Schartner
% et al. (2017): the analytic amplitude of x is binarized at its median, its
% LZ76 complexity is computed, and the result is divided by the mean LZ76
% complexity of nShuffle random permutations of the same binary sequence
% (1 = as complex as a shuffled sequence). Schartner et al. binarized at the
% mean; the median gives equal numbers of 0s and 1s in every segment. Use
% fixed-length segments so that values are comparable across conditions.
if nargin < 2, nShuffle = 3; end
a = analytic_amplitude(x);
b = a > median(a);
cs = zeros(1, nShuffle);
for r = 1:nShuffle
    cs(r) = lz76(b(randperm(numel(b))));
end
v = lz76(b) / mean(cs);
end
