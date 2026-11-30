function a = analytic_amplitude(x)
% ANALYTIC_AMPLITUDE  Instantaneous amplitude |hilbert(x)| via FFT
% (no Signal Processing Toolbox). x: vector.
x = double(x(:)'); x = x - mean(x);
n = numel(x); X = fft(x);
h = zeros(1, n);
if mod(n, 2) == 0, h([1 n/2+1]) = 1; h(2:n/2) = 2;
else,              h(1) = 1;          h(2:(n+1)/2) = 2;
end
a = abs(ifft(X .* h));
end
