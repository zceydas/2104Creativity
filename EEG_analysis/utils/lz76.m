function c = lz76(s)
% LZ76  Lempel-Ziv (1976) complexity of a binary sequence: the number of
% distinct patterns found by the Kaspar & Schuster (1987) algorithm.
s = logical(s(:)'); n = numel(s);
if n < 2, c = n; return; end
c = 1; l = 1; i = 0; k = 1; kmax = 1;
while true
    if s(i + k) == s(l + k)
        k = k + 1;
        if l + k > n, c = c + 1; break; end
    else
        if k > kmax, kmax = k; end
        i = i + 1;
        if i == l
            c = c + 1; l = l + kmax;
            if l + 1 > n, break; end
            i = 0; k = 1; kmax = 1;
        else
            k = 1;
        end
    end
end
end
