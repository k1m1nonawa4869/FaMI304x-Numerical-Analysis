function H = hilbert_matrix(n)
% HILBERT_MATRIX Construct n x n Hilbert matrix H(i,j) = 1 / (i + j - 1) from scratch.
%   H = hilbert_matrix(n)
    if n <= 0
        error('Matrix size n must be positive.');
    end
    H = zeros(n, n);
    for i = 1:n
        for j = 1:n
            H(i, j) = 1.0 / (i + j - 1.0);
        end
    end
end
