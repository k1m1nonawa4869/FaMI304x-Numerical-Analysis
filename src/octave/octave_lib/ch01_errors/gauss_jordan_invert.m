function A_inv = gauss_jordan_invert(A, pivot_tol)
% GAUSS_JORDAN_INVERT Invert square matrix A from scratch via Gauss-Jordan partial pivoting.
%   A_inv = gauss_jordan_invert(A, pivot_tol)
    if nargin < 2
        pivot_tol = 1e-15;
    end
    n = size(A, 1);
    if size(A, 2) ~= n
        error('gauss_jordan_invert requires a square matrix A.');
    end

    aug = [A, eye(n)];
    for k = 1:n
        [~, rel_idx] = max(abs(aug(k:n, k)));
        piv = k + rel_idx - 1;
        if abs(aug(piv, k)) <= pivot_tol
            error('Matrix is singular to machine tolerance.');
        end
        if piv ~= k
            tmp_row = aug(k, :);
            aug(k, :) = aug(piv, :);
            aug(piv, :) = tmp_row;
        end
        aug(k, :) = aug(k, :) / aug(k, k);
        for i = 1:n
            if i ~= k && aug(i, k) ~= 0.0
                aug(i, :) = aug(i, :) - aug(i, k) * aug(k, :);
            end
        end
    end
    A_inv = aug(:, (n + 1):(2 * n));
end
