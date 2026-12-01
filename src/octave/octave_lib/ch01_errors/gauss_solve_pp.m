function x = gauss_solve_pp(A, b, pivot_tol)
% GAUSS_SOLVE_PP Solve Ax = b from scratch using Gaussian elimination with partial pivoting.
%   x = gauss_solve_pp(A, b, pivot_tol)
    if nargin < 3
        pivot_tol = 1e-15;
    end
    n = size(A, 1);
    if size(A, 2) ~= n
        error('gauss_solve_pp requires a square matrix A.');
    end
    U = A;
    rhs = b(:);
    if length(rhs) ~= n
        error('Dimension mismatch between A and b.');
    end

    for k = 1:(n - 1)
        [~, rel_idx] = max(abs(U(k:n, k)));
        piv = k + rel_idx - 1;
        if abs(U(piv, k)) <= pivot_tol
            error('Matrix is singular or nearly singular.');
        end
        if piv ~= k
            tmp_row = U(k, :);
            U(k, :) = U(piv, :);
            U(piv, :) = tmp_row;
            tmp_b = rhs(k);
            rhs(k) = rhs(piv);
            rhs(piv) = tmp_b;
        end
        for i = (k + 1):n
            factor = U(i, k) / U(k, k);
            U(i, k) = 0.0;
            U(i, (k + 1):n) = U(i, (k + 1):n) - factor * U(k, (k + 1):n);
            rhs(i) = rhs(i) - factor * rhs(k);
        end
    end

    if abs(U(n, n)) <= pivot_tol
        error('Matrix is singular or nearly singular.');
    end

    x = zeros(n, 1);
    for i = n:-1:1
        if i < n
            s = U(i, (i + 1):n) * x((i + 1):n);
        else
            s = 0.0;
        end
        x(i) = (rhs(i) - s) / U(i, i);
    end
end
