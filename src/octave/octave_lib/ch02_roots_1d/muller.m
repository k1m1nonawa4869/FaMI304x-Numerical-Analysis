function res = muller(f, x0, x1, x2, tol, max_iter)
% MULLER Muller's quadratic-interpolation solver for real and complex roots with full table.
%   res = muller(f, x0, x1, x2, tol, max_iter)
    if nargin < 5, tol = 1e-10; end
    if nargin < 6, max_iter = 100; end

    p0 = x0; p1 = x1; p2 = x2;
    f0 = f(p0); f1 = f(p1); f2 = f(p2);
    warnings_cell = {};
    hist = zeros(0, 5);
    converged = false;
    err_est = inf;

    for k = 1:max_iter
        h1 = p1 - p0;
        h2 = p2 - p1;
        if abs(h1) < 1e-15 || abs(h2) < 1e-15 || abs(h1 + h2) < 1e-15
            warnings_cell{end + 1} = 'Muller points became nearly coincident.';
            break;
        end
        d1 = (f1 - f0) / h1;
        d2 = (f2 - f1) / h2;
        a = (d2 - d1) / (h2 + h1);
        b = a * h2 + d2;
        c = f2;
        disc = sqrt(b * b - 4.0 * a * c);
        den_p = b + disc;
        den_m = b - disc;
        if abs(den_p) >= abs(den_m)
            denom = den_p;
        else
            denom = den_m;
        end
        if abs(denom) < 1e-15
            warnings_cell{end + 1} = 'Muller denominator collapsed to zero.';
            break;
        end
        dx = -2.0 * c / denom;
        p_new = p2 + dx;
        f_new = f(p_new);
        err_est = abs(dx);
        hist(end + 1, :) = [k, real(p_new), imag(p_new), err_est, abs(f_new)];

        p0 = p1; p1 = p2; p2 = p_new;
        f0 = f1; f1 = f2; f2 = f_new;
        if err_est <= tol || abs(f_new) <= tol * 1e-2
            converged = true;
            break;
        end
    end

    if abs(imag(p2)) < 1e-12
        sol = real(p2);
    else
        sol = p2;
    end
    res = make_result(sol, converged, size(hist, 1), err_est, abs(f2), hist, warnings_cell, struct(), 'Muller');
end
