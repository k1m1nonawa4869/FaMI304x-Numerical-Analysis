function res = bisection(f, a, b, tol, tol_type, max_iter, stop_mode)
% BISECTION Bisection root solver with full step-by-step history.
%   res = bisection(f, a, b, tol, tol_type, max_iter, stop_mode)
    if nargin < 4, tol = 1e-8; end
    if nargin < 5, tol_type = 'abs'; end
    if nargin < 6, max_iter = 200; end
    if nargin < 7, stop_mode = 'posterior'; end

    if a > b
        tmp = a; a = b; b = tmp;
    end
    fa = f(a);
    fb = f(b);
    warnings_cell = {};
    if fa == 0
        res = make_result(a, true, 0, 0.0, 0.0, [], warnings_cell, struct('stop_mode', stop_mode, 'n_prior', 0), 'Bisection');
        return;
    end
    if fb == 0
        res = make_result(b, true, 0, 0.0, 0.0, [], warnings_cell, struct('stop_mode', stop_mode, 'n_prior', 0), 'Bisection');
        return;
    end
    if fa * fb > 0
        warnings_cell{end + 1} = 'Bisection invalid: f(a)*f(b) > 0.';
        res = make_result(NaN, false, 0, inf, min(abs(fa), abs(fb)), [], warnings_cell, struct(), 'Bisection');
        return;
    end

    n_prior = max(1, ceil(log2((b - a) / tol)));
    if strcmp(stop_mode, 'prior') && strcmp(tol_type, 'abs')
        target_iters = min(n_prior, max_iter);
    else
        target_iters = max_iter;
    end

    hist = zeros(0, 7);
    converged = false;
    c = 0.5 * (a + b);
    fc = f(c);
    err_est = 0.5 * (b - a);

    for k = 1:target_iters
        c = 0.5 * (a + b);
        fc = f(c);
        half_len = 0.5 * (b - a);
        if abs(c) >= 1e-15
            rel_val = half_len / abs(c);
        else
            rel_val = half_len;
        end
        if strcmp(tol_type, 'rel')
            err_est = rel_val;
        else
            err_est = half_len;
        end
        hist(end + 1, :) = [k, a, b, c, fc, half_len, rel_val];

        if fc == 0
            err_est = 0.0;
            converged = true;
            break;
        end
        if strcmp(stop_mode, 'posterior') && err_est <= tol
            converged = true;
            break;
        end
        if strcmp(stop_mode, 'prior') && k == target_iters
            converged = true;
            break;
        end

        if fa * fc < 0
            b = c; fb = fc;
        else
            a = c; fa = fc;
        end
    end

    meta = struct('n_prior', n_prior, 'stop_mode', stop_mode, 'tol_type', tol_type);
    res = make_result(c, converged, size(hist, 1), err_est, abs(fc), hist, warnings_cell, meta, 'Bisection');
end
