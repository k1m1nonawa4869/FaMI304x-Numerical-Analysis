function res = secant(f, x0, x1, tol, tol_type, max_iter)
% SECANT True 2-moving-point Secant method (superlinear p ~ 1.618) with full step table.
%   res = secant(f, x0, x1, tol, tol_type, max_iter)
    if nargin < 4, tol = 1e-8; end
    if nargin < 5, tol_type = 'abs'; end
    if nargin < 6, max_iter = 200; end

    x_prev = x0;
    x_curr = x1;
    f_prev = f(x_prev);
    f_curr = f(x_curr);
    warnings_cell = {};
    hist = zeros(0, 7);
    converged = false;
    err_est = abs(x_curr - x_prev);

    for k = 1:max_iter
        denom = f_curr - f_prev;
        if abs(denom) < 1e-15
            warnings_cell{end + 1} = 'Secant denominator collapsed to zero.';
            break;
        end
        if x_curr ~= x_prev
            slope = denom / (x_curr - x_prev);
        else
            slope = inf;
        end
        x_next = x_curr - f_curr * (x_curr - x_prev) / denom;
        f_next = f(x_next);
        step_diff = abs(x_next - x_curr);
        if strcmp(tol_type, 'rel')
            [err_est, ~] = relative_error(x_next, x_curr);
        else
            err_est = step_diff;
        end
        hist(end + 1, :) = [k, x_prev, x_curr, x_next, f_next, slope, err_est];
        x_prev = x_curr; f_prev = f_curr;
        x_curr = x_next; f_curr = f_next;
        if err_est <= tol || f_curr == 0
            if f_curr == 0, err_est = 0.0; end
            converged = true;
            break;
        end
    end

    res = make_result(x_curr, converged, size(hist, 1), err_est, abs(f_curr), hist, warnings_cell, struct('tol_type', tol_type), 'Secant');
end
