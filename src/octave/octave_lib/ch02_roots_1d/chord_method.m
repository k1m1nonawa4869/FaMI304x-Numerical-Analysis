function res = chord_method(f, a, b, d2f, tol, tol_type, max_iter, error_mode)
% CHORD_METHOD HUST Chord (Day cung) fixed Fourier endpoint solver with Golden-Section m1/M1.
%   res = chord_method(f, a, b, d2f, tol, tol_type, max_iter, error_mode)
    if nargin < 4, d2f = []; end
    if nargin < 5, tol = 1e-8; end
    if nargin < 6, tol_type = 'abs'; end
    if nargin < 7, max_iter = 200; end
    if nargin < 8, error_mode = 'step'; end

    if a > b
        tmp = a; a = b; b = tmp;
    end
    fa = f(a);
    fb = f(b);
    warnings_cell = {};
    if fa * fb > 0
        warnings_cell{end + 1} = 'Chord invalid: f(a)*f(b) > 0.';
        res = make_result(NaN, false, 0, inf, min(abs(fa), abs(fb)), [], warnings_cell, struct(), 'Chord');
        return;
    end
    if fa == 0
        res = make_result(a, true, 0, 0.0, 0.0, [], warnings_cell, struct(), 'Chord');
        return;
    end
    if fb == 0
        res = make_result(b, true, 0, 0.0, 0.0, [], warnings_cell, struct(), 'Chord');
        return;
    end

    if ~isempty(d2f)
        d2a = d2f(a);
        d2b = d2f(b);
        if fa * d2a > 0
            d = a; fd = fa; x = b;
        elseif fb * d2b > 0
            d = b; fd = fb; x = a;
        else
            d2m = d2f(0.5 * (a + b));
            if fa * d2m > 0
                d = a; fd = fa; x = b;
            else
                d = b; fd = fb; x = a;
            end
        end
    else
        mid = 0.5 * (a + b);
        h_d = max((b - a) * 1e-3, 1e-6);
        d2_est = (f(mid + h_d) - 2.0 * f(mid) + f(mid - h_d)) / (h_d * h_d);
        if fa * d2_est > 0
            d = a; fd = fa; x = b;
        else
            d = b; fd = fb; x = a;
        end
    end

    h_fd = max((b - a) * 1e-5, 1e-7);
    [m1_raw, M1, ~, ~] = estimate_extrema_1d(@(z) (f(z + h_fd) - f(z - h_fd)) / (2.0 * h_fd), a, b, 501, true);
    m1 = max(m1_raw, 1e-14);
    if M1 > m1
        factor_step = (M1 - m1) / m1;
    else
        factor_step = 1.0;
    end

    fx = f(x);
    hist = zeros(0, 7);
    converged = false;
    err_est = inf;

    for k = 1:max_iter
        denom = fx - fd;
        if abs(denom) < 1e-15
            warnings_cell{end + 1} = 'Near-zero chord denominator; stopped early.';
            break;
        end
        x_new = x - fx * (x - d) / denom;
        fx_new = f(x_new);
        step_diff = abs(x_new - x);
        err_res = abs(fx_new) / m1;
        err_stp = factor_step * step_diff;
        [raw_step, ~] = local_step_err(x_new, x, tol_type);

        if strcmp(error_mode, 'residual')
            if strcmp(tol_type, 'rel') && abs(x_new) >= 1e-15
                err_est = abs(fx_new) / (m1 * abs(x_new));
            else
                err_est = err_res;
            end
        elseif strcmp(error_mode, 'step') && M1 > m1
            err_est = factor_step * raw_step;
        else
            err_est = raw_step;
        end

        hist(end + 1, :) = [k, x_new, fx_new, step_diff, err_res, err_stp, err_est];
        x = x_new;
        fx = fx_new;
        if err_est <= tol || fx == 0
            if fx == 0
                err_est = 0.0;
            end
            converged = true;
            break;
        end
    end

    meta = struct('fixed_endpoint', d, 'm1', m1, 'M1', M1, 'factor_step', factor_step, 'error_mode', error_mode);
    res = make_result(x, converged, size(hist, 1), err_est, abs(fx), hist, warnings_cell, meta, 'Chord');
end

function [err_val, guarded] = local_step_err(x_new, x_old, tol_type)
    if strcmp(tol_type, 'rel')
        [err_val, guarded] = relative_error(x_new, x_old);
    else
        err_val = abs(x_new - x_old);
        guarded = false;
    end
end
