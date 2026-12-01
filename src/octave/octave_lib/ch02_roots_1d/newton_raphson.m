function res = newton_raphson(f, df, x0, tol, tol_type, max_iter, multiplicity, safeguard_bracket, d2f)
% NEWTON_RAPHSON Newton-Raphson (Tiep tuyen) with Golden-Section m1/M2 & rich step history.
%   res = newton_raphson(f, df, x0, tol, tol_type, max_iter, multiplicity, safeguard_bracket, d2f)
    if nargin < 4, tol = 1e-8; end
    if nargin < 5, tol_type = 'abs'; end
    if nargin < 6, max_iter = 100; end
    if nargin < 7, multiplicity = 1; end
    if nargin < 8, safeguard_bracket = []; end
    if nargin < 9, d2f = []; end

    x = x0;
    fx = f(x);
    warnings_cell = {};
    has_bracket = ~isempty(safeguard_bracket) && length(safeguard_bracket) == 2;
    lo = 0; hi = 0; flo = 0; fhi = 0;
    m1_val = NaN; M2_val = NaN; quad_factor = NaN;

    if has_bracket
        lo = min(safeguard_bracket(1), safeguard_bracket(2));
        hi = max(safeguard_bracket(1), safeguard_bracket(2));
        [m1_val, ~, ~, ~] = estimate_extrema_1d(df, lo, hi, 501, true);
        if ~isempty(d2f)
            [~, M2_val, ~, ~] = estimate_extrema_1d(d2f, lo, hi, 501, true);
            if m1_val > 1e-14
                quad_factor = M2_val / (2.0 * m1_val);
            end
        end
        flo = f(lo);
        fhi = f(hi);
        if flo * fhi > 0
            warnings_cell{end + 1} = 'Safeguard bracket has same sign; running unsafeguarded.';
            has_bracket = false;
        end
    end

    hist = zeros(0, 8);
    converged = false;
    err_est = inf;

    for k = 1:max_iter
        dfx = df(x);
        took_bisect = false;
        if abs(dfx) < 1e-15
            if has_bracket
                x_new = 0.5 * (lo + hi);
                took_bisect = true;
            else
                warnings_cell{end + 1} = 'Zero derivative encountered.';
                break;
            end
        else
            x_new = x - multiplicity * fx / dfx;
        end

        if has_bracket && (x_new <= lo || x_new >= hi || took_bisect)
            x_new = 0.5 * (lo + hi);
        end

        fx_new = f(x_new);
        step_diff = abs(x_new - x);
        if strcmp(tol_type, 'rel')
            [err_est, ~] = relative_error(x_new, x);
        else
            err_est = step_diff;
        end
        if isfinite(m1_val) && m1_val > 1e-14
            err_res = abs(fx_new) / m1_val;
        else
            err_res = NaN;
        end
        if isfinite(quad_factor)
            err_quad = quad_factor * (step_diff ^ 2);
        else
            err_quad = NaN;
        end

        if has_bracket
            if flo * fx_new < 0
                hi = x_new; fhi = fx_new;
            elseif fhi * fx_new < 0
                lo = x_new; flo = fx_new;
            end
        end

        hist(end + 1, :) = [k, x, dfx, x_new, fx_new, step_diff, err_res, err_quad];
        x = x_new;
        fx = fx_new;
        if err_est <= tol || fx == 0
            if fx == 0, err_est = 0.0; end
            converged = true;
            break;
        end
    end

    meta = struct('multiplicity', multiplicity, 'tol_type', tol_type, 'm1', m1_val, 'M2', M2_val, 'quad_factor', quad_factor);
    res = make_result(x, converged, size(hist, 1), err_est, abs(fx), hist, warnings_cell, meta, 'NewtonRaphson');
end
