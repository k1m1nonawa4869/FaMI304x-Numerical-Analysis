function res = regula_falsi(f, a, b, tol, tol_type, max_iter, variant)
% REGULA_FALSI Bracketed Regula Falsi, Illinois, and Ridders solver with rich history.
%   res = regula_falsi(f, a, b, tol, tol_type, max_iter, variant)
    if nargin < 4, tol = 1e-8; end
    if nargin < 5, tol_type = 'abs'; end
    if nargin < 6, max_iter = 200; end
    if nargin < 7, variant = 'illinois'; end

    if a > b
        tmp = a; a = b; b = tmp;
    end
    fa = f(a);
    fb = f(b);
    warnings_cell = {};
    method_name = ['RegulaFalsi(' variant ')'];

    if fa * fb > 0
        warnings_cell{end + 1} = 'Regula Falsi invalid: f(a)*f(b) > 0.';
        res = make_result(NaN, false, 0, inf, min(abs(fa), abs(fb)), [], warnings_cell, struct(), method_name);
        return;
    end
    if fa == 0
        res = make_result(a, true, 0, 0.0, 0.0, [], warnings_cell, struct(), method_name);
        return;
    end
    if fb == 0
        res = make_result(b, true, 0, 0.0, 0.0, [], warnings_cell, struct(), method_name);
        return;
    end

    fa_w = fa;
    fb_w = fb;
    last_kept = '';
    c_prev = a;
    c = b;
    fc = fb;
    hist = zeros(0, 7);
    converged = false;
    err_est = abs(b - a);

    for k = 1:max_iter
        if strcmp(variant, 'ridders')
            mid = 0.5 * (a + b);
            fm = f(mid);
            s = sqrt(max(0.0, fm * fm - fa * fb));
            if s == 0
                c = mid; fc = fm; err_est = 0.0;
                hist(end + 1, :) = [k, a, b, abs(b - a), c, fc, 0.0];
                converged = true;
                break;
            end
            if fa >= fb
                sign_diff = 1.0;
            else
                sign_diff = -1.0;
            end
            c = mid + (mid - a) * (sign_diff * fm / s);
            fc = f(c);
            if k > 1
                err_est = local_rf_err(c, c_prev, tol_type);
            else
                err_est = 0.5 * abs(b - a);
            end
            hist(end + 1, :) = [k, a, b, abs(b - a), c, fc, err_est];
            if fc == 0 || (k > 1 && err_est <= tol)
                if fc == 0, err_est = 0.0; end
                converged = true;
                break;
            end
            if fm * fc < 0
                a = mid; fa = fm; b = c; fb = fc;
            elseif fa * fc < 0
                b = c; fb = fc;
            else
                a = c; fa = fc;
            end
            c_prev = c;
            continue;
        end

        denom = fb_w - fa_w;
        if abs(denom) < 1e-15
            c = 0.5 * (a + b);
        else
            c = (a * fb_w - b * fa_w) / denom;
        end
        fc = f(c);
        if k > 1
            err_est = local_rf_err(c, c_prev, tol_type);
        else
            err_est = abs(b - a);
        end
        hist(end + 1, :) = [k, a, b, abs(b - a), c, fc, err_est];
        if fc == 0 || (k > 1 && err_est <= tol)
            if fc == 0, err_est = 0.0; end
            converged = true;
            break;
        end

        if fa * fc < 0
            b = c; fb = fc; fb_w = fc;
            if strcmp(variant, 'illinois') && strcmp(last_kept, 'a')
                fa_w = fa_w * 0.5;
            end
            last_kept = 'a';
        else
            a = c; fa = fc; fa_w = fc;
            if strcmp(variant, 'illinois') && strcmp(last_kept, 'b')
                fb_w = fb_w * 0.5;
            end
            last_kept = 'b';
        end
        c_prev = c;
    end

    res = make_result(c, converged, size(hist, 1), err_est, abs(fc), hist, warnings_cell, struct('variant', variant), method_name);
end

function err_val = local_rf_err(x_new, x_old, tol_type)
    if strcmp(tol_type, 'rel')
        [err_val, ~] = relative_error(x_new, x_old);
    else
        err_val = abs(x_new - x_old);
    end
end
