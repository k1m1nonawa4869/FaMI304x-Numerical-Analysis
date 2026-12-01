function res = steffensen(phi, x0, tol, tol_type, max_iter)
% STEFFENSEN Steffensen's quadratically convergent fixed-point accelerator with full step table.
%   res = steffensen(phi, x0, tol, tol_type, max_iter)
    if nargin < 3, tol = 1e-10; end
    if nargin < 4, tol_type = 'abs'; end
    if nargin < 5, max_iter = 100; end

    x = x0;
    warnings_cell = {};
    hist = zeros(0, 7);
    converged = false;
    err_est = inf;
    res_val = abs(phi(x) - x);

    for k = 1:max_iter
        y1 = phi(x);
        y2 = phi(y1);
        denom = y2 - 2.0 * y1 + x;
        if abs(denom) < 1e-15
            x_new = y2;
            warnings_cell{end + 1} = 'Aitken denominator near zero; took raw iterate.';
        else
            x_new = x - ((y1 - x) ^ 2) / denom;
        end
        if ~isfinite(x_new) || abs(x_new) > 1e100
            warnings_cell{end + 1} = 'Steffensen iterate diverged.';
            break;
        end
        if strcmp(tol_type, 'rel')
            [err_est, ~] = relative_error(x_new, x);
        else
            err_est = abs(x_new - x);
        end
        res_val = abs(phi(x_new) - x_new);
        hist(end + 1, :) = [k, x, y1, y2, x_new, err_est, res_val];
        x = x_new;
        if err_est <= tol || res_val == 0
            converged = true;
            break;
        end
    end

    res = make_result(x, converged, size(hist, 1), err_est, res_val, hist, warnings_cell, struct('tol_type', tol_type), 'Steffensen');
end
