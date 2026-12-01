function res = fixed_point(phi, x0, tol, tol_type, max_iter, q_bound, stop_mode)
% FIXED_POINT Simple fixed-point iteration x_{k+1} = phi(x_k) (Lap don).
%   res = fixed_point(phi, x0, tol, tol_type, max_iter, q_bound, stop_mode)
    if nargin < 3, tol = 1e-8; end
    if nargin < 4, tol_type = 'abs'; end
    if nargin < 5, max_iter = 200; end
    if nargin < 6, q_bound = []; end
    if nargin < 7, stop_mode = 'posterior'; end

    x = x0;
    warnings_cell = {};
    factor = 1.0;
    target_iters = max_iter;
    n_prior = NaN;

    if ~isempty(q_bound)
        if q_bound >= 1.0
            warnings_cell{end + 1} = 'Contraction violated: q >= 1.';
        elseif q_bound > 0.0
            factor = q_bound / (1.0 - q_bound);
            if strcmp(stop_mode, 'prior') && strcmp(tol_type, 'abs')
                first_step = abs(phi(x) - x);
                if first_step > 0 && first_step > tol * (1.0 - q_bound)
                    n_prior = max(1, ceil(log((tol * (1.0 - q_bound)) / first_step) / log(q_bound)));
                    target_iters = min(n_prior, max_iter);
                else
                    n_prior = 1;
                    target_iters = 1;
                end
            end
        end
    end

    hist = zeros(0, 4);
    converged = false;
    err_est = inf;
    final_res = inf;

    for k = 1:target_iters
        x_new = phi(x);
        if ~isfinite(x_new) || abs(x_new) > 1e100
            warnings_cell{end + 1} = 'Fixed-point iterate diverged.';
            break;
        end
        if strcmp(tol_type, 'rel')
            [raw_step, ~] = relative_error(x_new, x);
        else
            raw_step = abs(x_new - x);
        end
        err_est = factor * raw_step;
        final_res = abs(x_new - x);
        hist(end + 1, :) = [k, x_new, err_est, final_res];
        x = x_new;

        if strcmp(stop_mode, 'posterior') && err_est <= tol
            converged = true;
            break;
        end
        if strcmp(stop_mode, 'prior') && k == target_iters
            converged = true;
            break;
        end
    end

    meta = struct('n_prior', n_prior, 'stop_mode', stop_mode);
    res = make_result(x, converged, size(hist, 1), err_est, final_res, hist, warnings_cell, meta, 'FixedPoint');
end
