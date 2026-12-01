function res = fixed_point(phi, x0, tol, tol_type, max_iter, q_bound, stop_mode)
% FIXED_POINT Simple fixed-point iteration x_{k+1} = phi(x_k) (Lap don) with full history.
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
    first_step = abs(phi(x) - x);

    if ~isempty(q_bound)
        if q_bound >= 1.0
            warnings_cell{end + 1} = 'Contraction violated: q >= 1.';
        elseif q_bound > 0.0
            factor = q_bound / (1.0 - q_bound);
            if first_step > 0 && first_step > tol * (1.0 - q_bound)
                n_prior = max(1, ceil(log((tol * (1.0 - q_bound)) / first_step) / log(q_bound)));
            else
                n_prior = 1;
            end
            if strcmp(stop_mode, 'prior') && strcmp(tol_type, 'abs')
                target_iters = min(n_prior, max_iter);
            end
        end
    end

    hist = zeros(0, 6);
    converged = false;
    err_est = inf;
    final_res = inf;

    for k = 1:target_iters
        x_new = phi(x);
        if ~isfinite(x_new) || abs(x_new) > 1e100
            warnings_cell{end + 1} = 'Fixed-point iterate diverged.';
            break;
        end
        step_diff = abs(x_new - x);
        if strcmp(tol_type, 'rel')
            [raw_step, ~] = relative_error(x_new, x);
        else
            raw_step = step_diff;
        end
        err_est = factor * raw_step;
        if ~isempty(q_bound) && q_bound > 0 && q_bound < 1
            err_prior = ((q_bound ^ k) / (1.0 - q_bound)) * first_step;
        else
            err_prior = NaN;
        end
        final_res = step_diff;
        hist(end + 1, :) = [k, x, x_new, step_diff, err_prior, err_est];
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

    meta = struct('n_prior', n_prior, 'first_step', first_step, 'factor_post', factor, 'stop_mode', stop_mode);
    res = make_result(x, converged, size(hist, 1), err_est, final_res, hist, warnings_cell, meta, 'FixedPoint');
end
