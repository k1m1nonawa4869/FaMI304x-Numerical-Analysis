function [min_val, max_val, x_min, x_max] = estimate_extrema_1d(func, a, b, n_grid, abs_val)
% ESTIMATE_EXTREMA_1D Ground-up dense grid scan + Golden-Section refinement on [a, b].
%   [min_val, max_val, x_min, x_max] = estimate_extrema_1d(func, a, b, n_grid, abs_val)
    if nargin < 4, n_grid = 2001; end
    if nargin < 5, abs_val = true; end

    if a > b
        tmp = a; a = b; b = tmp;
    end
    if a == b
        v = func(a);
        if abs_val, v = abs(v); end
        min_val = v; max_val = v; x_min = a; x_max = a;
        return;
    end

    ng = max(round(n_grid), 11);
    grid_x = linspace(a, b, ng);
    vals = zeros(1, ng);
    for i = 1:ng
        y = func(grid_x(i));
        if abs_val
            vals(i) = abs(y);
        else
            vals(i) = y;
        end
    end

    [min_val, idx_min] = min(vals);
    x_min = grid_x(idx_min);
    [max_val, idx_max] = max(vals);
    x_max = grid_x(idx_max);

    % Collect local interior min candidates
    cands_min = [];
    for i = 2:(ng - 1)
        if vals(i) <= vals(i - 1) && vals(i) <= vals(i + 1)
            cands_min(end + 1) = i;
        end
    end
    if idx_min > 1 && idx_min < ng && ~any(cands_min == idx_min)
        cands_min = [idx_min, cands_min];
    end
    if length(cands_min) > 5
        [~, ord_m] = sort(vals(cands_min), 'ascend');
        cands_min = cands_min(ord_m(1:5));
    end
    for k = 1:length(cands_min)
        idx = cands_min(k);
        [cx, cy] = local_golden_min(func, abs_val, false, grid_x(idx - 1), grid_x(idx + 1));
        if cy < min_val
            min_val = cy;
            x_min = cx;
        end
    end

    % Collect local interior max candidates
    cands_max = [];
    for i = 2:(ng - 1)
        if vals(i) >= vals(i - 1) && vals(i) >= vals(i + 1)
            cands_max(end + 1) = i;
        end
    end
    if idx_max > 1 && idx_max < ng && ~any(cands_max == idx_max)
        cands_max = [idx_max, cands_max];
    end
    if length(cands_max) > 5
        [~, ord_x] = sort(vals(cands_max), 'descend');
        cands_max = cands_max(ord_x(1:5));
    end
    for k = 1:length(cands_max)
        idx = cands_max(k);
        [cx, neg_cy] = local_golden_min(func, abs_val, true, grid_x(idx - 1), grid_x(idx + 1));
        cy = -neg_cy;
        if cy > max_val
            max_val = cy;
            x_max = cx;
        end
    end
end

function [x_opt, f_opt] = local_golden_min(func, abs_val, negate, left, right)
    tol = 1e-11;
    max_iter = 80;
    a = left;
    b = right;
    inv_phi = (sqrt(5.0) - 1.0) / 2.0;
    x1 = b - inv_phi * (b - a);
    x2 = a + inv_phi * (b - a);
    f1 = local_eval_scalar(func, abs_val, negate, x1);
    f2 = local_eval_scalar(func, abs_val, negate, x2);

    for iter = 1:max_iter
        if (b - a) <= tol
            break;
        end
        if f1 <= f2
            b = x2;
            x2 = x1; f2 = f1;
            x1 = b - inv_phi * (b - a);
            f1 = local_eval_scalar(func, abs_val, negate, x1);
        else
            a = x1;
            x1 = x2; f1 = f2;
            x2 = a + inv_phi * (b - a);
            f2 = local_eval_scalar(func, abs_val, negate, x2);
        end
    end
    if f1 <= f2
        x_opt = x1; f_opt = f1;
    else
        x_opt = x2; f_opt = f2;
    end
end

function val = local_eval_scalar(func, abs_val, negate, x)
    val = func(x);
    if abs_val
        val = abs(val);
    end
    if negate
        val = -val;
    end
end
