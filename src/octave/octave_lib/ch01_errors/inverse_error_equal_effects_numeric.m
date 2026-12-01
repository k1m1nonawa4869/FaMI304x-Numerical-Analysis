function out = inverse_error_equal_effects_numeric(f, x_vals, target_abs_error, target_rel_error)
% INVERSE_ERROR_EQUAL_EFFECTS_NUMERIC Equal Effects inverse error allocation from scratch.
%   out = inverse_error_equal_effects_numeric(f, x_vals, target_abs_error, target_rel_error)
    if nargin < 3, target_abs_error = []; end
    if nargin < 4, target_rel_error = []; end
    if isempty(target_abs_error) && isempty(target_rel_error)
        error('Specify target_abs_error and/or target_rel_error.');
    end

    x = x_vals(:);
    n = length(x);
    val = f(x);

    budgets = [];
    if ~isempty(target_abs_error)
        budgets(end + 1) = abs(target_abs_error);
    end
    if ~isempty(target_rel_error)
        if abs(val) == 0
            error('Cannot convert target_rel_error when f(x) == 0.');
        end
        budgets(end + 1) = abs(target_rel_error) * abs(val);
    end
    target_delta_f = min(budgets);

    partials = zeros(n, 1);
    for i = 1:n
        h = 1e-4 * max(1.0, abs(x(i)));
        xp = x; xm = x; xp(i) = x(i) + h; xm(i) = x(i) - h;
        d1 = (f(xp) - f(xm)) / (2.0 * h);
        h2 = 0.5 * h;
        xp2 = x; xm2 = x; xp2(i) = x(i) + h2; xm2(i) = x(i) - h2;
        d2 = (f(xp2) - f(xm2)) / (2.0 * h2);
        partials(i) = (4.0 * d2 - d1) / 3.0;
    end

    active = sum(abs(partials) > 0);
    if active == 0
        error('All partial derivatives vanish at nominal point.');
    end
    per_var_df = target_delta_f / active;
    allowed_abs = zeros(n, 1);
    allowed_rel = zeros(n, 1);

    for i = 1:n
        p = abs(partials(i));
        if p == 0
            allowed_abs(i) = inf;
            allowed_rel(i) = inf;
        else
            dx = per_var_df / p;
            allowed_abs(i) = dx;
            if x(i) ~= 0
                allowed_rel(i) = dx / abs(x(i));
            else
                allowed_rel(i) = inf;
            end
        end
    end

    out.value = val;
    out.target_abs_error = target_delta_f;
    if abs(val) > 0
        out.target_rel_error = target_delta_f / abs(val);
    else
        out.target_rel_error = inf;
    end
    out.partials = partials;
    out.per_var_budget = per_var_df;
    out.allowed_abs_errors = allowed_abs;
    out.allowed_rel_errors = allowed_rel;
end
