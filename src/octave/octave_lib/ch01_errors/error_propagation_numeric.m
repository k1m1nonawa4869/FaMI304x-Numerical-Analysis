function out = error_propagation_numeric(f, x_vals, dx_vals)
% ERROR_PROPAGATION_NUMERIC First-order central-FD forward error bound.
%   out = error_propagation_numeric(f, x_vals, dx_vals)
%   f takes a vector x; returns struct with value, abs_error, rel_error, partials, contributions.
    x = x_vals(:);
    dx = abs(dx_vals(:));
    n = length(x);
    val = f(x);
    partials = zeros(n, 1);
    contributions = zeros(n, 1);

    for i = 1:n
        h = max(1e-7, 1e-6 * max(1.0, abs(x(i))));
        xp = x;
        xm = x;
        xp(i) = x(i) + h;
        xm(i) = x(i) - h;
        df_i = (f(xp) - f(xm)) / (2.0 * h);
        partials(i) = df_i;
        contributions(i) = abs(df_i) * dx(i);
    end

    out.value = val;
    out.abs_error = sum(contributions);
    if abs(val) > 0
        out.rel_error = out.abs_error / abs(val);
    else
        out.rel_error = inf;
    end
    out.partials = partials;
    out.contributions = contributions;
end
