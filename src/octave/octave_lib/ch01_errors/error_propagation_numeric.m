function out = error_propagation_numeric(f, x_vals, dx_vals)
% ERROR_PROPAGATION_NUMERIC 4th-order Richardson central-FD forward error bound from scratch.
%   out = error_propagation_numeric(f, x_vals, dx_vals)
    x = x_vals(:);
    dx = abs(dx_vals(:));
    n = length(x);
    val = f(x);
    partials = zeros(n, 1);
    contributions = zeros(n, 1);

    for i = 1:n
        h = 1e-4 * max(1.0, abs(x(i)));
        xp = x; xm = x;
        xp(i) = x(i) + h;
        xm(i) = x(i) - h;
        d1 = (f(xp) - f(xm)) / (2.0 * h);

        h2 = 0.5 * h;
        xp2 = x; xm2 = x;
        xp2(i) = x(i) + h2;
        xm2(i) = x(i) - h2;
        d2 = (f(xp2) - f(xm2)) / (2.0 * h2);

        df_i = (4.0 * d2 - d1) / 3.0;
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
    if out.abs_error > 0
        out.shares_pct = 100.0 * contributions / out.abs_error;
    else
        out.shares_pct = zeros(n, 1);
    end
    out.partials = partials;
    out.contributions = contributions;
end
