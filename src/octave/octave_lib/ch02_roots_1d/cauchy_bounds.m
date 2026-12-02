function bounds = cauchy_bounds(coeffs)
% CAUCHY_BOUNDS Complex annulus and real positive/negative Cauchy root bounds.
%   bounds = cauchy_bounds(coeffs)
    c = coeffs(:).';
    idx_nz = find(abs(c) > 0, 1, 'first');
    c = c(idx_nz:end);
    n = length(c) - 1;
    a0 = abs(c(1));
    an = abs(c(end));
    bounds.R_max = 1.0 + max(abs(c(2:end))) / a0;
    if an > 0
        bounds.R_min = an / (an + max(abs(c(1:end-1))));
    else
        bounds.R_min = 0.0;
    end

    bounds.pos_upper = local_pos_upper(c);
    if an > 0
        rev_up = local_pos_upper(c(end:-1:1));
        if rev_up > 0
            bounds.pos_lower = 1.0 / rev_up;
        else
            bounds.pos_lower = 0.0;
        end
    else
        bounds.pos_lower = 0.0;
    end

    signs = (-1.0) .^ (n:-1:0);
    c_neg = c .* signs;
    bounds.neg_lower = -local_pos_upper(c_neg);
    if abs(c_neg(end)) > 0
        rev_neg_up = local_pos_upper(c_neg(end:-1:1));
        if rev_neg_up > 0
            bounds.neg_upper = -1.0 / rev_neg_up;
        else
            bounds.neg_upper = 0.0;
        end
    else
        bounds.neg_upper = 0.0;
    end
end

function u = local_pos_upper(c)
    if c(1) < 0
        c = -c;
    end
    neg_idx = find(c(2:end) < 0) + 1;
    if isempty(neg_idx)
        u = 0.0;
        return;
    end
    k = neg_idx(1) - 1;
    b_max = max(abs(c(neg_idx)));
    u = 1.0 + (b_max / c(1)) ^ (1.0 / k);
end
