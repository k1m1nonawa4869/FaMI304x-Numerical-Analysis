function res = laguerre_roots(coeffs, tol, max_iter)
% LAGUERRE_ROOTS Find all real & complex polynomial roots via Laguerre + deflation + trace.
%   res = laguerre_roots(coeffs, tol, max_iter)
    if nargin < 2, tol = 1e-12; end
    if nargin < 3, max_iter = 100; end

    orig = coeffs(:).';
    idx_nz = find(abs(orig) > 0, 1, 'first');
    orig = orig(idx_nz:end);
    cur = orig;
    roots_vec = zeros(0, 1);
    stage_hist = zeros(0, 7);
    first_root_hist = [];
    total_iters = 0;
    stage_idx = 0;

    while (length(cur) - 1) > 2
        stage_idx = stage_idx + 1;
        deg = length(cur) - 1;
        [r_raw, iters, rhist] = local_laguerre_single(cur, 0.0, tol, max_iter);
        if stage_idx == 1
            first_root_hist = rhist;
        end
        total_iters = total_iters + iters;
        r_pol = local_polish_root(orig, r_raw);
        roots_vec(end + 1, 1) = r_pol;
        [rv_raw, ~, ~] = horner_eval(orig, r_raw);
        [rv_pol, ~, ~] = horner_eval(orig, r_pol);
        stage_hist(end + 1, :) = [stage_idx, deg, real(r_pol), imag(r_pol), iters, abs(rv_raw), abs(rv_pol)];
        [~, ~, cur] = horner_eval(cur, r_pol);
    end

    deg_rem = length(cur) - 1;
    if deg_rem == 2
        stage_idx = stage_idx + 1;
        aa = cur(1); bb = cur(2); cc = cur(3);
        disc = sqrt(bb * bb - 4.0 * aa * cc);
        cands = [(-bb + disc) / (2.0 * aa), (-bb - disc) / (2.0 * aa)];
        for ci = 1:2
            r_raw = cands(ci);
            r_pol = local_polish_root(orig, r_raw);
            roots_vec(end + 1, 1) = r_pol;
            [rv_raw, ~, ~] = horner_eval(orig, r_raw);
            [rv_pol, ~, ~] = horner_eval(orig, r_pol);
            stage_hist(end + 1, :) = [stage_idx, 2, real(r_pol), imag(r_pol), 0, abs(rv_raw), abs(rv_pol)];
        end
    elseif deg_rem == 1
        stage_idx = stage_idx + 1;
        r_raw = -cur(2) / cur(1);
        r_pol = local_polish_root(orig, r_raw);
        roots_vec(end + 1, 1) = r_pol;
        [rv_raw, ~, ~] = horner_eval(orig, r_raw);
        [rv_pol, ~, ~] = horner_eval(orig, r_pol);
        stage_hist(end + 1, :) = [stage_idx, 1, real(r_pol), imag(r_pol), 0, abs(rv_raw), abs(rv_pol)];
    end

    max_res = 0.0;
    for ri = 1:length(roots_vec)
        [pv, ~, ~] = horner_eval(orig, roots_vec(ri));
        if abs(pv) > max_res
            max_res = abs(pv);
        end
    end
    meta = struct('degree', length(orig) - 1, 'first_root_hist', first_root_hist);
    res = make_result(roots_vec, true, total_iters, max_res, max_res, stage_hist, {}, meta, 'LaguerreAllRoots');
end

function [z, iters, rhist] = local_laguerre_single(c, z0, tol, max_iter)
    n = length(c) - 1;
    z = z0;
    iters = 0;
    rhist = zeros(0, 6);
    for k = 1:max_iter
        iters = k;
        [val, dval, q] = horner_eval(c, z);
        if abs(val) < tol * 1e-2
            rhist(end + 1, :) = [k, real(z), imag(z), 0.0, abs(val), 0.0];
            return;
        end
        if length(q) >= 2
            [~, ddval_half, ~] = horner_eval(q, z);
        else
            ddval_half = 0.0;
        end
        d2val = 2.0 * ddval_half;
        G = dval / val;
        H = G * G - d2val / val;
        rad = sqrt(max(0, n - 1) * (n * H - G * G));
        den1 = G + rad;
        den2 = G - rad;
        if abs(den1) >= abs(den2)
            denom = den1;
        else
            denom = den2;
        end
        if abs(denom) < 1e-15
            dz = 0.37 + 0.53i;
        else
            dz = n / denom;
        end
        z = z - dz;
        [vn, ~, ~] = horner_eval(c, z);
        rhist(end + 1, :) = [k, real(z), imag(z), abs(dz), abs(vn), abs(G)];
        if abs(dz) <= tol
            return;
        end
    end
end

function z = local_polish_root(orig, z)
    for k = 1:30
        [val, dval, ~] = horner_eval(orig, z);
        if abs(val) < 1e-14 || abs(dval) < 1e-15
            break;
        end
        step = val / dval;
        z = z - step;
        if abs(step) <= 1e-13
            break;
        end
    end
    if abs(imag(z)) < 1e-11
        z = real(z);
    end
end
