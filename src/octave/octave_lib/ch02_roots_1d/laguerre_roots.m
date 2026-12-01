function res = laguerre_roots(coeffs, tol, max_iter)
% LAGUERRE_ROOTS Find all real & complex polynomial roots via Laguerre + deflation.
%   res = laguerre_roots(coeffs, tol, max_iter)
    if nargin < 2, tol = 1e-12; end
    if nargin < 3, max_iter = 100; end

    orig = coeffs(:).';
    idx_nz = find(abs(orig) > 0, 1, 'first');
    orig = orig(idx_nz:end);
    cur = orig;
    roots_vec = zeros(0, 1);
    total_iters = 0;

    while (length(cur) - 1) > 2
        [r, iters] = local_laguerre_single(cur, 0.0, tol, max_iter);
        total_iters = total_iters + iters;
        r = local_polish_root(orig, r);
        roots_vec(end + 1, 1) = r;
        [~, ~, cur] = horner_eval(cur, r);
    end

    deg_rem = length(cur) - 1;
    if deg_rem == 2
        aa = cur(1); bb = cur(2); cc = cur(3);
        disc = sqrt(bb * bb - 4.0 * aa * cc);
        roots_vec(end + 1, 1) = local_polish_root(orig, (-bb + disc) / (2.0 * aa));
        roots_vec(end + 1, 1) = local_polish_root(orig, (-bb - disc) / (2.0 * aa));
    elseif deg_rem == 1
        roots_vec(end + 1, 1) = local_polish_root(orig, -cur(2) / cur(1));
    end

    max_res = 0.0;
    for ri = 1:length(roots_vec)
        [pv, ~, ~] = horner_eval(orig, roots_vec(ri));
        if abs(pv) > max_res
            max_res = abs(pv);
        end
    end
    res = make_result(roots_vec, true, total_iters, max_res, max_res, [], {}, struct('degree', length(orig) - 1), 'LaguerreAllRoots');
end

function [z, iters] = local_laguerre_single(c, z0, tol, max_iter)
    n = length(c) - 1;
    z = z0;
    iters = 0;
    for k = 1:max_iter
        iters = k;
        [val, dval, q] = horner_eval(c, z);
        if abs(val) < tol * 1e-2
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
