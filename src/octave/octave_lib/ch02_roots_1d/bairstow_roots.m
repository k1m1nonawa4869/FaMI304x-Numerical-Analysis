function res = bairstow_roots(coeffs, u0, v0, tol, max_iter)
% BAIRSTOW_ROOTS Extract real quadratic factors x^2 + u*x + v in real arithmetic with step trace.
%   res = bairstow_roots(coeffs, u0, v0, tol, max_iter)
    if nargin < 2, u0 = 0.5; end
    if nargin < 3, v0 = 0.5; end
    if nargin < 4, tol = 1e-10; end
    if nargin < 5, max_iter = 200; end

    orig = coeffs(:).';
    idx_nz = find(abs(orig) > 0, 1, 'first');
    orig = orig(idx_nz:end);
    cur = orig / orig(1);
    roots_vec = zeros(0, 1);
    warnings_cell = {};
    stage_hist = zeros(0, 7);
    first_factor_hist = [];
    total_iters = 0;
    stage_idx = 0;

    while (length(cur) - 1) >= 3
        stage_idx = stage_idx + 1;
        n = length(cur) - 1;
        ui = u0;
        vi = v0;
        if abs(cur(2)) > 1e-6 || abs(cur(3)) > 1e-6
            ui = cur(2) / cur(1);
            vi = cur(3) / cur(1);
        end
        [u_f, v_f, q_rem, iters, conv_flag, warns, fhist, rem_n] = local_bairstow_step(cur, ui, vi, tol, max_iter);
        if ~conv_flag
            [u_f, v_f, q_rem, iters2, ~, warns2, fhist2, rem_n] = local_bairstow_step(cur, 0.73, -1.17, tol, max_iter);
            iters = iters + iters2;
            warns = [warns, warns2];
            fhist = [fhist; fhist2];
        end
        if stage_idx == 1
            first_factor_hist = fhist;
        end
        total_iters = total_iters + iters;
        warnings_cell = [warnings_cell, warns];
        disc = u_f * u_f - 4.0 * v_f;
        stage_hist(end + 1, :) = [stage_idx, n, u_f, v_f, disc, iters, rem_n];
        sdisc = sqrt(complex(disc));
        roots_vec(end + 1, 1) = local_bairstow_polish(orig, (-u_f + sdisc) / 2.0);
        roots_vec(end + 1, 1) = local_bairstow_polish(orig, (-u_f - sdisc) / 2.0);
        cur = q_rem;
    end

    deg_rem = length(cur) - 1;
    if deg_rem == 2
        stage_idx = stage_idx + 1;
        u_f = cur(2) / cur(1);
        v_f = cur(3) / cur(1);
        disc = u_f * u_f - 4.0 * v_f;
        stage_hist(end + 1, :) = [stage_idx, 2, u_f, v_f, disc, 0, 0.0];
        sdisc = sqrt(complex(disc));
        roots_vec(end + 1, 1) = local_bairstow_polish(orig, (-u_f + sdisc) / 2.0);
        roots_vec(end + 1, 1) = local_bairstow_polish(orig, (-u_f - sdisc) / 2.0);
    elseif deg_rem == 1
        stage_idx = stage_idx + 1;
        stage_hist(end + 1, :) = [stage_idx, 1, cur(2) / cur(1), 0.0, 0.0, 0, 0.0];
        roots_vec(end + 1, 1) = local_bairstow_polish(orig, -cur(2) / cur(1));
    end

    max_res = 0.0;
    for ri = 1:length(roots_vec)
        [pv, ~, ~] = horner_eval(orig, roots_vec(ri));
        if abs(pv) > max_res
            max_res = abs(pv);
        end
    end
    meta = struct('degree', length(orig) - 1, 'first_factor_hist', first_factor_hist);
    res = make_result(roots_vec, true, total_iters, max_res, max_res, stage_hist, warnings_cell, meta, 'BairstowAllRoots');
end

function [u, v, quot, iters, converged, warns, fhist, rem_norm] = local_bairstow_step(a, u0, v0, tol, max_iter)
    n = length(a) - 1;
    u = u0;
    v = v0;
    warns = {};
    converged = false;
    iters = 0;
    fhist = zeros(0, 10);
    b = zeros(1, n + 1);
    rem_norm = inf;
    for k = 1:max_iter
        iters = k;
        b = zeros(1, n + 1);
        b(1) = a(1);
        b(2) = a(2) - u * b(1);
        for j = 3:(n + 1)
            b(j) = a(j) - u * b(j - 1) - v * b(j - 2);
        end
        c = zeros(1, n);
        c(1) = b(1);
        if n >= 2
            c(2) = b(2) - u * c(1);
        end
        for j = 3:n
            c(j) = b(j) - u * c(j - 1) - v * c(j - 2);
        end
        bn1 = b(n);
        bn = b(n + 1);
        rem_norm = hypot(bn1, bn);
        cn2 = c(n - 1);
        cn1 = c(n);
        if n >= 3
            cn3 = c(n - 2);
        else
            cn3 = 0.0;
        end
        det = cn2 * cn2 - cn1 * cn3;
        if abs(det) < 1e-14
            u = u + 0.37;
            v = v + 0.53;
            warns{end + 1} = 'Near-singular Bairstow 2x2 Jacobian; perturbed (u, v).';
            continue;
        end
        du = (bn1 * cn2 - bn * cn3) / det;
        dv = (cn2 * bn - cn1 * bn1) / det;
        u = u + du;
        v = v + dv;
        fhist(end + 1, :) = [k, u, v, bn1, bn, cn2, cn1, det, du, dv];
        if hypot(du, dv) <= tol && rem_norm <= max(tol * 10.0, 1e-12)
            converged = true;
            b(1) = a(1);
            b(2) = a(2) - u * b(1);
            for j = 3:(n + 1)
                b(j) = a(j) - u * b(j - 1) - v * b(j - 2);
            end
            rem_norm = hypot(b(n), b(n + 1));
            break;
        end
    end
    quot = b(1:(n - 1));
end

function z = local_bairstow_polish(orig, z)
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
