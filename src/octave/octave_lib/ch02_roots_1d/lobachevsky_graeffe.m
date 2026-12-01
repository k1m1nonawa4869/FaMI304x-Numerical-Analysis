function res = lobachevsky_graeffe(coeffs, max_squarings, tol)
% LOBACHEVSKY_GRAEFFE Normalized Dandelin-Graeffe root-squaring from scratch (zero conv).
%   res = lobachevsky_graeffe(coeffs, max_squarings, tol)
    if nargin < 2, max_squarings = 10; end
    if nargin < 3, tol = 1e-8; end

    orig = coeffs(:).';
    idx_nz = find(abs(orig) > 0, 1, 'first');
    orig = orig(idx_nz:end);
    n = length(orig) - 1;
    b = orig / max(abs(orig));
    warnings_cell = {};
    hist = zeros(0, 3 + n);
    b_history = zeros(0, n + 1);
    prev_mod = [];
    converged = false;
    err_est = inf;
    moduli = zeros(1, n);

    for s = 1:max_squarings
        % Textbook Graeffe explicit double-sum formula (1-based index k_idx = k + 1)
        b_next = zeros(1, n + 1);
        for k = 0:n
            k_idx = k + 1;
            cross_sum = 0.0;
            j_max = min(k, n - k);
            for j = 1:j_max
                cross_sum = cross_sum + ((-1.0) ^ j) * b(k_idx - j) * b(k_idx + j);
            end
            b_next(k_idx) = ((-1.0) ^ k) * (b(k_idx) * b(k_idx) + 2.0 * cross_sum);
        end

        sc = max(abs(b_next));
        if sc == 0
            warnings_cell{end + 1} = 'Graeffe coefficients vanished; stopped early.';
            break;
        end
        b = b_next / sc;
        power_val = 2.0 ^ s;
        for k = 1:n
            if abs(b(k)) > 1e-300
                moduli(k) = (abs(b(k + 1) / b(k))) ^ (1.0 / power_val);
            else
                moduli(k) = 0.0;
            end
        end
        if ~isempty(prev_mod)
            err_est = max(abs(moduli - prev_mod));
        end
        prev_mod = moduli;
        hist(end + 1, :) = [s, power_val, err_est, moduli];
        b_history(end + 1, :) = b;
        if s >= 3 && err_est <= tol
            converged = true;
            break;
        end
    end

    if n >= 2
        sm = sort(moduli);
        if any(diff(sm) < 1e-3 * max(1.0, sm(2:end)))
            warnings_cell{end + 1} = 'Equal/near-equal root moduli detected (complex or repeated roots); raw signs may be inaccurate.';
        end
    end

    signed_roots = zeros(n, 1);
    max_res = 0.0;
    for k = 1:n
        r = moduli(k);
        [vp, ~, ~] = horner_eval(orig, r);
        [vm, ~, ~] = horner_eval(orig, -r);
        if abs(vp) <= abs(vm)
            signed_roots(k) = r;
            rv = abs(vp);
        else
            signed_roots(k) = -r;
            rv = abs(vm);
        end
        if rv > max_res
            max_res = rv;
        end
    end

    meta = struct('moduli', moduli, 'b_history', b_history);
    res = make_result(signed_roots, converged, size(hist, 1), err_est, max_res, hist, warnings_cell, meta, 'LobachevskyGraeffe');
end
