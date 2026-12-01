function res = lobachevsky_graeffe(coeffs, max_squarings, tol)
% LOBACHEVSKY_GRAEFFE Normalized Dandelin-Graeffe root-squaring moduli estimator.
%   res = lobachevsky_graeffe(coeffs, max_squarings, tol)
    if nargin < 2, max_squarings = 10; end
    if nargin < 3, tol = 1e-8; end

    orig = coeffs(:).';
    idx_nz = find(abs(orig) > 0, 1, 'first');
    orig = orig(idx_nz:end);
    n = length(orig) - 1;
    b = orig / max(abs(orig));
    warnings_cell = {};
    hist = zeros(0, 3);
    prev_mod = [];
    converged = false;
    err_est = inf;
    moduli = zeros(1, n);

    for s = 1:max_squarings
        signs = (-1.0) .^ (n:-1:0);
        b_neg = b .* signs;
        c = conv(b, b_neg);
        b_next = ((-1.0) ^ n) * c(1:2:end);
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
        hist(end + 1, :) = [s, power_val, err_est];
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

    res = make_result(signed_roots, converged, size(hist, 1), err_est, max_res, hist, warnings_cell, struct('moduli', moduli), 'LobachevskyGraeffe');
end
