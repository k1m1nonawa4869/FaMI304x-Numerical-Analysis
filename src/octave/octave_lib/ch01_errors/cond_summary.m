function out = cond_summary(A)
% COND_SUMMARY Ground-up matrix norms (1, 2, inf, fro) and condition numbers (zero black-box cond/inv).
%   out = cond_summary(A)
    norms_a = local_norms_from_scratch(A);
    A_inv = gauss_jordan_invert(A);
    norms_inv = local_norms_from_scratch(A_inv);

    out.norm_1   = norms_a.norm_1;
    out.norm_2   = norms_a.norm_2;
    out.norm_inf = norms_a.norm_inf;
    out.norm_fro = norms_a.norm_fro;
    out.cond_1   = norms_a.norm_1 * norms_inv.norm_1;
    out.cond_2   = norms_a.norm_2 * norms_inv.norm_2;
    out.cond_inf = norms_a.norm_inf * norms_inv.norm_inf;
    out.cond_fro = norms_a.norm_fro * norms_inv.norm_fro;
end

function ns = local_norms_from_scratch(M)
    [mr, nc] = size(M);
    col_sums = zeros(1, nc);
    for j = 1:nc
        col_sums(j) = sum(abs(M(:, j)));
    end
    row_sums = zeros(mr, 1);
    for i = 1:mr
        row_sums(i) = sum(abs(M(i, :)));
    end
    ns.norm_1 = max(col_sums);
    ns.norm_inf = max(row_sums);
    ns.norm_fro = sqrt(sum(sum(M .* M)));
    ns.norm_2 = local_spectral_power(M);
end

function s2 = local_spectral_power(M)
    if isempty(M)
        s2 = 0.0;
        return;
    end
    B = M' * M;
    n = size(B, 1);
    v = zeros(n, 1);
    for i = 1:n
        v(i) = 1.0 + 0.1 * i / n;
    end
    v = v / sqrt(sum(v .* v));
    lam = 0.0;
    tol = 1e-13;
    for iter = 1:400
        w = B * v;
        wn = sqrt(sum(w .* w));
        if wn == 0.0
            s2 = 0.0;
            return;
        end
        v_next = w / wn;
        lam_next = v_next' * (B * v_next);
        if lam > 0.0 && abs(lam_next - lam) <= tol * max(1.0, abs(lam_next))
            lam = lam_next;
            break;
        end
        v = v_next;
        lam = lam_next;
    end
    s2 = sqrt(max(0.0, lam));
end
