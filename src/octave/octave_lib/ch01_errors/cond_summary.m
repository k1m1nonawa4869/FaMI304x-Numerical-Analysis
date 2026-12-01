function out = cond_summary(A)
% COND_SUMMARY Compute matrix norms (1, 2, inf, fro) and condition numbers.
%   out = cond_summary(A)
    out.norm_1   = norm(A, 1);
    out.norm_2   = norm(A, 2);
    out.norm_inf = norm(A, inf);
    out.norm_fro = norm(A, 'fro');
    out.cond_1   = cond(A, 1);
    out.cond_2   = cond(A, 2);
    out.cond_inf = cond(A, inf);
    out.cond_fro = norm(A, 'fro') * norm(inv(A), 'fro');
end
