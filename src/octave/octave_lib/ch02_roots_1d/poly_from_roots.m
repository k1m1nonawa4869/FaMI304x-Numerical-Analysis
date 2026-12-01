function c = poly_from_roots(roots_vec)
% POLY_FROM_ROOTS Build monic descending polynomial prod_k (x - r_k) from scratch.
%   c = poly_from_roots(roots_vec)
    r = roots_vec(:);
    if isempty(r)
        error('roots_vec must contain at least one root.');
    end
    cur = 1.0;
    for k = 1:length(r)
        nxt = zeros(1, length(cur) + 1);
        nxt(1:end-1) = nxt(1:end-1) + cur;
        nxt(2:end) = nxt(2:end) - r(k) * cur;
        cur = nxt;
    end
    if max(abs(imag(cur))) < 1e-12
        c = real(cur);
    else
        c = cur;
    end
end
