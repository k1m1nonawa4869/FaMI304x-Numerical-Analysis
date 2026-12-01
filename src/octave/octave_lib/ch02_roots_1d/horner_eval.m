function [val, dval, q] = horner_eval(coeffs, x)
% HORNER_EVAL Evaluate descending-power polynomial P(x), P'(x), and quotient Q.
%   [val, dval, q] = horner_eval(coeffs, x)
    c = coeffs(:).';
    n = length(c) - 1;
    q = zeros(1, max(0, n));
    val = c(1);
    dval = 0;
    if n >= 1
        q(1) = val;
    end
    for i = 2:(n + 1)
        dval = dval * x + val;
        val = val * x + c(i);
        if i <= n
            q(i) = val;
        end
    end
end
