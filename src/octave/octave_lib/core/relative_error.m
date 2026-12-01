function [err, guarded] = relative_error(x_new, x_old, p, zero_guard)
% RELATIVE_ERROR Safeguarded relative step difference ||x_new - x_old|| / ||x_new||.
%   Falls back to absolute difference when ||x_new|| < zero_guard.
    if nargin < 3 || isempty(p)
        p = inf;
    end
    if nargin < 4 || isempty(zero_guard)
        zero_guard = 1e-15;
    end
    diff_vec = x_new(:) - x_old(:);
    new_vec = x_new(:);
    num = norm(diff_vec, p);
    den = norm(new_vec, p);
    if den < zero_guard
        err = num;
        guarded = true;
    else
        err = num / den;
        guarded = false;
    end
end
