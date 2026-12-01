function eps_val = machine_epsilon_est(use_single)
% MACHINE_EPSILON_EST Empirically determine IEEE-754 machine epsilon by halving.
%   eps_val = machine_epsilon_est(use_single)
    if nargin < 1
        use_single = false;
    end
    if use_single
        one = single(1.0);
        eps_s = single(1.0);
        while (one + eps_s / single(2.0)) ~= one
            eps_s = eps_s / single(2.0);
        end
        eps_val = double(eps_s);
    else
        one = 1.0;
        eps_val = 1.0;
        while (one + eps_val / 2.0) ~= one
            eps_val = eps_val / 2.0;
        end
    end
end
