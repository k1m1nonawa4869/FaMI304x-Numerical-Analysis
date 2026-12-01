function [x_win, y_win, info] = extract_window(x, y, x_target, k, mode)
% EXTRACT_WINDOW Extract k consecutive nodes around x_target.
%   mode: 'centered' (default), 'forward', or 'backward'.
    if nargin < 5 || isempty(mode)
        mode = 'centered';
    end
    x = x(:);
    y = y(:);
    n = length(x);
    if length(y) ~= n
        error('extract_window:ShapeMismatch', 'x and y must have identical length.');
    end
    if k < 1 || k > n
        error('extract_window:InvalidK', 'k=%d must be in [1, %d].', k, n);
    end

    if strcmp(mode, 'centered')
        [~, idx] = min(abs(x - x_target));
        start_idx = idx - floor((k - 1) / 2);
    elseif strcmp(mode, 'forward')
        idx_candidates = find(x <= x_target);
        if isempty(idx_candidates)
            start_idx = 1;
        else
            start_idx = idx_candidates(end);
        end
    elseif strcmp(mode, 'backward')
        idx_candidates = find(x >= x_target);
        if isempty(idx_candidates)
            idx = n;
        else
            idx = idx_candidates(1);
        end
        start_idx = idx - k + 1;
    else
        error('extract_window:InvalidMode', 'Unsupported mode: %s', mode);
    end

    if start_idx < 1
        start_idx = 1;
    end
    if start_idx > n - k + 1
        start_idx = n - k + 1;
    end
    end_idx = start_idx + k - 1;

    x_win = x(start_idx:end_idx);
    y_win = y(start_idx:end_idx);

    info.start_idx = start_idx;
    info.end_idx = end_idx;
    info.center_local_idx = floor((k - 1) / 2) + 1;
    info.mode = mode;
end
