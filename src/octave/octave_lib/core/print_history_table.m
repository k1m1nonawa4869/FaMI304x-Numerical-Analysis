function print_history_table(headers, mat, max_rows)
% PRINT_HISTORY_TABLE Print formatted fixed-width intermediate iteration table.
%   print_history_table(headers, mat, max_rows)
    if nargin < 3
        max_rows = 100;
    end
    if isempty(mat)
        fprintf('(empty iteration history)\n');
        return;
    end
    nrows = size(mat, 1);
    ncols = size(mat, 2);
    nshow = min(nrows, max_rows);

    for c = 1:ncols
        if c == 1
            fprintf('%5s', headers{c});
        else
            fprintf(' | %13s', headers{c});
        end
    end
    fprintf('\n');
    for c = 1:ncols
        if c == 1
            fprintf('-----');
        else
            fprintf('-+--------------');
        end
    end
    fprintf('\n');

    for r = 1:nshow
        for c = 1:ncols
            val = mat(r, c);
            if c == 1
                fprintf('%5d', round(val));
            elseif ~isfinite(val)
                fprintf(' | %13s', 'NaN');
            elseif abs(val) ~= 0 && (abs(val) < 1e-3 || abs(val) >= 1e5)
                fprintf(' | %13.6e', val);
            else
                fprintf(' | %13.8f', val);
            end
        end
        fprintf('\n');
    end
    if nrows > max_rows
        fprintf('... (%d total rows; truncated at max_rows=%d)\n', nrows, max_rows);
    end
end
