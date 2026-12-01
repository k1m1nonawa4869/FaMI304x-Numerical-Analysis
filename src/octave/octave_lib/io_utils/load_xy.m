function [x, y, meta] = load_xy(filepath, do_sort)
% LOAD_XY Load 2-column (x, y) tabular data from CSV or TXT files.
%   Handles European ';' delimiters with ',' decimal commas, standard CSV,
%   tabs, and whitespace, skipping blank or text header rows.
    if nargin < 2
        do_sort = true;
    end

    fid = fopen(filepath, 'r');
    if fid == -1
        error('load_xy:FileNotFound', 'Cannot open file: %s', filepath);
    end

    xs = [];
    ys = [];
    while true
        line = fgetl(fid);
        if ~ischar(line)
            break;
        end
        s = strtrim(line);
        if isempty(s)
            continue;
        end

        has_semi = ~isempty(strfind(s, ';'));
        has_tab = ~isempty(strfind(s, sprintf('\t')));
        if has_semi
            s = strrep(s, ',', '.');
            parts = strsplit(s, ';');
        elseif has_tab
            s = strrep(s, ',', '.');
            parts = strsplit(s, sprintf('\t'));
        elseif ~isempty(strfind(s, ','))
            parts = strsplit(s, ',');
        else
            parts = strsplit(s);
        end

        if length(parts) < 2
            continue;
        end
        vx = str2double(strtrim(parts{1}));
        vy = str2double(strtrim(parts{2}));
        if ~isnan(vx) && ~isnan(vy)
            xs(end + 1, 1) = vx;
            ys(end + 1, 1) = vy;
        end
    end
    fclose(fid);

    if isempty(xs)
        error('load_xy:EmptyData', 'No numeric (x, y) pairs found in: %s', filepath);
    end

    was_sorted = false;
    if do_sort && length(xs) > 1 && any(diff(xs) < 0)
        [xs, order] = sort(xs);
        ys = ys(order);
        was_sorted = true;
    end

    x = xs;
    y = ys;
    diffs = diff(x);
    if ~isempty(diffs)
        tol_u = 1e-6 * max(1.0, abs(diffs(1))) + 1e-9;
        is_uniform = all(abs(diffs - diffs(1)) <= tol_u);
    else
        is_uniform = false;
    end
    if is_uniform
        h = mean(diffs);
    else
        h = NaN;
    end

    meta.source = filepath;
    meta.n = length(x);
    meta.x_min = min(x);
    meta.x_max = max(x);
    meta.is_uniform = is_uniform;
    meta.h = h;
    meta.was_sorted = was_sorted;
end
