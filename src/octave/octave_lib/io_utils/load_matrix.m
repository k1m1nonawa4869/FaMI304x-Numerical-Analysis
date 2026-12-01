function A = load_matrix(filepath)
% LOAD_MATRIX Load a numeric matrix from TXT or CSV, supporting fractions (e.g. 1/3).
    fid = fopen(filepath, 'r');
    if fid == -1
        error('load_matrix:FileNotFound', 'Cannot open file: %s', filepath);
    end

    rows = {};
    while true
        line = fgetl(fid);
        if ~ischar(line)
            break;
        end
        s = strtrim(line);
        if isempty(s)
            continue;
        end
        if ~isempty(strfind(s, ';'))
            s = strrep(s, ',', '.');
            tokens = strsplit(s, ';');
        elseif ~isempty(strfind(s, ','))
            tokens = strsplit(s, ',');
        else
            tokens = strsplit(s);
        end

        row_vals = [];
        valid_row = true;
        for k = 1:length(tokens)
            tok = strtrim(tokens{k});
            if isempty(tok)
                continue;
            end
            val = parse_num_token(tok);
            if isnan(val)
                valid_row = false;
                break;
            end
            row_vals(1, end + 1) = val;
        end
        if valid_row && ~isempty(row_vals)
            rows{end + 1} = row_vals;
        end
    end
    fclose(fid);

    if isempty(rows)
        error('load_matrix:EmptyData', 'No numeric rows found in: %s', filepath);
    end

    ncols = length(rows{1});
    A = zeros(length(rows), ncols);
    for r = 1:length(rows)
        if length(rows{r}) ~= ncols
            error('load_matrix:ShapeMismatch', 'Inconsistent column count at row %d.', r);
        end
        A(r, :) = rows{r};
    end
end

function v = parse_num_token(tok)
    slash_idx = strfind(tok, '/');
    if length(slash_idx) == 1
        num_str = strtrim(tok(1:slash_idx - 1));
        den_str = strtrim(tok(slash_idx + 1:end));
        num_v = str2double(num_str);
        den_v = str2double(den_str);
        if ~isnan(num_v) && ~isnan(den_v) && den_v ~= 0
            v = num_v / den_v;
            return;
        end
    end
    v = str2double(tok);
end
