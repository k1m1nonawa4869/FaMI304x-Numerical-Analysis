function print_result(res, precision)
% PRINT_RESULT Display standardized summary for a SolverResult-style struct.
    if nargin < 2
        precision = 8;
    end
    title_str = res.method;
    if isempty(title_str)
        title_str = 'SolverResult';
    end
    fprintf('=== %s ===\n', title_str);
    if res.converged
        fprintf('Status     : CONVERGED\n');
    else
        fprintf('Status     : NOT CONVERGED\n');
    end
    fprintf('Iterations : %d\n', res.iterations);
    sol = res.solution;
    if isscalar(sol)
        fprintf('Solution   : %s\n', local_fmt_scalar(sol, precision));
    elseif numel(sol) <= 8
        fprintf('Solution   : %s\n', local_fmt_vec(sol, precision));
    else
        fprintf('Solution   : array(%dx%d)\n', size(sol, 1), size(sol, 2));
    end
    if ~isempty(res.error_est) && ~isnan(res.error_est)
        fprintf('Error Est. : %.*e\n', precision, res.error_est);
    end
    if ~isempty(res.residual) && ~isnan(res.residual)
        fprintf('Residual   : %.*e\n', precision, res.residual);
    end
    if ~isempty(res.warnings)
        fprintf('Warnings   :\n');
        for k = 1:length(res.warnings)
            fprintf('  - %s\n', res.warnings{k});
        end
    end
end

function s = local_fmt_scalar(v, precision)
    if abs(imag(v)) < 1e-14
        s = sprintf('%.*g', precision, real(v));
    elseif imag(v) >= 0
        s = sprintf('%.*g+%.*gi', precision, real(v), precision, imag(v));
    else
        s = sprintf('%.*g-%.*gi', precision, real(v), precision, abs(imag(v)));
    end
end

function s = local_fmt_vec(vec, precision)
    v = vec(:).';
    parts = cell(1, length(v));
    for idx = 1:length(v)
        parts{idx} = local_fmt_scalar(v(idx), precision);
    end
    s = '[';
    for idx = 1:length(parts)
        if idx > 1
            s = [s ', '];
        end
        s = [s parts{idx}];
    end
    s = [s ']'];
end
