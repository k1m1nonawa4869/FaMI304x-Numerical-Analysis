function res = make_result(solution, converged, iterations, error_est, residual, history, warnings_cell, meta, method)
% MAKE_RESULT Standardized solver output struct mirroring Python SolverResult.
%   res = make_result(solution, converged, iterations, error_est, residual, history, warnings_cell, meta, method)
    if nargin < 4, error_est = NaN; end
    if nargin < 5, residual = NaN; end
    if nargin < 6, history = []; end
    if nargin < 7, warnings_cell = {}; end
    if nargin < 8, meta = struct(); end
    if nargin < 9, method = ''; end

    res.solution   = solution;
    res.converged  = logical(converged);
    res.iterations = iterations;
    res.error_est  = error_est;
    res.residual   = residual;
    res.history    = history;
    res.warnings   = warnings_cell;
    res.meta       = meta;
    res.method     = method;
end
