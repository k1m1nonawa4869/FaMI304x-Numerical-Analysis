% Standalone GNU Octave / MATLAB-compatible test suite for Phase 0 core & I/O
fprintf('Running Octave core & I/O unit tests...\n');

this_dir = fileparts(mfilename('fullpath'));
repo_root = fileparts(fileparts(this_dir));

% 1. make_result & print_result
res = make_result(1.25, true, 4, 1e-8, 2e-12, [], {}, struct(), 'OctaveSmoke');
assert(res.converged == true);
assert(res.iterations == 4);
assert(abs(res.solution - 1.25) < 1e-14);

% 2. relative_error (normal & zero-guard)
[err1, g1] = relative_error(2.0, 1.5);
assert(~g1 && abs(err1 - 0.25) < 1e-12);
[err2, g2] = relative_error(0.0, 1e-4);
assert(g2 && abs(err2 - 1e-4) < 1e-12);

% 3. load_xy on European CSV (19data.csv)
[x, y, meta] = load_xy(fullfile(repo_root, 'data', '19data.csv'));
assert(length(x) == 141);
assert(abs(x(1) - 1.0) < 1e-12);
assert(abs(y(1) - 1.8881653) < 1e-7);
assert(meta.is_uniform);
assert(abs(meta.h - 0.1) < 1e-9);

% 4. load_matrix with fractions
M = load_matrix(fullfile(repo_root, 'data', 'matrices', 'sample_fractions.txt'));
assert(isequal(size(M), [3, 3]));
assert(abs(M(1, 2) - (-1.0 / 3.0)) < 1e-12);
assert(abs(M(3, 3) - (7.0 / 8.0)) < 1e-12);

% 5. extract_window centered
[xw, yw, info] = extract_window(x, y, 7.83, 9, 'centered');
assert(length(xw) == 9 && length(yw) == 9);
assert(xw(1) < 7.83 && xw(end) > 7.83);
assert(info.center_local_idx == 5);

% 6. Ch 01 ground-up error & conditioning utilities
f_seg = @(v) (v(2)^2 / 2) * (v(1) - sin(v(1)));
ep_out = error_propagation_numeric(f_seg, [1.65; 1.875], [0.005; 0.0005]);
assert(abs(ep_out.value - ((1.875^2 / 2) * (1.65 - sin(1.65)))) < 1e-12);
inv_out = inverse_error_equal_effects_numeric(f_seg, [1.65; 1.875], [], 0.0005);
assert(abs(inv_out.allowed_abs_errors(1) * abs(inv_out.partials(1)) - 0.5 * inv_out.target_abs_error) < 1e-12);
assert(abs(machine_epsilon_est(false) - eps) < 1e-15);
H4 = hilbert_matrix(4);
x_h4 = gauss_solve_pp(H4, H4 * ones(4, 1));
assert(max(abs(x_h4 - ones(4, 1))) < 1e-10);
cs = cond_summary(H4);
assert(cs.cond_2 > 1e4);

% 6b. Ground-up 1D extrema estimator
[mn, mx, ~, xm] = estimate_extrema_1d(@(x) x^2 - 1.0, -1.0, 1.0, 501, true);
assert(abs(mn) < 1e-5 && abs(mx - 1.0) < 1e-5 && abs(xm) < 1e-3);

% 7. Ch 02 root-finding & polynomial solvers
c19 = [1, 1, -12, 5, -7, 15];
[pv, ~, q] = horner_eval(c19, 2.0);
assert(abs(pv - (32 + 16 - 96 + 20 - 14 + 15)) < 1e-12);
assert(length(q) == 5);
bnds = cauchy_bounds(c19);
assert(bnds.pos_upper >= 3.0 && bnds.neg_lower <= -4.0);

f1 = @(x) exp(x) - cos(2*x);
df1 = @(x) exp(x) + 2*sin(2*x);
d2f1 = @(x) exp(x) + 4*cos(2*x);

rb = bisection(f1, -0.6, -0.2, 1e-10, 'abs', 200, 'posterior');
rc = chord_method(f1, -0.6, -0.2, d2f1, 1e-10, 'abs', 200, 'residual');
rr = regula_falsi(f1, -0.6, -0.2, 1e-10, 'abs', 200, 'illinois');
rs = secant(f1, -0.6, -0.2, 1e-10, 'abs', 200);
rn = newton_raphson(f1, df1, -0.6, 1e-11, 'abs', 100, 1, [-0.6, -0.2]);
assert(rb.converged && rc.converged && rr.converged && rs.converged && rn.converged);
assert(abs(rb.solution - rn.solution) < 1e-9);

phi = @(x) (7.0 + exp(-x)) / 10.0;
rfp = fixed_point(phi, 0.7, 1e-11, 'abs', 200, 0.06, 'posterior');
rst = steffensen(phi, 0.7, 1e-11, 'abs', 100);
assert(rfp.converged && rst.converged && abs(rfp.solution - rst.solution) < 1e-10);

rmul = muller(@(z) horner_eval(c19, z), -0.8, 0.0, 0.9, 1e-10, 100);
[rmul_val, ~, ~] = horner_eval(c19, rmul.solution);
assert(rmul.converged && abs(rmul_val) < 1e-9);

rlag = laguerre_roots(c19, 1e-12, 100);
rbai = bairstow_roots(c19, 0.5, 0.5, 1e-11, 200);
assert(rlag.converged && rbai.converged && length(rlag.solution) == 5 && length(rbai.solution) == 5);
assert(rlag.residual < 1e-10 && rbai.residual < 1e-10);

c_gr = poly_from_roots([1.0, 2.5, -6.0]);
assert(max(abs(c_gr - [1.0, 2.5, -18.5, 15.0])) < 1e-12);
rgr = lobachevsky_graeffe(c_gr, 8, 1e-8);
assert(rgr.residual < 1e-5);

fprintf('ALL OCTAVE TESTS PASSED.\n');
