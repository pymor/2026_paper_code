import time
import numpy as np

from pymor.algorithms.dmd import dmd
from pymor.operators.constructions import VectorArrayOperator
from pymor.solvers.least_squares import QRLeastSquaresSolver
from ufl import conditional, le

import config
from fom import FenicsxNavierStokesModel
from tools.setup_io import setup_io, savetxt_with_metadata

BASE_PATH, METADATA = setup_io('navier_stokes/dmd')

NUM_DMD_MODES = 15
NUM_VALUES = 8


fom = FenicsxNavierStokesModel(T=config.T, refine=config.REFINE,
                               inlet_expression=lambda t: conditional(le(t, 1), t, 1))


def mean_l2_norm(X):
    return np.linalg.norm(X.norm()) / np.sqrt(len(X))


mu = fom.parameters.parse(0.001)

tic_snapshot = time.perf_counter()
X = fom.solve(mu=mu)
fom.apply_inlet_shift(X, copy=False)
snapshot_time = time.perf_counter() - tic_snapshot

X = X[3 * len(X) // 4:]

u_lim, p_lim = fom.visualizer.get_limits(X, NUM_VALUES)
u_min, u_max = u_lim[0], u_lim[1]
p_min, p_max = p_lim[0], p_lim[1]

tic_dmd = time.perf_counter()
W, omegas = dmd(X, modes=NUM_DMD_MODES, cont_time_dt=fom.dt, order='phase')
dmd_time = time.perf_counter() - tic_dmd
print(f"Number of DMD modes: {len(W)}")
print(f"Continuous-time DMD eigenvalues: {omegas}")

discrete_time_evals = np.exp(omegas * fom.dt)

omegas_data = np.column_stack((omegas.real, omegas.imag))
savetxt_with_metadata(BASE_PATH / 'continuous_time_evals.dat', omegas_data, METADATA, header='Re Im', comments="", fmt="%.8f")

discrete_time_evals_data = np.column_stack((discrete_time_evals.real, discrete_time_evals.imag))
savetxt_with_metadata(BASE_PATH / 'discrete_time_evals.dat', discrete_time_evals_data, METADATA, header='Re Im', comments="", fmt="%.8f")


#### RECONSTRUCT WITH SUBSETS OF MODES ########################################

t = np.arange(len(X)) * fom.dt
lstsq_solver = QRLeastSquaresSolver()
X_norm = mean_l2_norm(X)

# FOM drag/lift for the second half of the time series
drag_fom, lift_fom = fom.g.apply(X, mu=mu).to_numpy()

# Evaluate errors for 1, 3, 5, ..., NUM_DMD_MODES modes
eval_modes = list(range(1, NUM_DMD_MODES + 1, 2))
if eval_modes[-1] != NUM_DMD_MODES:
    eval_modes.append(NUM_DMD_MODES)

state_errors = {}
drag_errors = {}
lift_errors = {}
drag_dmd_all = {}
lift_dmd_all = {}

for k in eval_modes:
    W_k = W[:k]
    omegas_k = omegas[:k]
    b_k = lstsq_solver.solve(VectorArrayOperator(W_k), X[0])
    exp_factors_k = np.exp(np.outer(omegas_k, t))
    coeffs_k = b_k.to_numpy() * exp_factors_k
    X_dmd_k = W_k.lincomb(coeffs_k)

    state_errors[k] = mean_l2_norm(X_dmd_k - X) / X_norm

    drag_dmd_k, lift_dmd_k = fom.g.apply(X_dmd_k, mu=mu).to_numpy().real
    drag_dmd_all[k] = drag_dmd_k
    lift_dmd_all[k] = lift_dmd_k

    drag_errors[k] = np.linalg.norm(drag_fom - drag_dmd_k) / np.linalg.norm(drag_fom)
    lift_errors[k] = np.linalg.norm(lift_fom - lift_dmd_k) / np.linalg.norm(lift_fom)

    print(f"  {k:2d} modes: state={state_errors[k]:.4e}  drag={drag_errors[k]:.4e}  lift={lift_errors[k]:.4e}")

#### SAVE DATA ################################################################

# Convergence data: errors vs number of modes
error_data = np.array([[k, state_errors[k], drag_errors[k], lift_errors[k]] for k in eval_modes])
savetxt_with_metadata(BASE_PATH / 'dmd_mode_errors.dat', error_data, METADATA, '%.6e',
           header='num_modes state_rel_error drag_rel_error lift_rel_error', comments='')

# Drag/lift time series: FOM + DMD for each mode count
# First column is time, then FOM, then DMD for each k
ts = t + fom.T / 2  # absolute time (second half of simulation)
drag_cols = [ts, drag_fom] + [drag_dmd_all[k] for k in eval_modes]
lift_cols = [ts, lift_fom] + [lift_dmd_all[k] for k in eval_modes]
header_modes = ' '.join([f'dmd_{k}' for k in eval_modes])
savetxt_with_metadata(BASE_PATH / 'drag_timeseries.dat', np.column_stack(drag_cols), METADATA, '%.6e',
           header=f't fom {header_modes}', comments='')
savetxt_with_metadata(BASE_PATH / 'lift_timeseries.dat', np.column_stack(lift_cols), METADATA, '%.6e',
           header=f't fom {header_modes}', comments='')

#### VISUALIZE ################################################################

# FOM vs 5-mode DMD reconstruction at final time point
k_vis = 5
W_vis = W[:k_vis]
omegas_vis = omegas[:k_vis]
b_vis = lstsq_solver.solve(VectorArrayOperator(W_vis), X[0])
X_dmd_vis = W_vis.lincomb(b_vis.to_numpy() * np.exp(np.outer(omegas_vis, t)))

X_final = X[-1]
X_dmd_final = X_dmd_vis[-1]

# Compute shared color limits from both solutions
both = X_final.copy()
both.append(X_dmd_final)
u_lim_final, p_lim_final = fom.visualizer.get_limits(both, None)
del both

fom.visualize(X_final, filename=BASE_PATH / f'fom_final_{mu.to_numpy().item():.4f}',
              num_values=1, u_lim=u_lim_final, p_lim=p_lim_final)
fom.visualize(X_dmd_final, filename=BASE_PATH / f'dmd_{k_vis}modes_final_{mu.to_numpy().item():.4f}',
              num_values=1, u_lim=u_lim_final, p_lim=p_lim_final)

# Individual DMD modes
for i in range(len(W)):
    mode_u_lim, mode_p_lim = fom.visualizer.get_limits(W[i], 1)
    fom.visualize(W[i], filename=BASE_PATH / f'dmd_mode_{i}_{mu.to_numpy().item():.4f}',
                  num_values=1, u_lim=mode_u_lim, p_lim=mode_p_lim)

#### WRITE RESULTS.TEX ########################################################

with open(BASE_PATH / 'results.tex', 'wt') as f:
    print(fr"""
\newcommand{{\DMDNumModes}}{{{len(W)}}}
\newcommand{{\DMDNumSnapshots}}{{{len(X)}}}
\newcommand{{\DMDTimeSnapshot}}{{{round(snapshot_time)}}}
\newcommand{{\DMDTimeDMD}}{{{round(dmd_time)}}}""",
        file=f)
    for k in eval_modes:
        print(fr"\newcommand{{\DMDRelErrorState{k}}}{{{state_errors[k]:.2e}}}", file=f)
        print(fr"\newcommand{{\DMDRelErrorDrag{k}}}{{{drag_errors[k]:.2e}}}", file=f)
        print(fr"\newcommand{{\DMDRelErrorLift{k}}}{{{lift_errors[k]:.2e}}}", file=f)

print('Done! Results saved to', BASE_PATH)
