import time
import numpy as np

from pymor.reductors.data_driven import DataDrivenReductor

import config
from fom import get_fom
from pod_deim import compute_pod_basis
from validation_loop import run_ml_loop
from ml_helpers import make_regressor, make_scalers

fom = get_fom()

parameter_space = config.parameter_space

training_mus = config.training_mus + config.random_training_mus

# Subsample evaluation indices
n_train = len(training_mus)
eval_step = 1
eval_indices = list(range(eval_step - 1, n_train, eval_step))
if eval_indices[-1] != n_train - 1:
    eval_indices.append(n_train - 1)
if config.ML_ONLY_FINAL:
    eval_indices = [eval_indices[-1]]
num_training_points = np.array([j + 1 for j in eval_indices])

#### POD BASIS ###############################################################

tic_reduction = time.perf_counter()
print('Computing POD basis...')
RB, _ = compute_pod_basis()
print(f'POD basis size: {len(RB)}')

from pymor.algorithms.projection import project
output_op_red = project(fom.g, None, RB)
reduction_time = time.perf_counter() - tic_reduction

#### COLLECT TRAINING DATA ####################################################

tic_snapshots = time.perf_counter()
print('Collecting training data...')
projected_training_snapshots = []
training_outputs = []
num_time_steps = None

for mu in training_mus:
    data = fom.compute(solution=True, output=True, mu=mu)
    projected_training_snapshots.append(data['solution'].inner(RB))
    training_outputs.append(data['output'])
    if num_time_steps is None:
        num_time_steps = len(data['solution'])
    del data

projected_training_snapshots = np.vstack(projected_training_snapshots)

training_outputs = np.array(training_outputs) if not isinstance(training_outputs[0], np.ndarray) else training_outputs
snapshot_time = time.perf_counter() - tic_snapshots

#### MAKE REDUCTOR ####################################################

def make_reductor(mus, snapshots, ml_method, ml_time_vectorized):
    input_scaler, output_scaler = make_scalers(ml_time_vectorized, ml_method)
    return DataDrivenReductor(mus, snapshots,
                              regressor=make_regressor(ml_method), target_quantity='solution',
                              T=fom.T, time_vectorized=ml_time_vectorized,
                              output_functional=output_op_red,
                              input_scaler=input_scaler, output_scaler=output_scaler)

#### RUN TEST LOOP ####################################################

BASE_PATH_PREFIX = "navier_stokes/ml/fom_pod_state_output_ml"
run_ml_loop(fom, RB, eval_indices, training_mus, make_reductor, projected_training_snapshots,
            num_time_steps, snapshot_time, reduction_time, BASE_PATH_PREFIX)
