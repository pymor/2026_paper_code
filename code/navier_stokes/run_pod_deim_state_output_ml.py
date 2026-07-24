import time
import numpy as np

from pymor.reductors.data_driven import DataDrivenReductor

import config
from fom import get_fom
from pod_deim import reduce_pod_deim
from validation_loop import run_ml_loop
from ml_helpers import make_regressor, make_scalers

fom = get_fom()

parameter_space = config.parameter_space


# Use more training mus when generating data from ROM (cheap!)
if config.ML_NUM_ROM_TRAINING_MUS > config.MAX_NUM_ML_TRAINING_MUS:
    training_mus = parameter_space.sample_logarithmic_uniformly(config.ML_NUM_ROM_TRAINING_MUS)
    print(f'Using {len(training_mus)} ROM-generated training mus (config.ML_NUM_ROM_TRAINING_MUS)')
else:
    training_mus = config.training_mus + config.random_training_mus
    print(f'Using {len(training_mus)} FOM-based training mus')

# Subsample evaluation indices: every 10th training size, always including the last
n_train = len(training_mus)
eval_step = config.ML_EVAL_STEPS
eval_indices = list(range(eval_step - 1, n_train, eval_step))
if not eval_indices or eval_indices[-1] != n_train - 1:
    eval_indices.append(n_train - 1)
if config.ML_ONLY_FINAL:
    eval_indices = [eval_indices[-1]]


#### POD-DEIM ROM + POD BASIS ################################################

tic_reduction = time.perf_counter()
print('Building POD-DEIM ROM...')
rom_pod_deim, reductor, basis_svals = reduce_pod_deim()
RB = reductor.V
del reductor, basis_svals
print(f'POD basis size: {len(RB)}')

from pymor.algorithms.projection import project
output_op_red = project(fom.g, None, RB)
reduction_time = time.perf_counter() - tic_reduction

#### COLLECT TRAINING DATA ####################################################

tic_snapshots = time.perf_counter()
print('Collecting POD-DEIM training data...')
projected_training_snapshots = []
training_outputs = []
num_time_steps = None

# All training data from POD-DEIM ROM for consistency
for mu in training_mus:
    data = rom_pod_deim.compute(solution=True, output=True, mu=mu)
    projected_training_snapshots.append(data['solution'].to_numpy().T)
    training_outputs.append(data['output'])
    if num_time_steps is None:
        num_time_steps = len(data['solution'])
    del data

projected_training_snapshots = np.vstack(projected_training_snapshots)

training_outputs = np.array(training_outputs) if not isinstance(training_outputs[0], np.ndarray) else training_outputs
snapshot_time = time.perf_counter() - tic_snapshots

del rom_pod_deim

#### MAKE REDUCTOR ####################################################

def make_reductor(mus, snapshots, ml_method, ml_time_vectorized):
    input_scaler, output_scaler = make_scalers(ml_time_vectorized, ml_method)
    return DataDrivenReductor(mus, snapshots,
                              regressor=make_regressor(ml_method), target_quantity='solution',
                              T=fom.T, time_vectorized=ml_time_vectorized,
                              output_functional=output_op_red,
                              input_scaler=input_scaler, output_scaler=output_scaler)

#### RUN TEST LOOP ####################################################

BASE_PATH_PREFIX = "navier_stokes/ml/pod_deim_state_output_ml"
run_ml_loop(fom, RB, eval_indices, training_mus, make_reductor, projected_training_snapshots,
            num_time_steps, snapshot_time, reduction_time, BASE_PATH_PREFIX)
