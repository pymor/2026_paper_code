import time
import numpy as np

from pymor.reductors.data_driven import DataDrivenReductor

import config
from fom import get_fom
from validation_loop import run_ml_loop
from ml_helpers import make_regressor, make_scalers

fom = get_fom()

parameter_space = config.parameter_space

training_mus = config.training_mus + config.random_training_mus
test_mus = config.test_mus

# Subsample evaluation indices
n_train = len(training_mus)
eval_step = 1
eval_indices = list(range(eval_step - 1, n_train, eval_step))
if eval_indices[-1] != n_train - 1:
    eval_indices.append(n_train - 1)
if config.ML_ONLY_FINAL:
    eval_indices = [eval_indices[-1]]
num_training_points = np.array([j + 1 for j in eval_indices])

#### OUTPUT COLLECTION #######################################################

tic_snapshots = time.perf_counter()
training_outputs = []
for mu in training_mus:
    data = fom.compute(output=True, mu=mu)
    training_outputs.append(data['output'])
    del data
snapshot_time = time.perf_counter() - tic_snapshots
training_outputs = np.array(training_outputs)
num_time_steps = training_outputs.shape[-1]
training_outputs = training_outputs.transpose(0, 2, 1).reshape(-1, 2)

#### MAKE REDUCTOR ####################################################

def make_reductor(mus, snapshots, ml_method, ml_time_vectorized):
    from sklearn.preprocessing import MinMaxScaler, FunctionTransformer
    from sklearn.pipeline import Pipeline
    input_scaler, output_scaler = make_scalers(ml_time_vectorized, ml_method)
    # For direct output prediction, NN needs log1p/expm1 (outputs can be slightly negative)
    # plus MinMax, instead of signed log (which is the default for NN in make_scalers)
    if config.ML_OUTPUT_SCALING and ml_method == 'nn':
        output_scaler = Pipeline([
            ('log1p', FunctionTransformer(np.log1p, np.expm1, check_inverse=False)),
            ('minmax', MinMaxScaler()),
        ])
    return DataDrivenReductor(mus, snapshots,
                              regressor=make_regressor(ml_method), target_quantity='output',
                              T=fom.T, time_vectorized=ml_time_vectorized,
                              input_scaler=input_scaler, output_scaler=output_scaler)

#### RUN TEST LOOP ####################################################

BASE_PATH_PREFIX = "navier_stokes/ml/fom_output_ml"
run_ml_loop(fom, None, eval_indices, training_mus, make_reductor, training_outputs,
            num_time_steps, snapshot_time, None, BASE_PATH_PREFIX, solution=False)
