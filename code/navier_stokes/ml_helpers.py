import numpy as np

from pymor.algorithms.ml.vkoga import GaussianKernel, VKOGARegressor

import config

from sklearn.preprocessing import MinMaxScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer


def make_regressor(ml_method):
    if ml_method == 'vkoga':
        kernel = GaussianKernel(length_scale=0.3)
        max_centers = 200
        return VKOGARegressor(kernel=kernel, criterion='fp', max_centers=max_centers, tol=1e-6, reg=1e-12)
    elif ml_method == 'nn':
        import torch
        from pymor.algorithms.ml.nn import FullyConnectedNN, NeuralNetworkRegressor
        hidden_layers = [128, 128, 128]
        patience = 250
        epochs = config.ML_NN_EPOCHS
        return NeuralNetworkRegressor(
            FullyConnectedNN(hidden_layers=hidden_layers),
            validation_ratio=0.1,
            optimizer=torch.optim.Adam, learning_rate=1e-3,
            batch_size=2048, epochs=epochs, restarts=0,
            es_scheduler_params={'patience': patience, 'delta': 0.},
            lr_scheduler_config={
                'scheduler': torch.optim.lr_scheduler.CosineAnnealingLR,
                'interval': 'epoch',
                'params': {'T_max': epochs},
            })
    elif ml_method == 'gpr':
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF
        kernel = RBF(length_scale=0.3)
        return GaussianProcessRegressor(kernel=kernel, optimizer=None, alpha=1e-12)
    else:
        raise NotImplementedError()


def _signed_log(X):
    X = np.asarray(X)
    return np.sign(X) * np.log1p(np.abs(X))


def _signed_exp(Y):
    Y = np.asarray(Y)
    return np.sign(Y) * np.expm1(np.abs(Y))


def make_scalers(ml_time_vectorized, ml_method=None):
    input_scaler = None
    output_scaler = None
    if config.ML_INPUT_SCALING:
        if ml_time_vectorized:
            input_scaler = Pipeline([
                ('log', FunctionTransformer(np.log, np.exp, check_inverse=False)),
                ('minmax', MinMaxScaler()),
            ])
        else:
            input_scaler = ColumnTransformer([
                ('mu', Pipeline([
                    ('log', FunctionTransformer(lambda X: np.log(np.asarray(X, dtype=float)),
                                                lambda X: np.exp(np.asarray(X, dtype=float)),
                                                check_inverse=False)),
                    ('minmax', MinMaxScaler()),
                ]), [0]),
                ('t', MinMaxScaler(), [1]),
            ])
    if config.ML_OUTPUT_SCALING:
        if ml_method == 'nn':
            output_scaler = FunctionTransformer(_signed_log, _signed_exp, check_inverse=False)
        else:
            output_scaler = MinMaxScaler()
    return input_scaler, output_scaler
