from pymor.algorithms.projection import project
from pymor.core.base import BasicObject
from pymor.bindings.scipy import ScipyQRLSTSQSolver
from pymor.operators.ei import EmpiricalInterpolatedOperator

from imex_model import IMEXModel


class PodDeimReductor(BasicObject):

    def __init__(self, fom, W, V, Z, I):
        assert isinstance(fom, IMEXModel)
        self.__auto_init(locals())

    def reduce(self):
        fom, W, V, Z, I = self.fom, self.W, self.V, self.Z, self.I

        f_e_tw  = EmpiricalInterpolatedOperator(fom.f_e, I, Z, triangular=False)

        E_hat      = project(fom.E,    W,    V)
        F_i_hat    = project(fom.F_i,  W,    V)
        f_e_tw_hat = project(f_e_tw,   W,    V)
        g_hat      = project(fom.g,    None, V)

        return IMEXModel(
            E_hat, F_i_hat, f_e_tw_hat, g_hat, T=fom.T, dt=fom.dt,
            solver=ScipyQRLSTSQSolver(check_finite=False)
        )

    def reconstruct(self, X_hat):
        return self.V.lincomb(X_hat.to_numpy())
