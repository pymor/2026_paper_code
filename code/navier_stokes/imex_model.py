from time import perf_counter

from tqdm.autonotebook import tqdm
import numpy as np

from pymor.models.interface import Model


class IMEXModel(Model):

    computable_quantities = {'solution', 'output', 'sim_time'}

    def __init__(self, E, F_i, f_e, g, T, dt, solver=None, visualizer=None):
        super().__init__(visualizer=visualizer)
        self.__auto_init(locals())
        self.solution_space = E.source
        self.parameters_internal = {'t': 1}
        self.dim_output = g.range.dim

    def _compute(self, quantities, data, mu=None):
        tic = perf_counter()
        dt = self.dt
        num_steps = int(self.T / dt)

        if 'solution' in quantities:
            X = self.solution_space.empty(reserve=num_steps)
        if 'output' in quantities:
            Y = np.zeros((self.dim_output, num_steps))

        g = self.g.assemble(mu)
        LHS = (self.E - dt * self.F_i).with_(solver=self.solver).assemble(mu)
        RHS = self.E + dt * self.f_e

        x = self.solution_space.zeros()
        for i, t in enumerate(tqdm(np.arange(num_steps) * dt)):
            r = RHS.apply(x, mu=mu.at_time(t))
            x = LHS.apply_inverse(r)
            if 'solution' in quantities:
                X.append(x)
            if 'output' in quantities:
                Y[:, i] = g.apply(x).to_numpy().ravel()

        toc = perf_counter()

        if 'solution' in quantities:
            data['solution'] = X
        if 'output' in quantities:
            data['output'] = Y
        data['sim_time'] = toc - tic
