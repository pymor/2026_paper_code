import numpy as np

import config
from fom import get_fom
from tools.setup_io import setup_io, savetxt_with_metadata

BASE_PATH, METADATA = setup_io('navier_stokes/solutions')

MUS = [0.001, 0.01, 0.1, 1.]
NUM_VALUES = 8


m = get_fom()

ts = np.arange(m.dt, m.T + m.dt/2, m.dt)

drag = [ts]
lift = [ts]
Us = []

for mu in MUS:
    data = m.compute(mu=mu, solution=True, output=True)
    U, output = data['solution'], data['output']
    ind = m.visualizer.indices_for_num_values(U, NUM_VALUES)
    Us.append(U[ind].copy())
    drag.append(output[0, :])
    lift.append(output[1, :])
    del data, U

drag = np.array(drag).T
lift = np.array(lift).T
savetxt_with_metadata(BASE_PATH / 'drag.dat', drag, METADATA, '%.4e', header='columns=mu, rows=time')
savetxt_with_metadata(BASE_PATH / 'lift.dat', lift, METADATA, '%.4e', header='columns=mu, rows=time')

for i in range(NUM_VALUES):
    for mu, U in zip(MUS, Us, strict=True):
        m.visualize(U[i], filename=str(BASE_PATH / f'sol_{mu:.4f}_{(ind[i]+1)*m.dt:.4f}'.replace('.', '_')))
