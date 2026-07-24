from pprint import pformat
from time import perf_counter

import numpy as np

import config
from fom import get_fom
from validation_loop import precompute_test_data, test_rom, save_test_results
from tools.setup_io import format_mu, setup_io, savetxt_with_metadata
from pod_deim import reduce_pod_deim

NUM_TRAINING_MUS = range(2, config.MAX_NUM_PODDEIM_TRAINING_MUS, config.NUM_PODDEIM_TRAINING_MUS_STEP)

BASE_PATH, METADATA = setup_io('navier_stokes/pod_deim')

print(f"""
***** CONFIG ************************************************************************
{config.T=}, {config.DT=}, {config.REFINE=},
{config.POD_TOL=}, {config.HAPOD_SLICES=},
{config.PARAMETER_RANGE=}, {config.NUM_TEST_MUS=},

Test parameters:
{pformat([format_mu(mu) for mu in config.test_mus], compact=True)}
*************************************************************************************
""")

fom = get_fom()

roms, reduction_times, svals, Vs, dim_rb, num_ei_dofs = [], [], [], [], [], []

for num_training_mus in NUM_TRAINING_MUS:
    training_mus = config.parameter_space.sample_logarithmic_uniformly(num_training_mus)
    print(f"""
***** REDUCING **********************************************************************
{num_training_mus=}
Training parameters:
{pformat([format_mu(mu) for mu in training_mus], compact=True)}
*************************************************************************************
    """.strip())

    tic = perf_counter()
    rom, reductor, V_svals = reduce_pod_deim(training_mus=training_mus, print_summary=True)
    roms.append(rom)
    reduction_times.append(perf_counter() - tic)
    svals.append(V_svals)
    Vs.append(reductor.V)
    dim_rb.append(len(reductor.V))
    num_ei_dofs.append(len(reductor.I))

fom_data = precompute_test_data(fom, RB=Vs)
del Vs
print()

for i, num_training_mus in enumerate(NUM_TRAINING_MUS):
    print(f"""
***** TESTING ***********************************************************************
{num_training_mus=}
*************************************************************************************
    """.strip())
    PATH = BASE_PATH / f'ntrain_{num_training_mus}_tol_{config.POD_TOL:.1e}'
    PATH.mkdir(exist_ok=True)
    test_results = test_rom(roms[i], fom_data[i])

    savetxt_with_metadata(PATH / 'svals.dat', svals[i], METADATA, '%.4e')
    reduction_data = {
        'method':         'pod_deim',
        'reduction_time': reduction_times[i],
        'dim_rb':         dim_rb[i],
        'num_ei_dofs':    num_ei_dofs[i],
    }
    save_test_results(PATH, METADATA, reduction_data, test_results)
