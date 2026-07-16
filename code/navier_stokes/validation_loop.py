import numpy as np
import time

import config
from tools.setup_io import format_mu, setup_io, savetxt_with_metadata


def precompute_test_data(fom, solution=True, RB=None):
    multi_RB = False
    if solution:
        assert RB is not None
        if isinstance(RB, list | tuple):
            multi_RB = True
            RBs = RB
        else:
            RBs = [RB]
        solution_data = [([], [], []) for _ in range(len(RBs))]
    list_test_output = []
    list_sim_time = []

    for mu in config.test_mus:
        data = fom.compute(solution=solution, output=True, sim_time=True, mu=mu)
        if solution:
            test_sol = data['solution']
            u_norm_sq = np.sum(test_sol.norm()**2)
            for i_RB, RB in enumerate(RBs):
                c_best = test_sol.inner(RB)
                proj_error_sq = max(0., u_norm_sq - np.sum(c_best**2))
                solution_data[i_RB][0].append(c_best)
                solution_data[i_RB][1].append(u_norm_sq)
                solution_data[i_RB][2].append(proj_error_sq)
            del test_sol
        list_test_output.append(data['output'])
        list_sim_time.append(data['sim_time'])
        del data
    list_test_output = np.array(list_test_output)
    list_sim_time = np.array(list_sim_time)

    if multi_RB:
        return [{'solution': sd, 'output': list_test_output, 'sim_times': list_sim_time}
                for sd in solution_data]
    else:
        return {'solution': solution_data[0] if solution else None,
                'output': list_test_output,
                'sim_times': list_sim_time}


def test_rom(rom, fom_data=None, fom=None, reductor=None, solution=True):
    fom_sim_times = []
    rom_sim_times = []
    u_rel_errs = []
    drag_rel_errs = []
    lift_rel_errs = []
    fom_max_drags = []
    rom_max_drags = []
    fom_max_lifts = []
    rom_max_lifts = []

    for i, mu in enumerate(config.test_mus):
        tic = time.perf_counter()
        rom_data = rom.compute(solution=solution, output=True, mu=mu)
        rom_sim_time = time.perf_counter() - tic
        if fom_data is not None:
            if solution:
                rom_coeffs = rom_data['solution']
                c_best = fom_data['solution'][0][i]
                u_norm_sq = fom_data['solution'][1][i]
                proj_error_sq = fom_data['solution'][2][i]
                coeff_error_sq = np.sum((c_best - rom_coeffs.to_numpy().T)**2)
                u_err = np.sqrt(proj_error_sq + coeff_error_sq)
                u_rel_err = u_err / np.sqrt(u_norm_sq)
            fom_output = fom_data['output'][i]
            fom_sim_time = fom_data['sim_times'][i]
        else:
            data = fom.compute(solution=solution, output=True, sim_time=True, mu=mu)
            if solution:
                u = data['solution']
                u_rom = reductor.reconstruct(rom_data['solution'])
                u_err = np.linalg.norm((u - u_rom).norm())
                u_norm = np.linalg.norm(u.norm())
                u_rel_err = u_err / u_norm
                del u, u_rom
            fom_output = data['output']
            fom_sim_time = data['sim_time']
            del data

        rom_output = rom_data['output']
        drag_err = np.linalg.norm(fom_output[0, :] - rom_output[0, :])
        lift_err = np.linalg.norm(fom_output[1, :] - rom_output[1, :])
        drag_rel_err = drag_err / np.linalg.norm(fom_output[0, :])
        lift_rel_err = lift_err / np.linalg.norm(fom_output[1, :])
        if solution:
            u_rel_errs.append(u_rel_err)
        drag_rel_errs.append(drag_rel_err)
        lift_rel_errs.append(lift_rel_err)
        fom_sim_times.append(fom_sim_time)
        rom_sim_times.append(rom_sim_time)
        fom_max_drags.append(np.max(fom_output[0, :]))
        rom_max_drags.append(np.max(rom_output[0, :]))
        fom_max_lifts.append(np.max(fom_output[1, :]))
        rom_max_lifts.append(np.max(rom_output[1, :]))

        if solution:
            print(f'{format_mu(mu)}: u     rel err = {u_rel_err:.3e}, u     abs err = {u_err:.3e},')
            print(f'         drag  rel err = {drag_rel_err:.3e}, drag  abs err = {drag_err:.3e},')
        else:
            print(f'{format_mu(mu)}: drag  rel err = {drag_rel_err:.3e}, drag  abs err = {drag_err:.3e},')
        print(f'         lift  rel err = {lift_rel_err:.3e}, lift  abs err = {lift_err:.3e},\n'
              f'         fom sim time  = {fom_sim_time:.3e}, rom sim time  = {rom_sim_time:.3e},\n'
              f'         speedup       = {fom_sim_time / rom_sim_time:.3e}\n')

    fom_sim_times = np.array(fom_sim_times)
    rom_sim_times = np.array(rom_sim_times)
    u_rel_errs = np.array(u_rel_errs)
    drag_rel_errs = np.array(drag_rel_errs)
    lift_rel_errs = np.array(lift_rel_errs)
    fom_max_drags = np.array(fom_max_drags)
    rom_max_drags = np.array(rom_max_drags)
    fom_max_lifts = np.array(fom_max_lifts)
    rom_max_lifts = np.array(rom_max_lifts)

    return {
        'mus': config.test_mus,
        'fom_sim_times': fom_sim_times,
        'rom_sim_times': rom_sim_times,
        'u_rel_errs': u_rel_errs,
        'drag_rel_errs': drag_rel_errs,
        'lift_rel_errs': lift_rel_errs,
        'fom_max_drags': fom_max_drags,
        'rom_max_drags': rom_max_drags,
        'fom_max_lifts': fom_max_lifts,
        'rom_max_lifts': rom_max_lifts,
        'max_drag_errs': fom_max_drags - rom_max_drags,
        'max_lift_errs': fom_max_lifts - rom_max_lifts,
    }


def save_test_results(BASE_PATH, METADATA, reduction_data, test_results, default_float_format='.2e'):
    mus_array = np.array([mu['mu'].item() for mu in config.test_mus])
    if len(test_results['u_rel_errs']) > 0:
        savetxt_with_metadata(BASE_PATH / 'rel_errs.dat',
                   np.vstack([mus_array, test_results['u_rel_errs'], test_results['drag_rel_errs'], test_results['lift_rel_errs']]).T, METADATA, '%.4e',
                   header='mu u drag lift')
    else:
        savetxt_with_metadata(BASE_PATH / 'rel_errs.dat',
                   np.vstack([mus_array, test_results['drag_rel_errs'], test_results['lift_rel_errs']]).T, METADATA, '%.4e',
                   header='mu drag lift')
    savetxt_with_metadata(BASE_PATH / 'max_drag.dat',
               np.vstack([mus_array, test_results['fom_max_drags'], test_results['rom_max_drags'], test_results['max_drag_errs']]).T, METADATA, '%.4e',
               header='mu fom rom err')
    savetxt_with_metadata(BASE_PATH / 'max_lift.dat',
               np.vstack([mus_array, test_results['fom_max_lifts'], test_results['rom_max_lifts'], test_results['max_lift_errs']]).T, METADATA, '%.4e',
               header='mu fom rom err')

    median_time_rom = np.median(test_results['rom_sim_times'])

    tex_data = {
        'MaxErrU':           np.max(test_results['u_rel_errs']) if len(test_results['u_rel_errs']) > 0 else '-',
        'MaxErrDrag':        np.max(test_results['drag_rel_errs']) if 'drag_rel_errs' in test_results else '-',
        'MaxErrLift':        np.max(test_results['lift_rel_errs']) if 'lift_rel_errs' in test_results else '-',
        'MedianTimeFOM':     round(np.median(test_results['fom_sim_times'])),
        'MedianTimeROM':     round(median_time_rom) if median_time_rom > 2 else median_time_rom,
        'MedianTimeSpeedup': round(np.median(test_results['fom_sim_times'] / test_results['rom_sim_times'])),
        'TimeReduction':     round(reduction_data['reduction_time']) if reduction_data['reduction_time'] else '-',
    }

    if reduction_data['method'] == 'pod_deim':
        tex_data |= {
            'DimRB':         reduction_data['dim_rb'],
            'NumEIDofs':     reduction_data['num_ei_dofs'],
        }

    if reduction_data['method'] in {'vkoga', 'nn', 'gpr'}:
        tex_data |= {
            'NumTraining':   reduction_data['num_training_mus'],
            'TimeTraining':  round(reduction_data['ml_training_time']),
            'TimeSnapshots':     round(reduction_data['snapshot_time']),
        }

    if reduction_data['method'] == 'vkoga':
        tex_data |= {
            'VKOGACenterFraction':     (reduction_data['final_fraction'], '.4f'),
            'VKOGANumCenters':         reduction_data['num_centers'],
            'VKOGANumTrainingSamples': reduction_data['n_samples'],
        }

    with open(BASE_PATH / 'results.tex', 'wt') as f:
        for k, v in tex_data.items():
            if isinstance(v, float):
                v = (v, default_float_format)
            if isinstance(v, tuple):
                assert len(v) == 2
                v = f'{v[0]:{v[1]}}'
            print(fr'\newcommand{{\{k}}}{{{v}}}', file=f)


def save_statistics(BASE_PATH, METADATA, eval_indices, test_solution_error_statistics, test_drag_error_statistics,
                    test_lift_error_statistics, mean_speedups):
    num_training_points = np.array([j + 1 for j in eval_indices])
    header_cols = ' '.join([f'n{n}' for n in num_training_points])
    if test_solution_error_statistics:
        savetxt_with_metadata(BASE_PATH / 'solution_error_statistics.dat',
                   np.array(test_solution_error_statistics).T, METADATA, '%.4e',
                   header=f'rows=test_mu columns=n_train: {header_cols}')

    if test_drag_error_statistics:
        savetxt_with_metadata(BASE_PATH / 'drag_error_statistics.dat',
                   np.array(test_drag_error_statistics).T, METADATA, '%.4e',
                   header=f'rows=test_mu columns=n_train: {header_cols}')

    if test_lift_error_statistics:
        savetxt_with_metadata(BASE_PATH / 'lift_error_statistics.dat',
                   np.array(test_lift_error_statistics).T, METADATA, '%.4e',
                   header=f'rows=test_mu columns=n_train: {header_cols}')

    if mean_speedups is not None:
        speedups_with_index = np.column_stack([num_training_points, mean_speedups])
        savetxt_with_metadata(BASE_PATH / 'mean_output_speedups.dat', speedups_with_index, METADATA, '%.4e',
                   header='n_train speedup')


def run_ml_loop(fom, RB, eval_indices, training_mus, make_reductor, training_data,
                num_time_steps, snapshot_time, reduction_time, BASE_PATH_PREFIX,
                solution=True):
    test_data_fom = precompute_test_data(fom, solution=solution, RB=RB)

    for ML_METHOD, ML_TIME_VECTORIZED in config.ML_METHODS:
        print(f'\n===== Running method: {ML_METHOD} =====')
        BASE_PATH, METADATA = setup_io(f'{BASE_PATH_PREFIX}_{ML_METHOD}')

        test_solution_error_statistics = []
        test_drag_error_statistics = []
        test_lift_error_statistics = []
        rom_sim_times = []

        vkoga_centers_history = []
        # Subsample time steps for time_vectorized=False (NN) to reduce training data size
        time_subsample = config.ML_TIME_SUBSAMPLE if not ML_TIME_VECTORIZED else 1

        print('Building ROMs incrementally...')
        for j in eval_indices:
            print(f'  Training with {j+1}/{len(training_mus)} samples...')
            snapshots = training_data[:(j+1)*num_time_steps]
            if time_subsample > 1:
                n_mus = j + 1
                indices = np.concatenate([np.arange(i * num_time_steps, (i + 1) * num_time_steps, time_subsample)
                                          for i in range(n_mus)])
                snapshots = snapshots[indices]
            reductor = make_reductor(training_mus[:j+1], snapshots,
                                     ML_METHOD, ML_TIME_VECTORIZED)
            tic = time.perf_counter()
            rom = reductor.reduce()
            ml_training_time = time.perf_counter() - tic
            # Restore full time grid for evaluation (ROM was trained on subsampled data)
            if time_subsample > 1:
                rom = rom.with_(nt=num_time_steps)
            if ML_METHOD == 'vkoga':
                centers = reductor.regressor._surrogate._centers
                vkoga_centers_history.append((j+1, len(centers) if centers is not None else 0))

            test_results_rom = test_rom(rom, test_data_fom, solution=solution)

            if solution:
                test_solution_error_statistics.append(test_results_rom['u_rel_errs'])
            test_drag_error_statistics.append(test_results_rom['drag_rel_errs'])
            test_lift_error_statistics.append(test_results_rom['lift_rel_errs'])
            rom_sim_times.append(test_results_rom['rom_sim_times'])

        mean_speedups = np.mean(test_data_fom['sim_times']) / np.mean(np.array(rom_sim_times), axis=-1)

        reduction_data = {
            'method': ML_METHOD,
            'num_training_mus': len(training_mus),
            'snapshot_time': snapshot_time,
            'reduction_time': reduction_time,
            'ml_training_time': ml_training_time,
        }

        if ML_METHOD == 'vkoga':
            surrogate = reductor.regressor._surrogate
            num_centers = len(surrogate._centers) if surrogate._centers is not None else 0
            n_samples = reductor.regressor._surrogate.N
            reduction_data |= {
                'num_centers': num_centers,
                'n_samples': reductor.regressor._surrogate.N,
                'final_fraction': num_centers / n_samples,
            }

            if surrogate._centers is not None:
                np.savetxt(BASE_PATH / 'vkoga_centers.dat', surrogate._centers, '%.6e',
                           header='selected centers (scaled input space)')
                np.savetxt(BASE_PATH / 'vkoga_centers_idx.dat', surrogate._centers_idx, '%d',
                           header='indices into training data')

            # Save greedy criterion values
            greedy_result = reductor.regressor._weak_greedy_result
            if greedy_result is not None and 'max_errs' in greedy_result:
                criterion_values = np.array(greedy_result['max_errs'])
                np.savetxt(BASE_PATH / 'vkoga_greedy_criterion.dat',
                           np.column_stack([np.arange(1, len(criterion_values) + 1), criterion_values]),
                           '%.6e', header='iteration criterion_value')

            vkoga_centers_history = np.array(vkoga_centers_history)
            np.savetxt(BASE_PATH / 'vkoga_centers_history.dat', vkoga_centers_history, '%d',
                       header='n_train n_centers')

        save_test_results(BASE_PATH, METADATA, reduction_data, test_results_rom)
        save_statistics(BASE_PATH, METADATA, eval_indices, test_solution_error_statistics,
                        test_drag_error_statistics, test_lift_error_statistics, mean_speedups)

        print('Done! Results saved to', BASE_PATH)
