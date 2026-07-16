from math import ceil

from scipy.linalg import svd
from pymor.algorithms.ei import qdeim
from pymor.algorithms.image import estimate_image_hierarchical
from pymor.algorithms.hapod import Node, hapod, std_local_eps
from pymor.core.defaults import set_defaults

import config
from fom import get_fom
from reductor import PodDeimReductor


def compute_pod_basis(training_mus=config.training_mus, tol=config.POD_TOL, hapod_slices=config.HAPOD_SLICES):
    """Compute POD basis."""
    fom = get_fom()

    #### SNAPSHOT COLLECTION AND BAIS GENERATION ###################################

    #  HAPOD tree
    #  ----------
    #
    #  root                                         ρ
    #                                 ............./|\.............
    #  training param                μ_0           μ_1           μ_2          ...
    #                               / | \         / | \         / | \
    #  slice of solution array     0  1  2 ...   0  1  2 ...   0  1  2 ...
    #
    #

    set_defaults({'pymor.algorithms.pod.pod.method': 'qr_svd'})

    tree = Node()
    for i_mu in range(len(training_mus)):
        node = tree.add_child(i_mu)
        for i_slice in range(hapod_slices):
            node.add_child(tag=(i_mu, i_slice), after=(i_mu-1,) if i_mu else None)

    last_i_mu, last_U = -1, None
    def get_hapod_slice(node):
        nonlocal last_i_mu, last_U
        i_mu, i_slice = node.tag
        if i_mu != last_i_mu:
            mu = training_mus[i_mu]
            last_U = fom.solve(mu=mu)
            last_i_mu = i_mu
        chunk_size = ceil(len(last_U) / hapod_slices)
        return last_U[i_slice * chunk_size : (i_slice+1) * chunk_size]

    V, V_svals, _ = hapod(tree, get_hapod_slice, std_local_eps(tree, tol, 0.1))
    return V, V_svals

def compute_range_basis(V):
    fom = get_fom()
    W, _ = estimate_image_hierarchical([fom.E, fom.F_i], [], V)
    return W

def compute_ei_dofs(W):
    return qdeim(W, pod=False)[0]

def reduce_pod_deim(training_mus=config.training_mus, pod_tol=config.POD_TOL, hapod_slices=config.HAPOD_SLICES,
                    print_summary=True):
    fom = get_fom()
    V, V_svals = compute_pod_basis(training_mus=training_mus, tol=pod_tol, hapod_slices=hapod_slices)
    W          = compute_range_basis(V)
    I          = compute_ei_dofs(W)

    reductor = PodDeimReductor(fom, W, V, W, I)
    rom = reductor.reduce()

    if print_summary:
        print('')
        print('***** POD-DEIM REDUCTION SUMMARY ***********************************************')
        print('')
        print(f'{fom.solution_space.dim=}')
        print(f'{len(V)=}, {len(W)=}, {len(I)=}')
        print('')
        print('Singular values of interpolation matrix:')
        print(svd(W.dofs(I), compute_uv=False))
        print('')
        print('********************************************************************************')
        print('')

    return rom, reductor, V_svals
