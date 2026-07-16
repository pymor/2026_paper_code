import numpy as np
import scipy.sparse as sps


def msd_model(n, m=4, d=1, k=4):
    M = m * sps.eye_array(n, format='csc')
    D = d * sps.eye_array(n, format='csc')

    K = sps.diags_array(
        [-1, 2, -1],
        offsets=[-1, 0, 1],
        shape=(n, n),
        format='lil',
        dtype=np.float64,
    )
    K[0, 0] = 1
    K *= k
    K = K.tocsc()

    B = np.zeros((n, 2))
    B[0, 0] = 1
    B[1, 1] = 1

    Cp = np.zeros((2, n))
    Cv = B.T

    return M, D, K, B, Cp, Cv
