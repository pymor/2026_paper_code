# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as spla
from pymor.algorithms.pod import pod
from pymor.core.logger import set_log_levels
from pymor.models.iosys import SecondOrderModel
from pymor.models.transfer_function import TransferFunction
from pymor.operators.block import BlockDiagonalOperator
from pymor.operators.constructions import IdentityOperator
from pymor.operators.numpy import NumpyMatrixOperator
from pymor.parameters.functionals import ProjectionParameterFunctional
from pymor.reductors.aaa import PAAAReductor
from pymor.reductors.basic import LTIPGReductor
from pymor.reductors.bt import BTReductor
from pymor.reductors.h2 import IRKAReductor
from pymor.vectorarrays.constructions import cat_arrays
from tools.setup_io import savetxt_with_metadata, setup_io

import config
from models import msd_model

BASE_PATH, METADATA = setup_io('msd_chain/parametric')

# %%
set_log_levels({'pymor.algorithms.gram_schmidt.gram_schmidt': 'ERROR'})

# %%
n = 100
M, D, K, B, Cp, Cv = msd_model(n)

# %% [markdown]
# # Parametric second-order model

# %%
Mop = NumpyMatrixOperator(M)
Dop = NumpyMatrixOperator(D)
Kop = NumpyMatrixOperator(K)
Bop = NumpyMatrixOperator(B)
Cpop = NumpyMatrixOperator(Cp)
Cvop = NumpyMatrixOperator(Cv)
som = SecondOrderModel(
    Mop,
    ProjectionParameterFunctional('d') * Dop,
    Kop,
    Bop,
    Cpop,
    Cvop,
)

# %%
w = np.logspace(-5, 3, 500)
ds = (0.5, 1, 10)
fig, ax = plt.subplots()
for d in ds:
    som.transfer_function.mag_plot(w, mu=d, ax=ax, label=f'$d = {d}$')
ax.legend()
ax.grid()

# %%
lti = som.to_lti()

# %%
fig, ax = plt.subplots()
for d in ds:
    hsv = lti.hsv(mu=d)
    ax.semilogy(hsv, '.-', label=f'$d = {d}$')
ax.set_title(r'$\sigma_i$')
ax.legend()
ax.grid()

# %%
p = np.geomspace(0.5, 10, config.PARAM_GRID)

# %%
fom_mag = np.array([[spla.norm(som.transfer_function.eval_tf(wi * 1j, mu=pi)) for wi in w] for pi in p])

# %%
fig, ax = plt.subplots()
out = ax.pcolormesh(w, p, fom_mag, norm='log', shading='gouraud')
ax.set(
    xscale='log',
    yscale='log',
    xlabel=r'Frequency $\omega$',
    ylabel='Damping $d$',
    title='FOM magnitude',
)
_ = fig.colorbar(out)

# %% [markdown]
# # Balanced truncation

# %%
Vs_bt = []
for d in np.geomspace(0.5, 10, 10):
    bt = BTReductor(som.to_lti(), mu=d)
    rom = bt.reduce(30)
    Vs_bt.append(bt.V)
Vs_bt = cat_arrays(Vs_bt)

# %%
len(Vs_bt)

# %%
V_bt_pod, sV_bt_pod = pod(Vs_bt, method='qr_svd')

# %%
fig, ax = plt.subplots()
ax.semilogy(sV_bt_pod, '.-')
ax.grid()

# %%
K_I = BlockDiagonalOperator([som.K, IdentityOperator(som.M.source)])

# %%
r_bt = 80

# %%
V_bt = V_bt_pod[:r_bt]
ltipg = LTIPGReductor(som.to_lti(), K_I.apply(V_bt), V_bt)
rom_bt = ltipg.reduce()

# %%
rom_bt

# %%
error_bt = som - rom_bt

# %%
fig, ax = plt.subplots()
for d in ds:
    error_bt.transfer_function.mag_plot(w, mu=d, ax=ax, label=f'$d = {d}$')
ax.legend()
ax.grid()

# %%
p_err = np.geomspace(0.5, 10, 10)
err_bt_hinf = []
err_bt_h2 = []
for pi in p_err:
    err_bt_hinf.append(error_bt.hinf_norm(mu=pi))
    err_bt_h2.append(error_bt.h2_norm(mu=pi))

# %%
fig, ax = plt.subplots()
ax.semilogy(p_err, err_bt_hinf)
ax.grid()

# %%
fig, ax = plt.subplots()
ax.semilogy(p_err, err_bt_h2)
ax.grid()

# %%
err_bt_mag = np.array([[spla.norm(error_bt.transfer_function.eval_tf(wi * 1j, mu=pi)) for wi in w] for pi in p])

# %%
fig, ax = plt.subplots()
out = ax.pcolormesh(w, p, err_bt_mag, norm='log', shading='gouraud')
ax.set(
    xscale='log',
    yscale='log',
    xlabel=r'Frequency $\omega$',
    ylabel='Damping $d$',
    title='Error magnitude',
)
_ = fig.colorbar(out)

# %%
max(rom_bt.poles(mu=d).real.max() for d in np.geomspace(0.5, 10, 100))

# %% [markdown]
# # IRKA

# %%
Vs_irka = []
for d in np.geomspace(0.5, 10, 10):
    irka = IRKAReductor(som.to_lti(), mu=d)
    rom = irka.reduce(30)
    Vs_irka.append(irka.V)
Vs_irka = cat_arrays(Vs_irka)

# %%
len(Vs_irka)

# %%
V_irka_pod, sV_irka_pod = pod(Vs_irka, method='qr_svd')

# %%
fig, ax = plt.subplots()
ax.semilogy(sV_irka_pod, '.-')
ax.grid()

# %%
r_irka = 70

# %%
V_irka = V_irka_pod[:r_irka]
ltipg_irka = LTIPGReductor(som.to_lti(), K_I.apply(V_irka), V_irka)
rom_irka = ltipg_irka.reduce()

# %%
rom_irka

# %%
error_irka = som - rom_irka

# %%
fig, ax = plt.subplots()
for d in ds:
    error_irka.transfer_function.mag_plot(w, mu=d, ax=ax, label=f'$d = {d}$')
ax.legend()
ax.grid()

# %%
err_irka_hinf = []
err_irka_h2 = []
for pi in p_err:
    err_irka_hinf.append(error_irka.hinf_norm(mu=pi))
    err_irka_h2.append(error_irka.h2_norm(mu=pi))

# %%
fig, ax = plt.subplots()
ax.semilogy(p_err, err_irka_hinf)
ax.grid()

# %%
fig, ax = plt.subplots()
ax.semilogy(p_err, err_irka_h2)
ax.grid()

# %%
err_irka_mag = np.array([[spla.norm(error_irka.transfer_function.eval_tf(wi * 1j, mu=pi)) for wi in w] for pi in p])

# %%
fig, ax = plt.subplots()
out = ax.pcolormesh(w, p, err_irka_mag, norm='log', shading='gouraud')
ax.set(
    xscale='log',
    yscale='log',
    xlabel=r'Frequency $\omega$',
    ylabel='Damping $d$',
    title='Error magnitude',
)
_ = fig.colorbar(out)

# %%
max(rom_irka.poles(mu=d).real.max() for d in np.geomspace(0.5, 10, 100))

# %% [markdown]
# # p-AAA

# %%
paaa = PAAAReductor(
    [np.logspace(-5, 3, 100) * 1j, np.geomspace(0.5, 10, 100)],
    som.transfer_function,
)

# %%
rom_paaa = paaa.reduce()

# %%
rom_paaa

# %%
rom_tf = TransferFunction(
    2,
    2,
    lambda s, mu=None: rom_paaa.eval_tf(s, mu=mu).reshape(2, 2),  # bug in PAAA
    parameters={'d': 1},
)

# %%
fig, ax = plt.subplots()
for d in ds:
    rom_tf.mag_plot(w, mu=d, ax=ax, label=f'$d = {d}$')
ax.legend()
ax.grid()

# %%
error_paaa = som - rom_tf

# %%
fig, ax = plt.subplots()
for d in ds:
    error_paaa.mag_plot(w, mu=d, ax=ax, label=f'$d = {d}$')
ax.legend()
ax.grid()

# %%
err_paaa_mag = np.array([[spla.norm(error_paaa.eval_tf(wi * 1j, mu=pi)) for wi in w] for pi in p])

# %%
fig, ax = plt.subplots()
out = ax.pcolormesh(w, p, err_paaa_mag, norm='log', shading='gouraud')
ax.set(
    xscale='log',
    yscale='log',
    xlabel=r'Frequency $\omega$',
    ylabel='Damping $d$',
    title='Error magnitude',
)
_ = fig.colorbar(out)

# %% [markdown]
# # Figures

# %%
mag_max = max(fom_mag.max(), err_bt_mag.max(), err_irka_mag.max(), err_paaa_mag.max())
mag_min = 1e-12

# %%
savetxt_with_metadata(
    BASE_PATH / 'mag_min_max.dat',
    np.array([[mag_min, mag_max]]),
    METADATA,
    fmt='%.5e',
    header='min max',
    comments='',
)

# %%
fig, ax = plt.subplots()
ax.pcolormesh(w, p, fom_mag, norm='log', shading='gouraud', vmin=mag_min, vmax=mag_max)
ax.set(xscale='log', yscale='log')
ax.set_axis_off()
fig.savefig(BASE_PATH / 'fom_mag.png', dpi=150, bbox_inches='tight', pad_inches=0)

# %%
fig, ax = plt.subplots()
ax.pcolormesh(w, p, err_bt_mag, norm='log', shading='gouraud', vmin=mag_min, vmax=mag_max)
ax.set(xscale='log', yscale='log')
ax.set_axis_off()
fig.savefig(BASE_PATH / 'err_bt_mag.png', dpi=150, bbox_inches='tight', pad_inches=0)

# %%
fig, ax = plt.subplots()
ax.pcolormesh(w, p, err_irka_mag, norm='log', shading='gouraud', vmin=mag_min, vmax=mag_max)
ax.set(xscale='log', yscale='log')
ax.set_axis_off()
fig.savefig(BASE_PATH / 'err_irka_mag.png', dpi=150, bbox_inches='tight', pad_inches=0)

# %%
fig, ax = plt.subplots()
ax.pcolormesh(w, p, err_paaa_mag, norm='log', shading='gouraud', vmin=mag_min, vmax=mag_max)
ax.set(xscale='log', yscale='log')
ax.set_axis_off()
fig.savefig(BASE_PATH / 'err_paaa_mag.png', dpi=150, bbox_inches='tight', pad_inches=0)
