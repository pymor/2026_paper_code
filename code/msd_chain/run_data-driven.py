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
from pymor.algorithms.timestepping import ImplicitEulerTimeStepper
from pymor.core.logger import set_log_levels
from pymor.models.iosys import LTIModel, SecondOrderModel
from pymor.reductors.aaa import PAAAReductor
from pymor.reductors.era import ERAReductor
from pymor.reductors.loewner import LoewnerReductor
from tools.setup_io import savetxt_with_metadata, setup_io

import config
from models import msd_model

BASE_PATH, METADATA = setup_io('msd_chain/data-driven')

# %%
set_log_levels({'pymor.algorithms.gram_schmidt.gram_schmidt': 'ERROR'})

# %%
n = 100
M, D, K, B, Cp, Cv = msd_model(n)

# %% [markdown]
# # Second-order model

# %%
som = SecondOrderModel.from_matrices(M, D, K, B, Cp, Cv)

# %%
w = np.logspace(-5, 3, 500)
_ = som.transfer_function.mag_plot(w)
plt.grid()

# %%
lti = som.to_lti()

# %%
hsv = lti.hsv()

# %%
fig, ax = plt.subplots()
ax.semilogy(hsv / hsv[0], '.-')
ax.set_title(r'$\sigma_i / \sigma_1$')
ax.grid()

# %% [markdown]
# # Data-driven methods

# %% [markdown]
# ## Loewner

# %%
s = np.logspace(-5, 3, 50)
loewner = LoewnerReductor(s * 1j, som.transfer_function)

# %%
rom_loewner = loewner.reduce(r=20)

# %%
rom_loewner

# %%
rom_loewner.poles().real.max()

# %%
som.transfer_function.mag_plot(w)
rom_loewner.transfer_function.mag_plot(w, linestyle='dashed')
plt.grid()

# %%
(som - rom_loewner).transfer_function.mag_plot(w)
plt.grid()

# %%
errors_loewner = spla.norm(
    (som - rom_loewner).transfer_function.freq_resp(s),
    axis=(1, 2),
)

# %%
fig, ax = plt.subplots()
ax.loglog(s, errors_loewner, '.-')
ax.grid()

# %%
spla.norm((som - rom_loewner).transfer_function.freq_resp(s)) / spla.norm(som.transfer_function.freq_resp(s))

# %%
spla.norm(
    (som - rom_loewner).transfer_function.freq_resp(s),
    ord=2,
    axis=(1, 2),
).max() / spla.norm(
    som.transfer_function.freq_resp(s),
    ord=2,
    axis=(1, 2),
).max()

# %%
(som - rom_loewner).h2_norm() / som.h2_norm()

# %%
(som - rom_loewner).hinf_norm() / som.hinf_norm()

# %% [markdown]
# ## AAA

# %%
aaa = PAAAReductor(s * 1j, som.transfer_function)

# %%
rom_aaa = aaa.reduce(max_itpl=[20], tol=0)

# %%
som.transfer_function.mag_plot(w)
rom_aaa.mag_plot(w)
plt.grid()

# %%
(som.transfer_function - rom_aaa).mag_plot(w)
plt.grid()

# %%
rom_aaa_fr = np.stack([rom_aaa.eval_tf(wi * 1j).squeeze() for wi in s], axis=0)  # bug in PAAA

# %%
errors_aaa = spla.norm(
    som.transfer_function.freq_resp(s) - rom_aaa_fr,
    axis=(1, 2),
)

# %%
fig, ax = plt.subplots()
ax.loglog(s, errors_aaa, '.-')
ax.grid()

# %%
spla.norm(som.transfer_function.freq_resp(s) - rom_aaa_fr) / spla.norm(som.transfer_function.freq_resp(s))

# %%
spla.norm(
    som.transfer_function.freq_resp(s) - rom_aaa_fr,
    ord=2,
    axis=(1, 2),
).max() / spla.norm(
    som.transfer_function.freq_resp(s),
    ord=2,
    axis=(1, 2),
).max()

# %% [markdown]
# ## ERA

# %%
-1 / som.poles().real.max()

# %%
T = 100
nt = int(T * config.ERA_NT_FACTOR)
time = np.linspace(0, T, nt + 1)

# %%
m = som.to_lti()

# %%
m = m.with_(T=T, time_stepper=ImplicitEulerTimeStepper(nt))

# %%
imp = m.impulse_resp()

# %%
fig, ax = plt.subplots()
ax.plot(time, imp[0, :, 0], label='$h_{11}$')
ax.plot(time, imp[1, :, 0], label='$h_{21}$')
ax.plot(time, imp[0, :, 1], '--', label='$h_{12}$')
ax.plot(time, imp[1, :, 1], label='$h_{22}$')
ax.legend()
ax.grid()

# %%
step = (nt + 1) // 2000

# %%
era = ERAReductor(np.permute_dims(imp[:, ::step, :] * time[step], (1, 0, 2)), time[step])

# %%
rom_era = era.reduce(20)

# %% [markdown]
# $h(t) = C e^{t A} B$

# %%
A, B, C, D, E = rom_era.to_matrices()

# %%
D is None

# %%
E is None

# %%
dt = time[step]

# %%
dt

# %%
Ac = spla.logm(A) / dt
rom_era_cont = LTIModel.from_matrices(Ac, B/dt, C)

# %%
som.transfer_function.mag_plot(w)
rom_era_cont.transfer_function.mag_plot(w)
plt.grid()

# %%
(som - rom_era_cont).transfer_function.mag_plot(w)
plt.grid()

# %% [markdown]
# ## Comparison

# %%
(som - rom_loewner).transfer_function.mag_plot(w, label='Loewner')
(som.transfer_function - rom_aaa).mag_plot(w, label='AAA')
(som - rom_era_cont).transfer_function.mag_plot(w, label='ERA')
plt.legend()
plt.grid()

# %%
fr_err_loewner = (som - rom_loewner).transfer_function.freq_resp(w)
mag_err_loewner = spla.norm(fr_err_loewner, axis=(1, 2))
fr_err_aaa = (som.transfer_function - rom_aaa).freq_resp(w)
mag_err_aaa = spla.norm(fr_err_aaa, axis=(1, 2))
fr_err_era = (som - rom_era_cont).transfer_function.freq_resp(w)
mag_err_era = spla.norm(fr_err_era, axis=(1, 2))
savetxt_with_metadata(
    BASE_PATH / 'err.dat',
    np.column_stack((w, mag_err_loewner, mag_err_aaa, mag_err_era)),
    METADATA,
    fmt='%.5e',
    header='w loe aaa era',
    comments='',
)

# %% [markdown]
# ## Data amount

# %%
N_list = np.arange(20, 501, config.DATA_AMOUNT_STEP)

# %%
errors_hinf_loewner = []
errors_h2_loewner = []
for N in N_list:
    s_ = np.logspace(-5, 3, N)
    loewner_ = LoewnerReductor(s_ * 1j, som.transfer_function)
    rom_ = loewner_.reduce(r=20)
    try:
        errors_hinf_loewner.append((som - rom_).hinf_norm() / som.hinf_norm())
        errors_h2_loewner.append((som - rom_).h2_norm() / som.h2_norm())
    except:
        errors_hinf_loewner.append(np.nan)
        errors_h2_loewner.append(np.nan)

# %%
fig, ax = plt.subplots()
ax.semilogy(N_list, errors_hinf_loewner, label=r'$\mathcal{H}_\infty$')
ax.semilogy(N_list, errors_h2_loewner, label=r'$\mathcal{H}_2$')
ax.legend()
ax.grid()

# %%
savetxt_with_metadata(
    BASE_PATH / 'loewner_data_amount.dat',
    np.column_stack((N_list, errors_hinf_loewner, errors_h2_loewner)),
    METADATA,
    fmt='%.5e',
    header='n hinf htwo',
    comments='',
)
