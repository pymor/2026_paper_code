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
import scipy.sparse as sps
from pymor.core.logger import set_log_levels
from pymor.models.iosys import PHLTIModel, SecondOrderModel
from pymor.reductors.bt import BTReductor
from pymor.reductors.h2 import IRKAReductor
from pymor.reductors.ph.ph_irka import PHIRKAReductor
from pymor.reductors.sobt import SOBTpReductor
from tools.setup_io import savetxt_with_metadata, setup_io

import config
from models import msd_model

BASE_PATH, METADATA = setup_io('msd_chain/model-based')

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
fr = som.transfer_function.freq_resp(w)
mag = spla.norm(fr, axis=(1, 2))
savetxt_with_metadata(
    BASE_PATH / 'mag.dat',
    np.column_stack((w, mag)),
    METADATA,
    fmt='%.5e',
    header='w m',
    comments='',
)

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
# # Port-Hamiltonian model

# %%
J = sps.block_array([[None, K], [-K, None]], format='csc')
R = sps.block_diag([sps.csc_matrix((n, n)), D], format='csc')
G = np.vstack((np.zeros((n, 2)), B))
E = sps.block_diag([K, M], format='csc')

# %%
phlti = PHLTIModel.from_matrices(J, R, G, E=E)

# %%
_ = phlti.transfer_function.mag_plot(w)
plt.grid()

# %%
hsv_ph = phlti.hsv()

# %%
fig, ax = plt.subplots()
ax.semilogy(hsv, '.-')
ax.semilogy(hsv_ph, '.-')
ax.set_title(r'$\sigma_i$')
ax.grid()

# %% [markdown]
# # Model order reduction

# %%
r = 20

# %% [markdown]
# ## Balanced truncation

# %%
bt = BTReductor(som.to_lti())

# %%
rom_bt = bt.reduce(r)

# %%
rom_bt

# %%
rom_bt.poles().real.max()

# %%
fig, ax = plt.subplots()
p = rom_bt.poles()
ax.plot(p.real, p.imag, '.')
ax.grid()

# %%
err_bt = som - rom_bt

# %%
fig, ax = plt.subplots()
som.transfer_function.mag_plot(w, ax=ax, label='FOM')
rom_bt.transfer_function.mag_plot(w, ax=ax, label='BT', linestyle='--')
ax.legend()
ax.grid()

# %%
fig, ax = plt.subplots()
err_bt.transfer_function.mag_plot(w, ax=ax, label='SOBTp error')
ax.legend()
ax.grid()

# %%
err_bt.h2_norm() / som.h2_norm()

# %%
err_bt.hinf_norm() / som.hinf_norm()

# %% [markdown]
# ## IRKA

# %%
irka = IRKAReductor(phlti)

# %%
rom_irka = irka.reduce(r)

# %%
rom_irka

# %%
rom_irka.poles().real.max()

# %%
fig, ax = plt.subplots()
p = rom_irka.poles()
ax.plot(p.real, p.imag, '.')
ax.grid()

# %%
err_irka = phlti - rom_irka

# %%
fig, ax = plt.subplots()
phlti.transfer_function.mag_plot(w, ax=ax, label='FOM')
rom_irka.transfer_function.mag_plot(w, ax=ax, label='PH-IRKA', linestyle='--')
ax.legend()
ax.grid()

# %%
fig, ax = plt.subplots()
err_irka.transfer_function.mag_plot(w, ax=ax, label='PH-IRKA error')
ax.legend()
ax.grid()

# %%
err_irka.h2_norm() / phlti.h2_norm()

# %%
err_irka.hinf_norm() / phlti.hinf_norm()

# %% [markdown]
# ## Second-order balanced truncation

# %%
sobtp = SOBTpReductor(som)

# %%
rom_sobtp = sobtp.reduce(r // 2)

# %%
rom_sobtp

# %%
rom_sobtp.poles().real.max()

# %%
fig, ax = plt.subplots()
p = rom_sobtp.poles()
ax.plot(p.real, p.imag, '.')
ax.grid()

# %%
err_sobtp = som - rom_sobtp

# %%
fig, ax = plt.subplots()
som.transfer_function.mag_plot(w, ax=ax, label='FOM')
rom_sobtp.transfer_function.mag_plot(w, ax=ax, label='SOBTp', linestyle='--')
ax.legend()
ax.grid()

# %%
fig, ax = plt.subplots()
err_sobtp.transfer_function.mag_plot(w, ax=ax, label='SOBTp error')
ax.legend()
ax.grid()

# %%
err_sobtp.h2_norm() / som.h2_norm()

# %%
err_sobtp.hinf_norm() / som.hinf_norm()

# %% [markdown]
# ## PH-IRKA

# %%
phirka = PHIRKAReductor(phlti)

# %%
rom_phirka = phirka.reduce(r)

# %%
rom_phirka

# %%
rom_phirka.poles().real.max()

# %%
fig, ax = plt.subplots()
p = rom_phirka.poles()
ax.plot(p.real, p.imag, '.')
ax.grid()

# %%
err_phirka = phlti - rom_phirka

# %%
fig, ax = plt.subplots()
phlti.transfer_function.mag_plot(w, ax=ax, label='FOM')
rom_phirka.transfer_function.mag_plot(w, ax=ax, label='PH-IRKA')
ax.legend()
ax.grid()

# %%
fig, ax = plt.subplots()
err_phirka.transfer_function.mag_plot(w, ax=ax, label='PH-IRKA error')
ax.legend()
ax.grid()

# %%
err_phirka.h2_norm() / phlti.h2_norm()

# %%
err_phirka.hinf_norm() / phlti.hinf_norm()

# %% [markdown]
# ## Comparison

# %%
fig, ax = plt.subplots()
p = rom_bt.poles()
ax.plot(p.real, p.imag, '.', label='BT')
p = rom_irka.poles()
ax.plot(p.real, p.imag, 'x', label='IRKA')
p = rom_sobtp.poles()
ax.plot(p.real, p.imag, '+', label='SOBTp')
p = rom_phirka.poles()
ax.plot(p.real, p.imag, '1', label='PH-IRKA')
ax.legend()
ax.grid()

# %%
fig, ax = plt.subplots()
err_bt.transfer_function.mag_plot(w, ax=ax, label='BT error')
err_irka.transfer_function.mag_plot(w, ax=ax, label='IRKA error')
err_sobtp.transfer_function.mag_plot(w, ax=ax, label='SOBTp error')
err_phirka.transfer_function.mag_plot(w, ax=ax, label='PH-IRKA error')
ax.legend()
ax.grid()

# %%
fr_err_bt = err_bt.transfer_function.freq_resp(w)
mag_err_bt = spla.norm(fr_err_bt, axis=(1, 2))
fr_err_irka = err_irka.transfer_function.freq_resp(w)
mag_err_irka = spla.norm(fr_err_irka, axis=(1, 2))
fr_err_sobtp = err_sobtp.transfer_function.freq_resp(w)
mag_err_sobtp = spla.norm(fr_err_sobtp, axis=(1, 2))
fr_err_phirka = err_phirka.transfer_function.freq_resp(w)
mag_err_phirka = spla.norm(fr_err_phirka, axis=(1, 2))
savetxt_with_metadata(
    BASE_PATH / 'err.dat',
    np.column_stack((w, mag_err_bt, mag_err_irka, mag_err_sobtp, mag_err_phirka)),
    METADATA,
    fmt='%.5e',
    header='w bt irka so ph',
    comments='',
)

# %%
err_h2_bt = err_bt.h2_norm() / som.h2_norm()
err_h2_irka = err_irka.h2_norm() / som.h2_norm()
err_h2_sobtp = err_sobtp.h2_norm() / som.h2_norm()
err_h2_phirka = err_phirka.h2_norm() / som.h2_norm()
savetxt_with_metadata(
    BASE_PATH / 'err_h2.dat',
    np.array([[err_h2_bt, err_h2_irka, err_h2_sobtp, err_h2_phirka]]),
    METADATA,
    fmt='%.5e',
    header='bt irka so ph',
    comments='',
)

# %%
err_hinf_bt = err_bt.hinf_norm() / som.hinf_norm()
err_hinf_irka = err_irka.hinf_norm() / som.hinf_norm()
err_hinf_sobtp = err_sobtp.hinf_norm() / som.hinf_norm()
err_hinf_phirka = err_phirka.hinf_norm() / som.hinf_norm()
savetxt_with_metadata(
    BASE_PATH / 'err_hinf.dat',
    np.array([[err_hinf_bt, err_hinf_irka, err_hinf_sobtp, err_hinf_phirka]]),
    METADATA,
    fmt='%.5e',
    header='bt irka so ph',
    comments='',
)

# %% [markdown]
# ## Reduced order vs. error

# %%
r_list = np.arange(1, 21, config.ORDER_STEP)

# %%
errors_hinf_bt = []
errors_hinf_irka = []
errors_hinf_sobtp = []
errors_hinf_phirka = []
errors_h2_bt = []
errors_h2_irka = []
errors_h2_sobtp = []
errors_h2_phirka = []
for r_ in r_list:
    rom = bt.reduce(r_)
    errors_hinf_bt.append((som - rom).hinf_norm() / som.hinf_norm())
    errors_h2_bt.append((som - rom).h2_norm() / som.h2_norm())
    rom = irka.reduce(r_)
    errors_hinf_irka.append((som - rom).hinf_norm() / som.hinf_norm())
    errors_h2_irka.append((som - rom).h2_norm() / som.h2_norm())
    rom = sobtp.reduce(r_)
    errors_hinf_sobtp.append((som - rom).hinf_norm() / som.hinf_norm())
    errors_h2_sobtp.append((som - rom).h2_norm() / som.h2_norm())
    rom = phirka.reduce(r_)
    errors_hinf_phirka.append((som - rom).hinf_norm() / som.hinf_norm())
    errors_h2_phirka.append((som - rom).h2_norm() / som.h2_norm())

# %%
fig, ax = plt.subplots()
ax.semilogy(r_list, errors_hinf_bt, '.-', label='BT')
ax.semilogy(r_list, errors_hinf_irka, '.-', label='IRKA')
ax.semilogy(r_list, errors_hinf_sobtp, '.-', label='SOBTp')
ax.semilogy(r_list[1::2], errors_hinf_sobtp[: len(r_list) // 2], '.-', label='SOBTp/2')
ax.semilogy(r_list, errors_hinf_phirka, '.-', label='PH-IRKA')
ax.legend()
ax.grid()

# %%
savetxt_with_metadata(
    BASE_PATH / 'errors_hinf.dat',
    np.column_stack((r_list, errors_hinf_bt, errors_hinf_irka, errors_hinf_sobtp, errors_hinf_phirka)),
    METADATA,
    fmt='%.5e',
    header='r bt irka so ph',
    comments='',
)

# %%
savetxt_with_metadata(
    BASE_PATH / 'errors_hinf_sobtp2.dat',
    np.column_stack((r_list[1::2], errors_hinf_sobtp[: len(r_list) // 2])),
    METADATA,
    fmt='%.5e',
    header='r so',
    comments='',
)

# %%
fig, ax = plt.subplots()
ax.semilogy(r_list, errors_h2_bt, '.-', label='BT')
ax.semilogy(r_list, errors_h2_irka, '.-', label='IRKA')
ax.semilogy(r_list, errors_h2_sobtp, '.-', label='SOBTp')
ax.semilogy(r_list[1::2], errors_h2_sobtp[: len(r_list) // 2], '.-', label='SOBTp/2')
ax.semilogy(r_list, errors_h2_phirka, '.-', label='PH-IRKA')
ax.legend()
ax.grid()

# %%
savetxt_with_metadata(
    BASE_PATH / 'errors_h2.dat',
    np.column_stack((r_list, errors_h2_bt, errors_h2_irka, errors_h2_sobtp, errors_h2_phirka)),
    METADATA,
    fmt='%.5e',
    header='r bt irka so ph',
    comments='',
)

# %%
savetxt_with_metadata(
    BASE_PATH / 'errors_h2_sobtp2.dat',
    np.column_stack((r_list[1::2], errors_h2_sobtp[: len(r_list) // 2])),
    METADATA,
    fmt='%.5e',
    header='r so',
    comments='',
)
