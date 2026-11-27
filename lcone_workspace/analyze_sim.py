import numpy as np
import os
from pypower import CatalogFFTPower, PowerSpectrumStatistics
from pyrecon.metrics import MeshFFTCorrelator, MeshFFTPropagator, CatalogMesh
from matplotlib import pyplot as plt

survey_part = 'South'

### Load pre-recon catalog
prename = "/mnt/data/suc/Backlight/100/Halo/halo_z0.25_0.35_real_rsd.npz"
f = np.load(prename)
pre_pos = f['pos_rsd']
pre_rand = f['rand']
real_pos = f['pos']

print(pre_rand.min(axis=0))
print(pre_rand.max(axis=0))

print(pre_pos.min(axis=0))
print(pre_pos.max(axis=0))

### Load post-recon catalog
postname = "/mnt/data/suc/Backlight/100/Halo/halo_z0.25_0.35_recon.npz"
f = np.load(postname)
post_pos = f['post']
post_rand = f['post_r']

print(post_pos.min(axis=0))
print(post_pos.max(axis=0))
print(post_rand.min(axis=0))
print(post_rand.max(axis=0))

print("Measuring power spectrum", flush=True)

kedges = np.arange(0.01, 0.4, 0.005)

poles = CatalogFFTPower(data_positions1=pre_pos,
                        randoms_positions1=pre_rand,
                        boxsize=3200.0, nmesh=256, resampler='cic', interlacing=2, ells=(0,2,4),
                        los='firstpoint', edges=kedges, position_type='pos').poles

poles_recon = CatalogFFTPower(data_positions1=post_pos,
                                randoms_positions1=pre_rand,
                                shifted_positions1=post_rand,
                                boxsize=3200.0, nmesh=256, resampler='cic', interlacing=2, ells=(0,2,4),
                                los='firstpoint', edges=kedges, position_type='pos').poles

ax = plt.gca()
for ill, ell in enumerate(poles.ells):
    ax.plot(poles.k, poles.k*poles(ell=ell, complex=False), color='C{:d}'.format(ill), linestyle='--', label='pre-recon' if ill == 0 else None)
    ax.plot(poles_recon.k, poles_recon.k*poles_recon(ell=ell, complex=False), color='C{:d}'.format(ill), linestyle='-', label='post-recon' if ill == 0 else None)
    # ax.plot(poles_real.k, poles_real.k*poles_real(ell=ell, complex=False), color='C{:d}'.format(ill), linestyle=':', label='real space' if ill == 0 else None)
ax.legend()
ax.grid(True)
ax.set_xlabel(r'$k$ [$h/\mathrm{Mpc}$]')
ax.set_ylabel(r'$k P(k)$ [$(\mathrm{Mpc}/h)^{2}$]')
plt.savefig("Pk_mpoles_pre_post_sim.png", dpi=400)

# print("Measuring cross coefficients", flush=True)

# mesh_real = CatalogMesh(real_pos, shifted_positions=rand, boxsize=2000.0, boxcenter=0.0,
#                         nmesh=256, resampler='cic', interlacing=2, position_type='pos')

# mesh_recon = CatalogMesh(post_pos, shifted_positions=post_r_pos, boxsize=2000.0, boxcenter=0.0,
#                         nmesh=256, resampler='cic', interlacing=2, position_type='pos')

# muedges = np.linspace(-1.0, 1.0, 5)

# correlator = MeshFFTCorrelator(mesh_recon, mesh_real, edges=(kedges, muedges), los=None)

# propagator = correlator.to_propagator(growth=1.37)
# transfer = correlator.to_transfer(growth=1.37)
# fig, lax = plt.subplots(nrows=1, ncols=3, figsize=(14, 4))
# fig.subplots_adjust(wspace=0.3)
# lax = lax.flatten()
# for imu, mu in enumerate(correlator.muavg[3:]):
#     lax[0].plot(*correlator(mu=mu, return_k=True), label=r'$\mu = {:.2f}$'.format(mu))
#     lax[1].plot(*transfer(mu=mu, return_k=True), label=r'$\mu = {:.2f}$'.format(mu))
#     lax[2].plot(*propagator(mu=mu, return_k=True), label=r'$\mu = {:.2f}$'.format(mu))
# for ax in lax:
#     ax.legend()
#     ax.grid(True)
#     ax.set_xlabel(r'$k$ [$\mathrm{Mpc}/h$]')
# lax[0].set_ylabel(r'$r(k) = P_{\mathrm{rec},\mathrm{init}}/\sqrt{P_{\mathrm{rec}}P_{\mathrm{init}}}$')
# lax[1].set_ylabel(r'$t(k) = \sqrt{P_{\mathrm{rec}}/P_{\mathrm{init}}}$')
# lax[2].set_ylabel(r'$g(k) = P_{\mathrm{rec},\mathrm{init}}/P_{\mathrm{init}}$')

# plt.savefig("corr_coeff.png", dpi=400)