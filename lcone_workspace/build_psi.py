import numpy as np
import os
from pyrecon import MultiGridReconstruction, IterativeFFTParticleReconstruction, PlaneParallelFFTReconstruction, IterativeFFTReconstruction
import healpy as hp
import pyccl as ccl

sol = 2.99792458e5 # km/s
ddir = "/mnt/data/suc/Backlight/100/Halo/"

print("Load catalog", flush=True)

### Load catalog
dname = ddir + "halo_z0.25_0.35_real_rsd.npz"
f = np.load(dname)
real_vel = f['vel']
halo_pos_rsd = f['pos_rsd']
random_pos = f['rand']

# print(halo_pos_rsd.max(axis=0))
# print(rand_cart.max(axis=0))

cosmo = ccl.Cosmology(h=0.6774, Omega_c=0.26, Omega_b=0.05, n_s=0.9667, sigma8=0.817)
recon_method = 'IFFT' # Can be `MG`, `IFFT`, or `IFFTP`

match recon_method.upper():
    case 'MG':
        ReconstructionAlgorithm = MultiGridReconstruction
    case 'IFFT':
        ReconstructionAlgorithm = IterativeFFTReconstruction
    case 'IFFTP':
        ReconstructionAlgorithm = IterativeFFTParticleReconstruction

bias = 1.37
zmean = 0.3
a = 1./(1+zmean)
f = ccl.growth_rate(cosmo, a=a)
H = ccl.h_over_h0(cosmo, a)*cosmo['h']*100
h0 = cosmo['h']
nmesh = 512
sr = 12.5 # smoothing radius, Mpc/h

print(f, bias, H)

print("Build reconstruction instance", flush=True)

recon = ReconstructionAlgorithm(f=f, bias=bias, los=None, 
                                data_positions=halo_pos_rsd,
                                randoms_positions=random_pos,
                                nmesh=nmesh, boxsize=2000.0,
                                smoothing_radius=sr,
                                fft_plan='estimate')

print("Save psi mesh", flush=True)

np.savez(ddir + "halo_z0.25_0.35_recon_{}_psi.npz".format(recon_method.upper()),
         psi=np.stack([np.asarray(p.value, dtype='f4') for p in recon.mesh_psi]),  # (3,512,512,512), ~1.6 GB
         nmesh=recon.nmesh, boxsize=recon.boxsize, boxcenter=recon.boxcenter,
         f=recon.f, bias=recon.bias, a=a, H=H, h0=h0, smoothing_radius=sr)