import numpy as np
import os
import healpy as hp
import pyccl as ccl

sol = 2.99792458e5 # km/s

oname = "/mnt/data/suc/Backlight/100/Halo/halo_z0.25_0.35_real_rsd.npz"

print("Load catalog", flush=True)

### Load catalog

halo_pos = []
halo_vel = []
for zlabel in range(70, 79):
    fname = "/mnt/data/suc/Backlight/100/Halo/{:d}/M12.5_pos_vel.txt".format(zlabel)

    data = np.loadtxt(fname)
    # halo_pos = data[:,:3]
    # halo_vel = data[:,3:]

    halo_pos.append(data[:,:3])
    halo_vel.append(data[:,3:])

halo_pos = np.concatenate(halo_pos)
halo_vel = np.concatenate(halo_vel)

ra, dec = hp.vec2ang(np.c_[halo_pos[:,0], halo_pos[:,1], halo_pos[:,2]], lonlat=True)

cosmo = ccl.Cosmology(h=0.6774, Omega_c=0.26, Omega_b=0.05, n_s=0.9667, sigma8=0.817)

chi_los = np.linalg.norm(halo_pos, axis=1)
vel_los = (halo_pos*halo_vel).sum(axis=1)/chi_los

scale_factors = ccl.scale_factor_of_chi(cosmo, chi=chi_los/cosmo['h'])
z_real = 1./scale_factors - 1

print(z_real.min(), z_real.max())

z_rsd = z_real + vel_los * (1+z_real) / sol

print(z_rsd.min(), z_rsd.max())

chi_los_rsd = ccl.comoving_radial_distance(cosmo, 1./(1+z_rsd))*cosmo['h']
halo_pos_rsd = (halo_pos.T*chi_los_rsd[np.newaxis,:]/chi_los[np.newaxis,:]).T

zmin = 0.25
zmax = 0.35
zslt = ((z_rsd < zmax) & (z_rsd > zmin))

halo_pos = halo_pos[zslt]
halo_vel = halo_vel[zslt]
halo_pos_rsd = halo_pos_rsd[zslt]
chi_los_rsd = chi_los_rsd[zslt]

print(len(halo_pos), len(halo_pos_rsd))

Ndata = len(halo_pos_rsd)

### Generate random

print("Generate random", flush=True)
Nrand = int(10*Ndata)
rand = np.random.rand(Nrand, 3)
rand[:,0] = rand[:,0]*360.0
rand[:,1] = 90-np.rad2deg(np.arccos(rand[:,1]*2 - 1))
rand[:,2] = np.random.choice(chi_los_rsd, size=Nrand, replace=True)

rand_cart = hp.ang2vec(rand[:,0], rand[:,1], lonlat=True)
rand_cart = (rand_cart.T * (rand[:,2])[np.newaxis,:]).T
del rand

np.savez(oname, pos=halo_pos, vel=halo_vel, pos_rsd=halo_pos_rsd, rand=rand_cart)