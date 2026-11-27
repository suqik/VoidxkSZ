import numpy as np
import healpy as hp
import pymaster as nmt
from astropy.io import fits
from pixell import enmap, reproject, enplot

TCMB = 2.7255e6

lmax=10000

sz_fname = "/mnt/data/suc/Backlight/100/sz_maps/ksz_map_total_baryonforge_xgp_unlensed_zMax_98_wRot_hp.fits"
hdu = fits.open(sz_fname)
sz_map = hdu[1].data['T']
sz_map = sz_map.ravel()
# sz_map = hp.ud_grade(sz_map, nside_out=2048)
sz_map *= TCMB

general_mask = np.ones_like(sz_map)

print("Build sz map")

f_gmask = nmt.NmtField(general_mask, None, spin=0, lmax=lmax, lmax_mask=lmax)

f_tmap = nmt.NmtField(general_mask, [sz_map], lmax=lmax)

# ==================   Halo catalogs   ==================

# fname = "/mnt/data/suc/Backlight/100/Halo/halo_z0.25_0.35_recon_IFFT.npz"
# with np.load(fname) as file_obj:
#     rec_vel_los = file_obj['recon_vel_los']


# fname = "/mnt/data/suc/Backlight/100/Halo/halo_z0.25_0.35_real_rsd.npz"
# with np.load(fname) as file_obj:
#     pos = file_obj['pos_rsd']
#     rand = file_obj['rand']
#     real_vel = file_obj['vel']
#     real_vel_los = np.sum(pos*real_vel, axis=1)/np.linalg.norm(pos, axis=1)

# used_vel = rec_vel_los
# # used_vel = real_vel_los
# print(len(pos))

# =======================================================

# ==================   Void catalogs   ==================
fname = "/mnt/data/suc/Backlight/100/DTVoid/HaloVoid_z0.25_0.35_recon_IFFT.npz"
with np.load(fname) as file_obj:
    pos = file_obj['pos']
    rv  = file_obj['rv']
    rec_vel_los = file_obj['recon_vel_los']

# from matplotlib import pyplot as plt
# plt.hist(rv, bins=np.linspace(0, 40, 100), histtype='step')
# plt.show()

print(len(pos))

rv_cut = (rv > 10.0)
pos = pos[rv_cut]
rec_vel_los = rec_vel_los[rv_cut]

print(len(pos))

dist_los = np.linalg.norm(pos, axis=1)
z_cut = ((dist_los > 704.0) & (dist_los < 960.0))
pos = pos[z_cut]
rec_vel_los = rec_vel_los[z_cut]

print(len(pos))

used_vel = rec_vel_los
# =======================================================

fname = "/mnt/data/suc/Backlight/100/Halo/halo_z0.25_0.35_real_rsd.npz"
with np.load(fname) as file_obj:
    rand = file_obj['rand']

ra, dec = hp.vec2ang(pos, lonlat=True)
pos = np.c_[ra, dec]
ra, dec = hp.vec2ang(rand, lonlat=True)
rand = np.c_[ra, dec]

print("Build tracer momentum map", flush=True)

f_catmom = nmt.NmtFieldCatalogMomentum(
    positions=pos.T,
    weights=np.ones(len(pos)),
    field=used_vel,
    positions_rand=rand.T,
    weights_rand=np.ones(len(rand)),
    lmax=lmax,
    lonlat=True,
    mask=general_mask
)


# BINNING SCHEME
nbins = 20
lpb = int((lmax)/nbins) # Bandpower width
print(lpb, 'ells per bin')

b = nmt.NmtBin.from_lmax_linear(lmax, lpb)
binned_ells = b.get_effective_ells()
print(binned_ells)

# POWER SPECTRA
# Compute pseudo-cls and decoupled cls

print("Computing PCLs...")
# We need all three power spectra to compute the covariance, 
# although the cross-correlation is the one we are interested in
pcl_pT = nmt.compute_coupled_cell(f_catmom, f_tmap)
pcl_TT = nmt.compute_coupled_cell(f_tmap, f_tmap)
pcl_pp = nmt.compute_coupled_cell(f_catmom, f_catmom) + f_catmom.Nf

print("Computing workspace...")
wsp_pT = nmt.NmtWorkspace(f_catmom, f_tmap, b)
wsp_pp = nmt.NmtWorkspace(f_catmom, f_catmom, b)
wsp_TT = nmt.NmtWorkspace(f_tmap, f_tmap, b)

print("Decoupling PCL...")
cl_pT = wsp_pT.decouple_cell(pcl_pT)
cl_pp = wsp_pp.decouple_cell(pcl_pp)
cl_TT = wsp_TT.decouple_cell(pcl_TT)

print("Calculating Gaussian noise...")
cov_diag = (cl_pp.squeeze() * cl_TT.squeeze() + cl_pT.squeeze()**2) / ((2*binned_ells + 1)*lpb)
error = np.sqrt(cov_diag)

# np.savetxt("results/Halo_recon_kSZ_cl_test2.txt", np.c_[binned_ells, cl_pT.squeeze(), error])
np.savetxt("results/DTVoid_true_recon_kSZ_cl_test3.txt", np.c_[binned_ells, cl_pT.squeeze(), error])
