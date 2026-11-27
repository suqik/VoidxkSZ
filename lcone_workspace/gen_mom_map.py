import numpy as np
import healpy as hp

### ===================    Halo momentum map    =================

real_fname = "/mnt/data/suc/Backlight/100/Halo/halo_z0.25_0.35_real_rsd.npz"
with np.load(real_fname) as file_obj:
    rsd_pos = file_obj['pos_rsd']
    real_vel = file_obj['vel']
    real_vel_los = np.sum(real_vel*rsd_pos, axis=1)/np.linalg.norm(rsd_pos, axis=1)
    nsamples = len(rsd_pos)

rec_fname = "/mnt/data/suc/Backlight/100/Halo/halo_z0.25_0.35_recon_IFFT.npz"
with np.load(rec_fname) as file_obj:
    rec_vel_los = file_obj['recon_vel_los']

nside = 1024
npix = hp.nside2npix(nside)
mom_shell_rec = np.zeros(npix)
mom_shell_real = np.zeros(npix)
N_mean = float(nsamples / npix)

pix = hp.vec2pix(nside, rsd_pos[:,0], rsd_pos[:,1], rsd_pos[:,2])

np.add.at(mom_shell_rec, pix, rec_vel_los)
np.add.at(mom_shell_real, pix, real_vel_los)
mom_shell_rec /= N_mean
mom_shell_real /= N_mean

ofname = "/mnt/data/suc/Backlight/100/momLOS/halo_z0.25_0.35_momLOS.npz"
np.savez(ofname, 
         real_mom=mom_shell_real,
         rec_mom_IFFT=mom_shell_rec)

### ===================    Void momentum map    =================
# rec_fname = "/mnt/data/suc/Backlight/100/DTVoid/HaloVoid_z0.25_0.35_recon_IFFT.npz"
# with np.load(rec_fname) as file_obj:
#     print(file_obj.files)
#     void_pos = file_obj['pos']
#     void_rv  = file_obj['rv']
#     void_vel_los = file_obj['recon_vel_los']
#     nsamples = len(void_pos)

# nside = 1024
# npix = hp.nside2npix(nside)
# mom_shell_rec = np.zeros(npix)

# pix = hp.vec2pix(nside, void_pos[:,0], void_pos[:,1], void_pos[:,2])
# Npix_mean = float(nsamples / npix)

# np.add.at(mom_shell_rec, pix, void_vel_los)
# mom_shell_rec /= Npix_mean

# ofname = "/mnt/data/suc/Backlight/100/momLOS/HaloDTVoid_z0.25_0.35_recon_momLOS.npz"
# np.savez(ofname,
#          rec_mom_IFFT=mom_shell_rec)