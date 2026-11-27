import numpy as np
from matplotlib import pyplot as plt

### Test halo recon vels
recon_method = 'IFFT'
ddir = "/mnt/data/suc/Backlight/100/Halo/"
dname = ddir + "halo_z0.25_0.35_recon_{}.npz".format(recon_method)
with np.load(dname) as file_obj:
    recon_vel_r = file_obj['recon_vel_los']

dname = ddir + "halo_z0.25_0.35_real_rsd.npz"
with np.load(dname) as file_obj:
    real_vel = file_obj['vel']
    rsd_pos = file_obj['pos_rsd']
    real_vel_r = (real_vel * rsd_pos).sum(axis=1) / np.linalg.norm(rsd_pos, axis=1)

hist_bins = np.linspace(-3000.0, 3000.0, 100)
plt.hist(real_vel_r, bins=hist_bins, histtype='step')
plt.hist(recon_vel_r, bins=hist_bins, histtype='step')
plt.savefig("vel_hist.png", dpi=400)
# plt.show()

# fig = plt.figure(figsize=(7,7))
# ax = fig.add_subplot(111)
# ax.scatter(real_vel_r, recon_vel_r, s=1, alpha=0.1, color='teal')
# ax.plot([0,1],[0,1],'--k',transform=ax.transAxes)
# ax.set_xlim(-3000, 3000)
# ax.set_ylim(-3000, 3000)
# ax.set_xlabel(r'$V_{r,real}$', fontsize=15)
# ax.set_ylabel(r'$V_{r,recon}$',fontsize=15)
# fig.savefig("vel_rec_new.png", dpi=400)