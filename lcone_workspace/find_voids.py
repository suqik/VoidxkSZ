import numpy as np
import subprocess

RECON=True
pos_type = 'recon' # Can be `real`, `rsd`, or `recon`
if pos_type == 'recon':
    recon_method = 'IFFT'
phys_rv_max = 40.0 #Mpc/h

print("Process {} positions".format(pos_type))
print("Physical radius cut: {:.2f} Mpc/h".format(phys_rv_max))

print("Load halo catalog", flush=True)
if pos_type == 'recon':
    iname = "/mnt/data/suc/Backlight/100/Halo/halo_z0.25_0.35_recon_{}.npz".format(recon_method)
    f = np.load(iname)
    halo_pos = f['recon_pos_deRSD']

elif pos_type == 'rsd':
    iname = "/mnt/data/suc/Backlight/100/Halo/halo_z0.25_0.35_real_rsd.npz"
    f = np.load(iname)
    halo_pos = f['pos_rsd']

elif pos_type == 'real':
    iname = "/mnt/data/suc/Backlight/100/Halo/halo_z0.25_0.35_real_rsd.npz"
    f = np.load(iname)
    halo_pos = f['pos']
else:
    raise ValueError("Cannot recognize post_type `{}`!".format(pos_type))

print("Save to ascii file", flush=True)
tmp_halo_pos = "/mnt/data/suc/Backlight/100/DTVoid/tmp_halo_pos.txt"
np.savetxt(tmp_halo_pos, halo_pos, fmt='%.5f %.5f %.5f')

print("Run DT Void Finder", flush=True)
tmp_void_pos_rv = "/mnt/data/suc/Backlight/100/DTVoid/HaloVoid_z0.25_0.35_{}.txt".format(pos_type)
dive_path = "/home/suc/Softwares/DIVE/DIVE"
exec_cmd = [dive_path, "-i", tmp_halo_pos, "-o", tmp_void_pos_rv]
subprocess.run(args=exec_cmd)

subprocess.run(["rm", tmp_halo_pos])

print("Apply physical size cut", flush=True)
voids_pos_rv = np.loadtxt(tmp_void_pos_rv)
rv_cut = ((voids_pos_rv[:,-1] < phys_rv_max) & (voids_pos_rv[:,-1]>0.0))
voids_pos_rv = voids_pos_rv[rv_cut]
# fin_void_pos_rv = "/mnt/data/suc/Backlight/100/DTVoid/HaloVoid_z0.25_0.35_{}.npz".format(pos_type)
fin_void_pos_rv = tmp_void_pos_rv.replace('txt', 'npz')

print("Save to file", flush=True)
np.savez(fin_void_pos_rv, pos=voids_pos_rv[:,:-1], rv=voids_pos_rv[:,-1])

subprocess.run(["rm", tmp_void_pos_rv])