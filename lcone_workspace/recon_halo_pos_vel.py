import numpy as np
from pyrecon import MultiGridReconstruction, IterativeFFTParticleReconstruction, PlaneParallelFFTReconstruction, IterativeFFTReconstruction

ddir = "/mnt/data/suc/Backlight/100/Halo/"
print_perform = True

print("Load catalog", flush=True)

### Load catalog
dname = ddir + "halo_z0.25_0.35_real_rsd.npz"
file_obj = np.load(dname)
if print_perform:
    real_vel = file_obj['vel']
halo_pos_rsd = file_obj['pos_rsd']
random_pos = file_obj['rand']

print("Load Psi mesh", flush=True)
recon_method = 'IFFT'

mname = ddir + "halo_z0.25_0.35_recon_{}_psi.npz".format(recon_method.upper())

match recon_method.upper():
    case 'MG':
        ReconstructionAlgorithm = MultiGridReconstruction
    case 'IFFT':
        ReconstructionAlgorithm = IterativeFFTReconstruction
    case 'IFFTP':
        ReconstructionAlgorithm = IterativeFFTParticleReconstruction

s = np.load(mname)

print("Build recon object", flush=True)
recon = ReconstructionAlgorithm(f=float(s['f']), bias=float(s['bias']), los=None,
                                   nmesh=s['nmesh'], boxsize=s['boxsize'], boxcenter=s['boxcenter'])
recon.mesh_psi = [recon.pm.create(type='real', value=s['psi'][i]) for i in range(3)]

print("Apply reconstruction", flush=True)
### For alleivating RSD effect
rsd  = recon.read_shifts(halo_pos_rsd, field='rsd')
halo_pos_recon_deRSD = halo_pos_rsd - rsd # for alleivating RSD effect

### For BAO reconstruction
disp_rsd = recon.read_shifts(halo_pos_rsd, field='disp+rsd')
halo_pos_recon_reBAO = halo_pos_rsd - disp_rsd

### Optional, reconstruct random position
disp_r = recon.read_shifts(random_pos, field='disp')
rand_pos_recon = random_pos - disp_r

### For velocity reconstruction
disp = recon.read_shifts(halo_pos_rsd, field='disp')
unit_los = (halo_pos_rsd.T / np.linalg.norm(halo_pos_rsd, axis=1)[np.newaxis,:]).T

a = 1./1.3
H = 79.32348979037397
h0 = 0.6774
growth_rate = s['f']

# Recon velocities
Psi_dot = disp * a * growth_rate * H # km/s/h
Psi_dot /= h0 # km/s
Psi_dot_r = np.sum(Psi_dot * unit_los, axis=1)

Psi_dot_rms = np.sqrt(np.mean(Psi_dot[:, 0]**2+Psi_dot[:, 1]**2+Psi_dot[:, 2]**2))/np.sqrt(3.)
Psi_dot_3d_rms = np.sqrt(np.mean(Psi_dot**2, axis=0))
Psi_dot_r_rms = np.sqrt(np.mean(Psi_dot_r**2))

if print_perform:
    ### Real velocities
    real_vel_r = np.sum(real_vel * unit_los, axis=1)
    real_vel_rms = np.sqrt(np.mean(real_vel[:, 0]**2+real_vel[:, 1]**2+real_vel[:, 2]**2))/np.sqrt(3.)
    real_vel_3d_rms = np.sqrt(np.mean(real_vel**2, axis=0))
    real_vel_r_rms = np.sqrt(np.mean(real_vel_r**2))

    print("-------- Recon Performs --------")
    print("1D R", np.mean(Psi_dot*real_vel)/(real_vel_rms*Psi_dot_rms))
    print("3D R", np.mean(Psi_dot*real_vel, axis=0)/(real_vel_3d_rms*Psi_dot_3d_rms))
    print("3D R (pred)", Psi_dot_3d_rms/real_vel_3d_rms)
    print("LOS R", np.mean(Psi_dot_r*real_vel_r)/(real_vel_r_rms*Psi_dot_r_rms))
    print("--------------------------------")

print("Save file", flush=True)

np.savez(
    ddir + "halo_z0.25_0.35_recon_{}.npz".format(recon_method), 
    recon_pos_deRSD=halo_pos_recon_deRSD,
    recon_pos_reBAO=halo_pos_recon_reBAO,
    recon_ran=rand_pos_recon,
    recon_vel=Psi_dot,
    recon_vel_los=Psi_dot_r
    )