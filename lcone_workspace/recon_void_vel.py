import numpy as np
from pyrecon import MultiGridReconstruction, IterativeFFTParticleReconstruction, PlaneParallelFFTReconstruction, IterativeFFTReconstruction

ddir = "/mnt/data/suc/Backlight/100/DTVoid/"
print_perform = True
recon_method = 'IFFT'

print("Load catalog", flush=True)

### Load catalog
dname = ddir + "HaloVoid_z0.25_0.35_recon_{}.npz".format(recon_method)
with np.load(dname) as file_obj:
# file_obj = np.load(dname)
    void_pos = file_obj['pos']
    void_rv  = file_obj['rv']

print("Load Psi mesh", flush=True)

mdir = ddir = "/mnt/data/suc/Backlight/100/Halo/"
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

### For velocity reconstruction
disp = recon.read_shifts(void_pos, field='disp')
unit_los = (void_pos.T / np.linalg.norm(void_pos, axis=1)[np.newaxis,:]).T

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

print("Save file", flush=True)

np.savez(
    dname, 
    pos=void_pos,
    rv=void_rv,
    recon_vel=Psi_dot,
    recon_vel_los=Psi_dot_r
    )