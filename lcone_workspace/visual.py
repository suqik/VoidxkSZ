import numpy as np
from matplotlib import pyplot as plt

# result = np.loadtxt("results/Halo_recon_kSZ_cl_test2.txt")
# plt.errorbar(result[:,0], result[:,1], result[:,2], fmt='.r', capsize=3, label='recon')
# # result = np.loadtxt("Halo_real_kSZ_cl_test.txt")
# # plt.semilogy(result[:,0], result[:,1], label='real')
# plt.legend()
# plt.yscale('log')
# # plt.ylim(1e-8, 1)
# # plt.savefig("figs/Halo_kSZ_cl2.png", dpi=400)
# plt.show()

# plt.clf()

# result = np.loadtxt("DTVoid_recon_large_kSZ_cl_test.txt")
# plt.semilogy(result[:,0], result[:,1])
# plt.semilogy(result[:,0], -result[:,1], '--')
# plt.axhline(0, c='k', ls='--')
# # plt.ylim(-5,5)
# plt.savefig("DTVoid_large_kSZ_cl.png", dpi=400)

# plt.clf()

# result = np.loadtxt("DTVoid_recon_large_kSZ_cl_test.txt")
# plt.plot(result[:,0], result[:,1])
# plt.axhline(0, c='k', ls='--')
# plt.ylim(-5e-11,5e-11)
# plt.savefig("DTVoid_large_kSZ_cl_lin.png", dpi=400)

# plt.clf()

# result = np.loadtxt("results/DTVoid_true_recon_kSZ_cl_test2.txt")
# # plt.plot(result[:,0], result[:,1], '-')
# plt.errorbar(result[:,0], result[:,1], result[:,2], fmt='ob', capsize=4)
# plt.errorbar(result[:,0], -result[:,1], result[:,2], fmt='o', color='orange', capsize=4)
# plt.semilogy(result[:,0], -result[:,1], 'x')
result = np.loadtxt("results/DTVoid_true_recon_kSZ_cl_test3.txt")
# plt.plot(result[:,0], result[:,1], '-')
plt.errorbar(result[:,0], result[:,1], result[:,2], fmt='om', capsize=4)
plt.axhline(0, c='k', ls='--')
plt.ylim(-1e-6, 1e-6)
# plt.yscale('log')
plt.show()
# plt.savefig("figs/DTVoid_true_large_kSZ_cl2_lin.png", dpi=400)