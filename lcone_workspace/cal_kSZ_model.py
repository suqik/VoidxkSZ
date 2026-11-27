import numpy as np
from scipy.special import spherical_jn
from scipy.interpolate import interp1d
from tqdm import tqdm
import pyccl as ccl

class Calculator(object):
    def __init__(self, Omega_m, Omega_b=0.05, h0=0.6774, sigma8=0.817, n_s=0.96):
        self.cosmo = ccl.Cosmology(
            Omega_b=Omega_b,
            Omega_c=Omega_m - Omega_b,
            h=h0,
            n_s=n_s,
            sigma8=sigma8
        )

        self.sigmaT_nebar = 6.7e-7 # h/Mpc

        # used for calculating transverse power spectra
        self.k_prime_for_inte = np.geomspace(0.01, 10, 3000)
        self.mu_prime_for_inte = np.linspace(-1+0.01, 1-0.01, 500)

        # used for Fourier transformation of void profile 
        self.r_for_inte_in_Rv = np.linspace(0, 10, 1000)
        self.k_for_interp = np.geomspace(0.001, 30, 30000)

    def _HSW_void_profile(self, r, Rv, delta_v, alpha, beta, r1_Rv, r2_Rv=1.0):
        r_Rv = r/Rv
        delta = delta_v * (1 - (r_Rv/r1_Rv)**alpha) / (1 + (r_Rv/r2_Rv)**beta)
        return delta

    def _DT_void_profile(self, r, Rv, delta_v, alpha, beta, delta_r_Rv=0):
        amp = delta_v * (1 - (1 + delta_r_Rv)**alpha) * np.exp(beta)
        return delta_v * (1 - (r/Rv+delta_r_Rv)**alpha) * (1-np.heaviside(r-Rv, 0)) + \
              amp*np.exp(-beta*(r/Rv)) * np.heaviside(r-Rv, 0)

    def void_profile(self, r, Rv, model='HSW', **kwargs):
        if model == "HSW":
            return self._HSW_void_profile(r, Rv, **kwargs)
        if model == "DT":
            return self._DT_void_profile(r, Rv, **kwargs)

    # def build_fourier_profile(self, Rv, delta_v, alpha, beta, r1_Rv, r2_Rv=1.0):
    #     r_for_inte = self.r_for_inte_in_Rv * Rv
    #     k_for_interp = self.k_for_interp

    #     result = []
    #     for ik in k_for_interp:
    #         integrand = r_for_inte ** 2 * \
    #                     spherical_jn(n=0, z=ik*r_for_inte) * \
    #                     self.void_profile(r_for_inte, Rv, model="HSW", delta_v=delta_v, alpha=alpha, beta=beta, r1_Rv=r1_Rv, r2_Rv=r2_Rv)
    #         result.append(
    #             np.trapezoid(integrand, r_for_inte)
    #         )

    #     self.u_prof = interp1d(k_for_interp, result)

    #     return 

    def build_fourier_profile(self, Rv, model, **kwargs):
        r_for_inte = self.r_for_inte_in_Rv * Rv
        k_for_interp = self.k_for_interp

        result = []
        for ik in k_for_interp:
            integrand = r_for_inte ** 2 * \
                        spherical_jn(n=0, z=ik*r_for_inte) * \
                        self.void_profile(r_for_inte, Rv, model=model, **kwargs)
            result.append(
                np.trapezoid(integrand, r_for_inte)
            )

        self.u_prof = interp1d(k_for_interp, result)

        return 

    def get_matter_power(self, zrng, krng):
        krng_mpc = krng * self.cosmo['h']
        arng = 1./(1+zrng)

        self.power = ccl.nonlin_matter_power(self.cosmo, krng_mpc, arng)
        return self.power

    def get_void_matter_power(self, zrng, krng):
        return self.u_prof(krng)

    def get_void_electron_power(self, zrng, krng):
        return self.get_void_matter_power(zrng, krng)*self.get_Transfer_electron(zrng, krng)

    def get_electron_matter_power(self, zrng, krng):
        return self.get_matter_power(zrng, krng)*self.get_Transfer_electron(zrng, krng)

    def get_aHf(self, zrng):
        arng = 1./(1+zrng)
        f = ccl.growth_rate(self.cosmo, a=arng)
        Hz = ccl.h_over_h0(self.cosmo, arng)*self.cosmo['h']*100
        return arng * Hz * f

    def get_Transfer_electron(self, zrng, krng):
        ### FIXME: replace by realistic transfer function
        return np.ones_like(krng)

    ### transverse 3D power spectra
    def get_P_Ve_perp_p1(self, zrng, krng):
        aHf = self.get_aHf(zrng)
        result = []
        for ik in tqdm(krng, desc='Integrating'):
            k_mesh, mu_mesh = np.meshgrid(self.k_prime_for_inte, self.mu_prime_for_inte, indexing='ij')
            k_kp_amp = np.sqrt(np.abs(ik**2 + k_mesh**2 - 2*ik*k_mesh*mu_mesh))
            P_Ve_mesh = self.get_void_electron_power(zrng, k_kp_amp)

            PartI = np.trapezoid(P_Ve_mesh*(1 - mu_mesh**2), mu_mesh, axis=1)
            P_mm = self.get_matter_power(zrng, self.k_prime_for_inte)
            PartII = np.trapezoid(P_mm * PartI, self.k_prime_for_inte)
            result.append(PartII)

        return np.asarray(result) * aHf**2 / (2*np.pi)**2

    def get_P_Ve_perp_p2(self, zrng, krng):
        aHf = self.get_aHf(zrng)
        result = []
        for ik in tqdm(krng, desc='Integrating'):
            k_mesh, mu_mesh = np.meshgrid(self.k_prime_for_inte, self.mu_prime_for_inte, indexing='ij')
            k_kp_amp_sq = np.abs(ik**2 + k_mesh**2 - 2*ik*k_mesh*mu_mesh)
            P_Vm_mesh = self.get_void_matter_power(zrng, np.sqrt(k_kp_amp_sq))

            PartI = np.trapezoid(P_Vm_mesh*(1 - mu_mesh**2)/k_kp_amp_sq, mu_mesh, axis=1)
            P_em = self.get_electron_matter_power(zrng, self.k_prime_for_inte)
            PartII = np.trapezoid(P_em * PartI * self.k_prime_for_inte**2, self.k_prime_for_inte)
            result.append(PartII)

        return -np.asarray(result) * aHf**2 / (2*np.pi)**2

    def get_P_Ve_perp_interpolate(self, zrng, krng):
        P_Ve_perp_p1 = self.get_P_Ve_perp_p1(zrng, krng)
        P_Ve_perp_p2 = self.get_P_Ve_perp_p2(zrng, krng)
        P_Ve_perp = P_Ve_perp_p1 + P_Ve_perp_p2
        self.P_Ve_perp_interp = interp1d(krng, P_Ve_perp)
        return self.P_Ve_perp_interp

    def get_Cl_single_plane(self, zfix, lrng):
        chi = ccl.comoving_radial_distance(self.cosmo, a=1./(1+zfix)) # Mpc
        chi = chi*self.cosmo["h"] # Mpc/h
        krng = (lrng + 0.5) / chi
        P_eV_perp = self.P_Ve_perp_interp(krng)
        prefac = self.sigmaT_nebar * (1+zfix)**2 / chi**2 

        return prefac * P_eV_perp

if __name__ == "__main__":
    from matplotlib import pyplot as plt
    # zrng = np.linspace(0, 1, 10)
    zrng = 0.0
    krng = np.geomspace(0.025, 8, 300)

    Rv = 15.0
    # void_prof_pars = {
    #     'delta_v': -0.5,
    #     'alpha': 2.2,
    #     'beta': 7.4,
    #     'r1_Rv': 0.8,
    #     'r2_Rv': 1.0
    # }

    void_prof_pars = {
        'delta_v': -0.5,
        'alpha': 3.2,
        'beta': 5.0,
        'delta_r_Rv': 0.1
    }

    calculator = Calculator(Omega_m=0.31, Omega_b=0.05)
    r = np.linspace(1e-5, 45, 500)

    # void_prof = calculator.void_profile(r, Rv, model='HSW', **void_prof_pars)
    # for i in range(10):

    #     void_prof = calculator.void_profile(r, Rv, model='DT', **void_prof_pars)

    #     plt.plot(r/Rv, void_prof)
    # plt.axhline(0, c='k', ls='--')
    # # plt.axvline(1.0, c='r')
    # # plt.ylim(-1, 1)
    # plt.xlim(0, 3)
    # plt.show() 

    calculator.build_fourier_profile(Rv=15, model="DT", **void_prof_pars)

    # u_prof = calculator.u_prof(krng)

    # plt.plot(krng, u_prof)
    # plt.show()

    # P_Ve_perp_p1 = calculator.get_P_Ve_perp_p1(zrng, krng)
    # P_Ve_perp_p2 = calculator.get_P_Ve_perp_p2(zrng, krng)

    # plt.semilogx(krng, P_Ve_perp_p1, c='b')
    # plt.semilogx(krng, P_Ve_perp_p2, c='cyan')
    # plt.semilogx(krng, P_Ve_perp_p1 + P_Ve_perp_p2, c='r')
    # plt.axhline(0, c='k', ls='--')
    # plt.show()

    _ = calculator.get_P_Ve_perp_interpolate(zrng, krng)
    lrng = np.arange(100, 5001)
    Cl_perp = calculator.get_Cl_single_plane(zfix=0.3, lrng=lrng)
    plt.plot(lrng, Cl_perp, c='r')

    result = np.loadtxt("results/DTVoid_true_recon_kSZ_cl_test2.txt")
    # plt.plot(result[:,0], result[:,1], '-')
    plt.errorbar(result[:,0], result[:,1], result[:,2], fmt='ob', capsize=4)
    # plt.semilogy(result[:,0], -result[:,1], 'x')
    plt.axhline(0, c='k', ls='--')
    plt.ylim(-1e-6, 1e-6)
    # plt.yscale('log')
    plt.show()
    # plt.show()
    
