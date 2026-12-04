"""
1D hole quantum dot: build the dot Hamiltonian and print its lowest 20 levels.
No magnetic field, no electric field (no Zeeman, no Rashba, no drive).

    H_dot = [Ev + A d^2/dx^2 - kappa x^2]  (x)  1_spin,   kappa = (hbar w)^2 / (4A)

For holes the dot states sit at the top of the valence band, so levels are
ordered from the highest energy downward. Analytic reference:
    E_n = Ev - hbar w (n + 1/2),  each level Kramers (spin) degenerate.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import eigsh

# ---------------------------------
# Parameters
# ---------------------------------
DATA_DIR   = os.path.dirname(os.path.abspath(__file__))
h_eVs      = 4.135667696e-15  # eV s
f_orb_GHz  = 100.0            # orbital confinement frequency
box_factor = 8.0              # box half-width in units of l0
Nx_list    = np.linspace(20, 400, 50).astype(int)  # grid sizes for convergence check
n_levels   = 20               # number of levels to print

# box-factor convergence: Nx held fixed, so dx = 2*box_factor*l0/(Nx_box+1) grows with the box
box_factor_list = np.linspace(1.0, 12.0, 45)  # box half-width in units of l0
Nx_box          = 400                         # fixed grid size for the box-factor sweep


def build_dot(Nx_spin, box_factor=box_factor):
    A_hole = float(np.load(os.path.join(DATA_DIR, "A_hole_data.npy")))  # eV A^2
    Ev = float(np.load(os.path.join(DATA_DIR, "band_edge.npy")))         # eV

    hbar_omega_eV = h_eVs * f_orb_GHz * 1e9
    A_abs = abs(A_hole)
    l0_A = np.sqrt(2.0 * A_abs / hbar_omega_eV)
    Lbox = 2.0 * box_factor * l0_A
    dx = Lbox / (Nx_spin + 1)
    x = (np.arange(Nx_spin) - Nx_spin // 2) * dx

    D2 = diags([np.ones(Nx_spin - 1), 
                -2.0 * np.ones(Nx_spin), 
                np.ones(Nx_spin - 1)],
               offsets=[-1, 0, 1], format="csr") / dx**2
    kappa = hbar_omega_eV**2 / (4.0 * A_abs)
    H_orb = Ev * eye(Nx_spin, format="csr") + A_hole * D2 + diags(-kappa * x**2, 0, format="csr")
    H_dot = kron(H_orb, eye(2, format="csr"), format="csr")

    return H_dot, Ev, hbar_omega_eV, l0_A, dx


def box_factor_convergence():
    print(f"\nBox-factor convergence at fixed Nx = {Nx_box}")

    E0 = np.empty(len(box_factor_list))
    for k, bf in enumerate(box_factor_list):
        H_dot, Ev, hbar_omega_eV, l0_A, dx = build_dot(Nx_box, bf)
        E = eigsh(H_dot, k=2, sigma=Ev, which="LM", return_eigenvectors=False)
        E0[k] = E.max()
        print(f"box_factor = {bf:6.3f}  dx = {dx:8.3f} A  E0 = {E0[k]:.10f} eV  "
              f"(Ev-E0)/hw = {(Ev - E0[k]) / hbar_omega_eV:.6f}")

    E0_exact = Ev - 0.5 * hbar_omega_eV
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(box_factor_list, E0 * 1e3, "o-", ms=4, label="numerical")
    ax.axhline(E0_exact * 1e3, color="k", ls="--", lw=1, label=r"$E_v - \hbar\omega/2$")
    ax.set_xlabel(r"box factor ($L_{box}/2$ in units of $l_0$)")
    ax.set_ylabel("ground-state energy (meV)")
    ax.set_title(f"Dot ground state vs box size ($f_{{orb}}$ = {f_orb_GHz:g} GHz, $N_x$ = {Nx_box})")
    ax.legend()
    fig.tight_layout()
    fig.savefig("convergence_box_factor_ground_state.png", dpi=200)
    print("Saved convergence_box_factor_ground_state.png")


def main():
    E0 = np.empty(len(Nx_list))
    for k, Nx in enumerate(Nx_list):
        H_dot, Ev, hbar_omega_eV, l0_A, dx = build_dot(Nx)
        E = eigsh(H_dot, k=n_levels, sigma=Ev, which="LM", return_eigenvectors=False)
        E = np.sort(E)[::-1]                               # highest (hole ground state) first
        E0[k] = E[0]
        print(f"Nx = {Nx:4d}  dx = {dx:8.3f} A  E0 = {E[0]:.10f} eV  "
              f"(Ev-E0)/hw = {(Ev - E[0]) / hbar_omega_eV:.6f}")

    E0_exact = Ev - 0.5 * hbar_omega_eV
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(Nx_list, E0 * 1e3, "o-", ms=4, label="numerical")
    ax.axhline(E0_exact * 1e3, color="k", ls="--", lw=1, label=r"$E_v - \hbar\omega/2$")
    ax.set_xlabel(r"$N_x$")
    ax.set_ylabel("ground-state energy (meV)")
    ax.set_title(f"Dot ground state vs grid size ($f_{{orb}}$ = {f_orb_GHz:g} GHz)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("convergence_Nx_ground_state.png", dpi=200)
    print("Saved convergence_Nx_ground_state.png")

    box_factor_convergence()
    plt.show()


if __name__ == "__main__":
    main()
