import kwant
import numpy as np
from scipy.sparse import diags, eye, kron, csr_matrix, identity, bmat, block_diag
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigh, qr
import time
import matplotlib.pyplot as plt
from pymablock import block_diagonalize
from Hamiltonian_mathematica_v2 import gso, dgso, ddgso, psi_new_basis



# ---------------------------------
# Parameters
# ---------------------------------
N           = 100 
Nband       = 10
hbar        = 1.05457e-34  # J*s
e_mass      = 9.11e-31  # kg
e0          = 1.602e-19
dim         = 1.602e-39    # dimensional scaling factor (from energy unit)
L           = 300

emax_V_um   = 7.00
N_E         = 21                                       # uniformly spaced fields
# Uniform grid plus the exact field used in the EDSR runs (6 V/um is not on
# the 0.35 V/um grid).
E_EXTRA_V_um = [6.0]
E_LIST_V_um = np.union1d(np.linspace(0, emax_V_um, N_E), E_EXTRA_V_um)   # V/um
Ef_list = E_LIST_V_um * 1e-4                   # V/Angstrom

# Field direction in the y-z plane, same convention as
# rashba_with_E_pymablock_kwant.py: theta measured from +z toward +y,
#   E = |E| (sin(theta) y_hat + cos(theta) z_hat)
#   theta = 0 -> E_z,  theta = 90 -> E_y
# Keys are used as labels and in the npz names (m_eff_E<key>).
FIELD_DIRECTIONS = {
    "y":        90.0,
    "z":         0.0,
    "th83.20":  83.2,
}

# Tolerance on the Kramers splitting of the kx^2 coefficient (eV A^2).
# By time reversal the kx^2 term has no sigma part, so the two eigenvalues
# of the 2x2 kx^2 block must coincide.
KRAMERS_TOL = 1e-6

# Tolerance handed to pymablock (eV). Its default 1e-12 is at the level of the
# eigsh eigenvector residuals. Neglecting a zeroth-order A-B coupling r changes
# the effective Hamiltonian only by ~ r^2 / Delta (Delta >~ 5 meV here), i.e.
# < 1e-17 eV for r = 1e-10 eV, and no energy difference or matrix element used
# in the calculation is anywhere near 1e-10.
PYMABLOCK_ATOL = 1e-10



Ny = Nz = N
print(f"\nBuilding system for N = {N}")


# ==================================================
# Calculate effective mass
# ==================================================

lat = kwant.lattice.square(norbs=Nband)

def make_system_from_block(block_function, kx, L):
    """
    Build transverse 2D nanowire system for a given Hamiltonian block.

    block_function can be:
        gso   : H(kx)
        dgso  : dH/dkx
        ddgso : d2H/dkx2
    """

    syst = kwant.Builder()
    a = L / (Ny + 1)

    block_cache = {}

    for dy in [-1, 0, 1]:
        for dz in [-1, 0, 1]:
            block_cache[(dy, dz)] = block_function(a, kx, dy, dz)

    # Onsite
    for y in range(Ny):
        for z in range(Nz):
            syst[lat(y, z)] = block_cache[(0, 0)]

    # Hoppings
    for dy in [-1, 0, 1]:
        for dz in [-1, 0, 1]:

            if dy == 0 and dz == 0:
                continue

            syst[kwant.builder.HoppingKind((dy, dz), lat, lat)] = block_cache[(dy, dz)]

    return syst.finalized()

def site_tags(fsyst):
    return np.array([s.tag for s in fsyst.sites], dtype=float)

def potential_diagonal(Ef, theta_deg, tags):
    """Electrostatic potential on the diagonal, in the finalized site order.

    E = Ef (sin(theta) y_hat + cos(theta) z_hat), V = -(E_y y + E_z z),
    identical to make_system() in rashba_with_E_pymablock_kwant.py.
    """
    a = L / (Ny + 1)
    theta = np.deg2rad(theta_deg)
    Ey, Ez = Ef * np.sin(theta), Ef * np.cos(theta)
    ypos = (tags[:, 0] + 1) * a - L / 2
    zpos = (tags[:, 1] + 1) * a - L / 2
    V = -(Ey * ypos + Ez * zpos)
    return np.repeat(V, Nband)




# ==================================================
# Build H0, dH/dkx, d2H/dkx2 at kx = 0
# ==================================================

print("\nBuilding H0, Hk, Hkk...")




syst_0  = make_system_from_block(gso,   0, L)
syst_d  = make_system_from_block(dgso,  0, L)
syst_dd = make_system_from_block(ddgso, 0, L)

# Field-independent pieces: build once
H_0_base = syst_0.hamiltonian_submatrix(sparse=True).tocsr()
H_d      = syst_d.hamiltonian_submatrix(sparse=True).tocsr()
H_dd     = syst_dd.hamiltonian_submatrix(sparse=True).tocsr()
tags_0   = site_tags(syst_0)

# Shift-invert target inside the valence/conduction gap (eV). The hole ground
# state is the highest valence level, which the field pushes up (to ~+0.05 eV
# at 7 V/um), so sigma=0 would pick a lower subband at large fields.
SIGMA_GAP = 0.12
N_SEARCH  = 8

m_eff_results   = {d: np.zeros(len(Ef_list)) for d in FIELD_DIRECTIONS}
kramers_split   = {d: np.zeros(len(Ef_list)) for d in FIELD_DIRECTIONS}   # c2[1] - c2[0]
pair_energies   = {d: np.zeros((len(Ef_list), 2)) for d in FIELD_DIRECTIONS}
eig_residual    = {d: np.zeros(len(Ef_list)) for d in FIELD_DIRECTIONS}   # max |(1-VV^dag) H0 V| (eV)

for direction, theta_deg in FIELD_DIRECTIONS.items():
    for iE, Ef in enumerate(Ef_list):
        print(f"\nCalculating effective mass for E_{direction} "
              f"(theta = {theta_deg:.2f} deg from z) = {Ef*1e4:.2f} V/um")

        # Potential must go on the diagonal as a sparse matrix (sparse + 1D array
        # broadcasts into a dense, non-Hermitian matrix).
        H_0 = (H_0_base + diags(potential_diagonal(Ef, theta_deg, tags_0))).tocsr()

        H_list_sparse = [H_0, H_d, 0.5 * H_dd]

        # Highest valence Kramers pair (hole ground state)
        evals, evecs = eigsh(H_0, k=N_SEARCH, sigma=SIGMA_GAP)
        order = np.argsort(evals)
        evals, evecs = evals[order], evecs[:, order]
        valence = np.where(evals < SIGMA_GAP)[0]
        if len(valence) < 2:
            raise RuntimeError(f"Fewer than 2 valence states found below sigma: {evals}")
        sel = valence[-2:]
        print("Eigenvalues near gap:", evals)
        print("Selected hole ground-state pair:", evals[sel])
        evecs_ortho, _ = qr(evecs[:, sel], mode="economic")
        # Make H0 exactly diagonal inside the Kramers pair (harmless hygiene;
        # the kx^2 coefficient is basis independent).
        H0_AA = evecs_ortho.conj().T @ (H_0 @ evecs_ortho)
        _, U_AA = eigh(0.5 * (H0_AA + H0_AA.conj().T))
        evecs_ortho = evecs_ortho @ U_AA

        # Eigenvector residual. Pymablock's implicit mode checks that the
        # zeroth-order A-B block V^dag H0 (1 - V V^dag) is zero elementwise to
        # within atol; that block is exactly this residual. eigsh vectors have
        # residuals at the 1e-12 eV level, so the default atol = 1e-12 fails at
        # random points ("off-diagonal elements ... must be zero").
        H0V = H_0 @ evecs_ortho
        resid = H0V - evecs_ortho @ (evecs_ortho.conj().T @ H0V)
        max_resid = np.max(np.abs(resid))
        eig_residual[direction][iE] = max_resid
        print(f"Max eigenvector residual |(1-VV^dag) H0 V|: {max_resid:.3e} eV")
        if max_resid > PYMABLOCK_ATOL:
            raise RuntimeError(f"Eigenvector residual {max_resid:.3e} eV exceeds "
                               f"PYMABLOCK_ATOL = {PYMABLOCK_ATOL:.1e} eV")

        Heff_coeffs, *_ = block_diagonalize(
            H_list_sparse,
            subspace_eigenvectors=[evecs_ortho],
            atol=PYMABLOCK_ATOL,
        )

        # ---------------------------------------------
        #           calculate effective mass
        # ---------------------------------------------
        # kx^2 coefficient = 2nd order in H_d + 1st order in H_dd/2  (2x2 block)
        c2 = np.asarray(Heff_coeffs[(0, 0, 2, 0)] + Heff_coeffs[(0, 0, 0, 1)])
        c2 = np.linalg.eigvalsh(0.5 * (c2 + c2.conj().T))   # Kramers pair -> degenerate
        m_eff_ratio = hbar**2 / (2 * np.mean(c2) * dim) / e_mass
        m_eff_results[direction][iE] = m_eff_ratio
        kramers_split[direction][iE] = c2[1] - c2[0]
        pair_energies[direction][iE] = evals[sel]
        print(f"kx^2 coefficients (eV A^2): {c2}")
        print(f"Kramers splitting of kx^2 coefficient: {c2[1] - c2[0]:.3e} eV A^2")
        if abs(c2[1] - c2[0]) > KRAMERS_TOL:
            print("WARNING: kx^2 coefficient is not Kramers degenerate "
                  "(check state selection / convergence)")
        print(f"Effective mass : {m_eff_ratio:.6f} m0")

np.savez(f"effective_mass_vs_E_N{N}.npz", E_V_um=E_LIST_V_um,
         theta_deg=np.array(list(FIELD_DIRECTIONS.values())),
         directions=np.array(list(FIELD_DIRECTIONS.keys())),
         **{f"m_eff_E{d}": m_eff_results[d] for d in FIELD_DIRECTIONS},
         **{f"kramers_split_E{d}": kramers_split[d] for d in FIELD_DIRECTIONS},
         **{f"pair_energies_E{d}": pair_energies[d] for d in FIELD_DIRECTIONS},
         **{f"eig_residual_E{d}": eig_residual[d] for d in FIELD_DIRECTIONS})

# Values at the EDSR field
i6 = np.argmin(np.abs(E_LIST_V_um - 6.0))
print(f"\nEffective mass at E = {E_LIST_V_um[i6]:.2f} V/um:")
for direction, theta_deg in FIELD_DIRECTIONS.items():
    m6 = m_eff_results[direction][i6]
    A6 = hbar**2 / (2 * abs(m6) * e_mass * dim)            # eV A^2
    print(f"  {direction:>8s} (theta = {theta_deg:5.1f} deg): "
          f"|m_x| = {abs(m6):.5f} m0, A_h = {A6:.3f} eV A^2")


# ==================================================
# Plot m_x vs electric field
# ==================================================
# Hole band curvature is negative, so m_x < 0; plot the magnitude.

fig, ax = plt.subplots(figsize=(5, 3.8))
markers = {"y": "o", "z": "s"}
for direction, theta_deg in FIELD_DIRECTIONS.items():
    if direction in ("y", "z"):
        label = rf"$E_{direction}$"
    else:
        label = rf"$\theta_E = {theta_deg:g}^\circ$"
    ax.plot(E_LIST_V_um, np.abs(m_eff_results[direction]),
            marker=markers.get(direction, "^"), ms=4, lw=1.5,
            label=label)

ax.set_xlabel(r"$E$ (V/$\mu$m)")
ax.set_ylabel(r"$|m_x|\,/\,m_0$")
ax.set_title(f"Effective mass at $k_x=0$ (N = {N})")
ax.legend(frameon=False)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"effective_mass_vs_E_N{N}.png", dpi=300)
plt.show()
