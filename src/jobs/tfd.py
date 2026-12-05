"""Build the static Thomas–Fermi–Dirac correction for a molecular crystal."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from threading import Lock, get_ident

import h5py
import numpy as np
from numpy.polynomial.legendre import leggauss
from pyscf import dft, gto, lib
from pyscf.data.nist import HARTREE2EV
from pyscf.gto.eval_gto import make_screen_index
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# Prefactors for the Thomas–Fermi kinetic and Dirac exchange contributions to the nonadditive potential.
TF_KINETIC = 0.5 * (3 * np.pi**2)**(2 / 3)
DIRAC_EXCHANGE = (3 / np.pi)**(1 / 3)


def read_monomers(path, labels, transitions):
    """
    Read the orbitals and amplitudes needed for D_otimes.

    # Arguments:
    - path::Path: The saved TD-DFT file.
    - labels::list[str]: The conformer labels in the dominant disorder group.
    - transitions::list[int]: The selected one-based transition indices.

    # Returns:
    - dict: Each conformer's molecule, MO coefficients and X and Y amplitudes.
    """
    monomers = {}
    with h5py.File(path) as results:
        for label in dict.fromkeys(labels):
            data = results[f'conformers/{label}']
            molecule = gto.M(atom=list(zip(data['atom_symbols'].asstr()[:], data['atom_coordinates'][:])),
                             basis=results.attrs['basis'], unit='bohr', verbose=0)
            # The rows of the saved orbital coefficients refer to this exact AO order.
            if molecule.ao_labels() != data['ao_labels'].asstr()[:].tolist():
                raise ValueError(f'{path}: the AO order differs for conformer {label}.')
            C_o = np.ascontiguousarray(np.real_if_close(np.asarray(data['C_o'], dtype=np.complex128)))
            C_v = np.real_if_close(np.asarray(data['C_v'], dtype=np.complex128))
            X = np.stack([data[f'X_state_{s}'][:] for s in transitions], dtype=np.complex128)
            Y = np.stack([data[f'Y_state_{s}'][:] for s in transitions], dtype=np.complex128)
            monomers[label] = molecule, C_o, C_v, np.real_if_close(X), np.real_if_close(Y)
    return monomers


def has_inversion_density(molecule, C_o):
    """
    Check whether inversion leaves the molecule's ground state electron density invariant.

    Inversion is about the saved molecular origin. With P the signed AO permutation,
    P T_gg P† = T_gg implies n_g(-r) = n_g(r), where T_gg = C_o C_o† per spin.
    An improper rotation R_i can then be replaced by the proper rotation -R_i for the same
    frozen density at fixed translation tau_i.

    # Arguments:
    - molecule::Mole: The molecule in its saved frame.
    - C_o::ndarray: Its occupied MO coefficients.

    # Returns:
    - bool: Whether inversion preserves the atoms and the ground-state AO density matrix.
    """
    positions = molecule.atom_coords()
    # A k-d tree finds the nearest original atom to each inverted coordinate -R_I.
    # Each inverted atom must land on an atom of the same element within 1e-8 bohr to count as symmetric.
    distances, atoms = cKDTree(positions).query(-positions)
    charges = molecule.atom_charges()
    # If the molecule isn't centrosymmetric, don't bother to go any further.
    if np.any(distances > 1e-8) or not np.array_equal(charges, charges[atoms]):
        return False

    # Inversion exchanges atomic centres and contributes a sign (-1)^l to each orbital.
    ao_slices = molecule.aoslice_by_atom()[:, 2:]
    # Map each AO to the corresponding AO on the matched atom.
    ao_images = np.concatenate([np.arange(start, stop) for start, stop in ao_slices[atoms]])
    l = np.array([molecule.bas_angular(shell) for shell in range(molecule.nbas)])
    parity = np.repeat(1 - 2 * (l % 2), np.diff(molecule.ao_loc_nr()))
    T_gg = C_o @ C_o.conj().T
    # Apply the permutation and parity signs on both AO indices.
    inverted = parity[:, None] * T_gg[np.ix_(ao_images, ao_images)] * parity[None, :]
    return np.max(np.abs(T_gg - inverted)) <= 1e-8 * max(1.0, np.max(np.abs(T_gg)))


def refine_neighbour_grid(positions, weights, nuclei):
    """
    Add quadrature points around neighbouring nuclei and reweight the original grid.

    The active molecule's grid can miss sharp peaks in v_otimes near neighbouring nuclei,
    where a diffuse excited orbital can still have appreciable density. Keep the original
    points in place and add 20 radial × 50 angular points around each neighbouring nucleus.

    Each sphere has radius R = min(1 bohr, 0.49 d_min), where d_min is the
    closest separation between nuclei. The spheres are disjoint. At a distance r from
    a nucleus, its grid carries the fraction p(r) = max(1 - (r/R)², 0)³ of the weight.
    The original grid carries 1 - p(r), so each region is counted once.

    # Arguments:
    - positions::ndarray: The molecular grid points, in bohr.
    - weights::ndarray: The molecular quadrature weights, in bohr cubed.
    - nuclei::ndarray: The neighbouring nuclear positions, in bohr.

    # Returns:
    - tuple: The updated molecular weights and the points and weights of one sphere centred at the origin.
    """
    # The k-d tree gives the closest nucleus to a point without testing every nucleus.
    tree = cKDTree(nuclei)
    # When querying at a nucleus, the first match is itself and the second gives its neighbour.
    distances = tree.query(nuclei, k=2)[0][:, 1]
    radius = min(1.0, 0.49 * distances.min())
    if radius <= 0:
        raise ValueError('The TFD environment contains coincident nuclei.')

    # The nuclear spheres do not overlap. Blend each sphere smoothly into the molecular grid.
    distance = tree.query(positions)[0]
    weights = weights * (1 - np.maximum(1 - (distance / radius)**2, 0)**3)
    points, radial_weights = leggauss(20)
    radii = radius * (points + 1) / 2
    partition = (1 - (radii / radius)**2)**3
    # Map the radial rule to [0, R] and include r² dr dΩ. The Lebedev weights sum to one.
    radial_weights *= (radius / 2) * (4 * np.pi * radii**2) * partition
    angular = dft.gen_grid.MakeAngularGrid(50)
    nuclear_positions = (radii[:, None, None] * angular[None, :, :3]).reshape(-1, 3)
    nuclear_weights = (radial_weights[:, None] * angular[None, :, 3]).ravel()
    return weights, nuclear_positions, nuclear_weights


def tfd_potential(n_alpha, n_env, exchange):
    """
    Evaluate the nonadditive potential at the quadrature points.

    With n_tot = n_alpha + n_env,

        v_otimes = TF_KINETIC (n_tot^(2/3) - n_alpha^(2/3))
                 + exchange   (n_tot^(1/3) - n_alpha^(1/3)).

    The physical exchange coefficient is negative. The cutoff estimate uses
    its positive magnitude to bound the two contributions together.

    # Arguments:
    - n_alpha, n_env::ndarray: The active and neighbouring electron densities, in bohr⁻³.
    - exchange::float: The signed coefficient of the exchange term.

    # Returns:
    - ndarray: The potential at each point, in Hartree.
    """
    # Factor the difference of cubes to keep the potential accurate for small n_env.
    c_alpha = np.cbrt(n_alpha)
    c_tot = np.cbrt(n_alpha + n_env)
    # c_tot - c_alpha = n_env / (c_tot² + c_tot c_alpha + c_alpha²).
    denominator = c_tot**2 + c_tot * c_alpha + c_alpha**2
    difference = np.divide(n_env, denominator, out=np.zeros_like(n_env), where=denominator > 0)
    return difference * (TF_KINETIC * (c_tot + c_alpha) + exchange)


def screening_grid(molecule, C_o):
    """
    Sample one conformer's ground-state density on a small molecular grid.

    Use n_gamma(r) = 2 Σ_i |ψ_i(r)|² over the occupied spatial orbitals,
    with ψ_i(r) = Σ_μ C_μi φ_μ(r). The factor of two sums the spin-up and
    spin-down electrons in each occupied spatial orbital of the restricted ground state.

    # Arguments:
    - molecule::Mole: The molecule in its saved frame.
    - C_o::ndarray: Its occupied MO coefficients.

    # Returns:
    - tuple: The grid positions, weights and spin-summed electron density.
    """
    # Use six radial and fourteen angular points per atom for neighbour screening.
    grid = dft.gen_grid.Grids(molecule)
    grid.atom_grid = (6, 14)
    grid.prune = None
    grid.build()
    occupied = lib.dot(molecule.eval_gto('GTOval_sph', grid.coords), C_o)
    n_gamma = 2 * np.einsum('pi,pi->p', occupied.conj(), occupied).real
    return grid.coords, grid.weights, n_gamma


def response_coefficients(C_o, C_v, X, Y):
    """
    Factor the electron-plus-hole density used to screen neighbours.

    At each point the electron and hole matrices in the excitation basis are positive
    semidefinite. The trace of their sum bounds the operator norm of their difference.
    Only the diagonal state pairs enter this trace, with a factor of two for spin.

        T_response = 2 Σ_s (C_v B^(ss) C_v† + C_o A^(ss) C_o†).

    Factoring Re(T_response) = C_response C_responseᵀ lets us evaluate this
    density from one sum of squared orbital values at each grid point.
    The final contraction in contract_D_otimes uses all state pairs.

    # Arguments:
    - C_o, C_v::ndarray: The occupied and virtual MO coefficients.
    - X, Y::ndarray: The excitation and de-excitation amplitudes.

    # Returns:
    - ndarray: AO coefficients whose squared amplitudes sum to the spin-summed density.
    """
    n_o, n_v = X.shape[1:]
    X_o = X.transpose(1, 0, 2).reshape(n_o, -1)
    Y_o = Y.transpose(1, 0, 2).reshape(n_o, -1)
    X_v = X.reshape(-1, n_v)
    Y_v = Y.reshape(-1, n_v)
    A = X_o.conj() @ X_o.T + Y_o @ Y_o.conj().T
    B = X_v.T @ X_v.conj() + Y_v.conj().T @ Y_v
    # Add the electron and hole densities so that they cannot cancel in the cutoff estimate.
    T = 2 * (C_o @ A @ C_o.conj().T + C_v @ B @ C_v.conj().T)
    # The AOs are real, so only the real symmetric part contributes to the density.
    occupations, coefficients = np.linalg.eigh(T.real)
    # The density matrix is positive semidefinite. Clip negative eigenvalues from round-off.
    return np.ascontiguousarray(coefficients * np.sqrt(np.maximum(occupations, 0)))


def neighbour_scores(molecule, C_o, C_response, neighbours, grids):
    """
    Estimate the contribution of each neighbouring density to the cutoff error.

    Let W_alpha be the sum of the electron and hole densities of the selected
    states. The score is b_alpha_gamma = ∫ W_alpha(r) v_bound(r) d³r,
    where v_bound uses n_gamma alone and the positive exchange coefficient.
    The sum of the exact integrals for omitted neighbours bounds the change
    in the site block in operator norm. The coarse quadrature estimates that sum.

    # Arguments:
    - molecule::Mole: The active molecule.
    - C_o, C_response::ndarray: Its occupied and electron-plus-hole density coefficients.
    - neighbours::list: Conformer labels with R_alpha_gamma and tau_alpha_gamma (bohr) in the active frame.
    - grids::dict: The ground-state screening grid for each conformer.

    # Returns:
    - ndarray: The positive estimate for each neighbour, in eV.
    """
    scores = np.empty(len(neighbours))
    for index, (label, R_alpha_gamma, tau_alpha_gamma) in enumerate(neighbours):
        u, weights, n_gamma = grids[label]
        # Place the neighbour's grid in the active frame before evaluating the active density.
        r = u @ R_alpha_gamma.T + tau_alpha_gamma
        ao = molecule.eval_gto('GTOval_sph', r)
        occupied = lib.dot(ao, C_o)
        n_alpha = 2 * np.einsum('pi,pi->p', occupied.conj(), occupied).real
        response = lib.dot(ao, C_response)
        n_response = np.einsum('pi,pi->p', response, response)

        # The increases of n^(1/3) and n^(2/3) are largest on the smallest background, n_alpha.
        # Add the magnitudes of the kinetic and exchange increases for the error estimate.
        v_bound = tfd_potential(n_alpha, n_gamma, DIRAC_EXCHANGE)
        scores[index] = HARTREE2EV * np.dot(n_response, weights * v_bound)
    if not np.isfinite(scores).all():
        raise ValueError('The TFD neighbour scores contain a non-finite value.')
    return np.maximum(scores, 0)


def select_neighbours(distances, scores, tolerance, symmetry_tolerance):
    """
    Keep neighbours until the sum of the discarded scores fits the cutoff budget.

    For a group G of equal-distance neighbours, rank by Σ_(γ∈G) b_alpha_gamma / |G|
    and charge the full sum Σ_(γ∈G) b_alpha_gamma to the budget if G is omitted.

    # Arguments:
    - distances::ndarray: The centre separations in bohr.
    - scores::ndarray: The estimated contributions in eV.
    - tolerance::float: The error budget in eV for the neighbours in the search sphere.
    - symmetry_tolerance::float: The distance tolerance for equivalent images, in bohr.

    # Returns:
    - tuple: The retained neighbour indices and the sum of the discarded scores.
    """
    if not len(distances):
        return np.empty(0, dtype=int), 0.0
    order = np.argsort(distances, kind='stable')
    # Keep tied distances together so that symmetry-related neighbours receive the same treatment.
    starts = np.r_[0, np.flatnonzero(np.diff(distances[order]) > symmetry_tolerance) + 1]
    sizes = np.diff(starts, append=len(order))
    group_scores = np.add.reduceat(scores[order], starts)
    # Discard the least important groups per molecule first, including weakly overlapping close ones.
    groups = np.argsort(group_scores / sizes, kind='stable')
    omitted = np.cumsum(group_scores[groups])
    n_omitted = np.searchsorted(omitted, tolerance, side='right')
    keep_groups = np.ones(len(groups), dtype=bool)
    keep_groups[groups[:n_omitted]] = False
    kept = np.sort(order[np.repeat(keep_groups, sizes)])
    return kept, omitted[n_omitted - 1] if n_omitted else 0.0


def screening_range(monomers, n_transitions, tolerance):
    """
    Estimate the range of the density overlap from the Gaussian basis.

    For the smallest primitive exponent a, the Gaussian part of the overlap
    decays as exp(-a d²/2) with the separation d between the two AO centres.
    The initial range is 2 r_max + sqrt(2 max(1, log(E_scale / tolerance)) / a),
    where r_max is the largest nuclear extent and E_scale is 2 n_transitions
    Hartree expressed in eV. The actual density scores are used to check the outer shell.

    # Arguments:
    - monomers::dict: The saved molecules, orbitals and amplitudes.
    - n_transitions::int: The number of selected excited states.
    - tolerance::float: The cutoff error budget in eV.

    # Returns:
    - float: The initial search range in bohr, including the sizes of the two molecules.
    """
    exponent = np.inf
    extent = 0.0
    for molecule, *_ in monomers.values():
        exponent = min(exponent, min(np.min(molecule.bas_exp(shell)) for shell in range(molecule.nbas)))
        extent = max(extent, np.max(np.linalg.norm(molecule.atom_coords(), axis=1)))
    # The slowest product combines an active density and the cube root of a neighbour density.
    # Their Gaussian exponents are 2a and 2a/3, which gives a/2 for the decay with separation.
    log_ratio = np.log(2 * n_transitions * HARTREE2EV) - np.log(tolerance)
    return 2 * extent + np.sqrt(max(1.0, log_ratio) / (0.5 * exponent))


def neighbour_images(labels, tau_i, R_i, inversion_symmetric, active, lattice, inverse_lattice,
                     radius, inner_radius=0.0):
    """
    Find the neighbours in a sphere or shell, in the active molecule's frame.

    For alpha = (0, A_i) and gamma = (R_cell, C_k), the image map is
    Lambda_k(R_cell) u = R_k u + tau_k + R_cell, where R_cell is the lattice translation.
    In the frame of alpha, the neighbour coordinate u maps to
    r = R_alpha_gamma u + tau_alpha_gamma, with

        R_alpha_gamma = R_i^(-1) R_k,
        tau_alpha_gamma = R_i^(-1) (tau_k + R_cell - tau_i).

    For an inversion-symmetric neighbour density, use the proper part of R_alpha_gamma
    at the same tau_alpha_gamma.

    # Arguments:
    - labels::list[str]: The conformer labels of the molecular images.
    - tau_i::ndarray: The translations of the molecular images within the reference cell, in bohr.
    - R_i::ndarray: The rotation matrices of the molecular images.
    - inversion_symmetric::dict: Whether each conformer's density has inversion symmetry.
    - active::int: The index of the active image in the reference cell.
    - lattice, inverse_lattice::ndarray: The lattice in bohr and its inverse.
    - radius, inner_radius::float: The outer and inner centre separations in bohr.

    # Returns:
    - list: The conformer label, R_alpha_gamma and tau_alpha_gamma of each neighbour.
    """
    delta_tau_i = tau_i - tau_i[active]
    # Use the reciprocal spacings to bound the lattice translations R_cells, including in skewed cells.
    # A Cartesian sphere of radius r spans ±r |b_i| in fractional coordinate i.
    span = np.max(np.abs(delta_tau_i @ inverse_lattice), axis=0)
    limits = np.ceil(radius * np.linalg.norm(inverse_lattice, axis=0) + span).astype(int)
    R_cells = np.array(list(product(*(range(-n, n + 1) for n in limits)))) @ lattice
    neighbours = []
    R_alpha_inv = R_i[active].T
    for k, label in enumerate(labels):
        d_gamma_alpha = delta_tau_i[k] + R_cells
        distance_sq = np.einsum('ij,ij->i', d_gamma_alpha, d_gamma_alpha)
        inside = distance_sq <= radius**2 * (1 + 1e-12)
        if inner_radius > 0:
            inside &= distance_sq > inner_radius**2 * (1 + 1e-12)
        elif k == active:
            # Exclude the active molecule in the reference cell and keep its periodic images.
            inside &= distance_sq > 0
        R_alpha_gamma = R_alpha_inv @ R_i[k]
        if inversion_symmetric[label]:
            # An improper R_alpha_gamma and its negative give u and -u at fixed tau_alpha_gamma.
            # The inversion check guarantees that they give the same frozen neighbour density.
            R_alpha_gamma *= np.sign(np.linalg.det(R_alpha_gamma))
        for tau_alpha_gamma in d_gamma_alpha[inside] @ R_alpha_inv.T:
            neighbours.append((label, R_alpha_gamma, tau_alpha_gamma))
    return neighbours


def integrate_V_otimes(molecule, C_o, environment, grid_level):
    """
    Integrate the nonadditive kinetic and exchange potential in the active molecule's AO basis.

    (V_otimes)_νμ = ∫ φ_ν*(r) v_otimes(r) φ_μ(r) d³r, with real spherical AOs.
    Use the total neighbour density n_env = Σ_γ n_gamma before evaluating v_otimes.

    # Arguments:
    - molecule::Mole: The active molecule.
    - C_o::ndarray: Its occupied MO coefficients.
    - environment::list: Neighbouring molecules, occupied coefficients, R_alpha_gamma and tau_alpha_gamma (bohr).
    - grid_level::int: The PySCF molecular quadrature level.

    # Returns:
    - ndarray: The AO matrix V_otimes, in Hartree.
    """
    grid = dft.gen_grid.Grids(molecule)
    grid.level = grid_level
    grid.build()
    nuclei = np.concatenate([neighbour.atom_coords() @ R_alpha_gamma.T + tau_alpha_gamma
                             for neighbour, _, R_alpha_gamma, tau_alpha_gamma in environment])
    weights, nuclear_positions, nuclear_weights = refine_neighbour_grid(grid.coords, grid.weights, nuclei)
    V_otimes = np.zeros((molecule.nao, molecule.nao))
    neighbours = dict.fromkeys(neighbour for neighbour, _, _, _ in environment)
    ao_locations = {neighbour: neighbour.ao_loc_nr() for neighbour in neighbours}
    # Record which Gaussian shell supplies each AO column for the shell screening below.
    ao_shells = {neighbour: np.repeat(np.arange(neighbour.nbas), np.diff(locations))
                 for neighbour, locations in ao_locations.items()}
    ao_loc = molecule.ao_loc_nr()
    ao_cutoff = 1e-14

    # Each batch adds Φᵀ diag(w v_otimes) Φ and touches nothing else, so the batches run in parallel
    # with a matrix each, summed at the end. Keep OMP serial inside, since every batch calls BLAS.
    # The integration stops scaling well before 32 threads, so cap it.
    n_workers = max(1, min(lib.num_threads(), 32))
    buffers = {}
    buffers_lock = Lock()

    def buffer_of_thread():
        with buffers_lock:
            return buffers.setdefault(get_ident(), np.zeros((molecule.nao, molecule.nao)))

    def accumulate(bounds):
        start, stop = bounds
        r, w = positions[start:stop], weights[start:stop]
        ao = molecule.eval_gto('GTOval_sph', r, ao_loc=ao_loc, cutoff=ao_cutoff)
        # Points with negligible active AO weight contribute negligibly to the AO matrix.
        keep = np.einsum('pi,pi->p', ao, ao) > 1e-20
        if not keep.any():
            return
        if not keep.all():
            r, w, ao = r[keep], w[keep], ao[keep]

        # Sum the spin-summed densities before taking the fractional powers.
        # The neighbour scores are only used to choose which densities enter this sum.
        occupied = lib.dot(ao, C_o)
        n_alpha = 2 * np.einsum('pi,pi->p', occupied.conj(), occupied).real
        n_env = np.zeros_like(n_alpha)
        for neighbour, C_o_neighbour, R_alpha_gamma, tau_alpha_gamma in environment:
            # u = R_alpha_gamma^(-1) (r - tau_alpha_gamma) in the neighbour's saved AO frame.
            u = (r - tau_alpha_gamma) @ R_alpha_gamma
            screen = make_screen_index(neighbour, u, cutoff=ao_cutoff)
            shells = screen.any(axis=0)
            if not shells.any():
                continue
            ao_neighbour = neighbour.eval_gto('GTOval_sph', u, non0tab=screen,
                                             ao_loc=ao_locations[neighbour])
            # Leave exactly screened shells out of the orbital contraction when most are zero.
            if 2 * shells.sum() < len(shells):
                active_aos = shells[ao_shells[neighbour]]
                occupied = lib.dot(ao_neighbour[:, active_aos], C_o_neighbour[active_aos])
            else:
                occupied = lib.dot(ao_neighbour, C_o_neighbour)
            n_env += 2 * np.einsum('pi,pi->p', occupied.conj(), occupied).real

        v_otimes = tfd_potential(n_alpha, n_env, -DIRAC_EXCHANGE)
        # Add Φᵀ diag(w v_otimes) Φ, with Φ[p, μ] = φ_μ(r_p) for this batch.
        lib.ddot(ao.T, (w * v_otimes)[:, None] * ao, c=buffer_of_thread(), beta=1.0)

    # Keep only one expanded nuclear grid in memory, sized so that every worker gets batches.
    grids = [(grid.coords, weights)]
    for start, stop in lib.prange(0, len(nuclei), 8 * n_workers):
        # Each entry here holds centres, so the translated points can be made a batch at a time.
        grids.append((nuclei[start:stop], None))
    with lib.with_omp_threads(1), ThreadPoolExecutor(max_workers=n_workers) as pool:
        for positions, weights in grids:
            if weights is None:
                weights = np.tile(nuclear_weights, len(positions))
                positions = (positions[:, None, :] + nuclear_positions[None, :, :]).reshape(-1, 3)
            # Drained here, because the batches read the positions and weights rebound above.
            list(pool.map(accumulate, lib.prange(0, len(weights), 4096)))
    for buffer in buffers.values():
        V_otimes += buffer
    return V_otimes


def contract_D_otimes(V_otimes, C_o, C_v, X, Y):
    """
    Contract V_otimes with the ground-subtracted excitation densities.

    In Hartree, (D_otimes)_st = 2 Tr[V_otimes (T_σ^(ts) - δ_st T_σ^(gg))].
    The factor of two sums the two equal spin blocks. Projecting the potential
    into the occupied and virtual MO spaces gives the hole and electron terms.

    # Arguments:
    - V_otimes::ndarray: The AO potential, in Hartree.
    - C_o::ndarray: The occupied MO coefficients.
    - C_v::ndarray: The virtual MO coefficients.
    - X::ndarray: The excitation amplitudes of the selected states.
    - Y::ndarray: The de-excitation amplitudes of the selected states.

    # Returns:
    - ndarray: The real symmetric same-molecule block D_otimes, in eV.
    """
    V_o = C_o.conj().T @ V_otimes @ C_o
    V_v = C_v.conj().T @ V_otimes @ C_v
    n_transitions = len(X)
    # Contract in the MO basis to avoid building a separate AO matrix for every pair of states.
    # The excited electron sees the virtual potential and the hole removes the occupied potential.
    acted_X = (X @ V_v.T - V_o.T @ X).reshape(n_transitions, -1)
    acted_Y = (Y @ V_v - V_o @ Y).reshape(n_transitions, -1)
    D_otimes = 2 * HARTREE2EV * (X.reshape(n_transitions, -1).conj() @ acted_X.T
                                + Y.reshape(n_transitions, -1).conj() @ acted_Y.T)
    D_otimes = (D_otimes + D_otimes.conj().T) * 0.5
    if np.max(np.abs(D_otimes.imag)) > 1e-8 * max(1.0, np.max(np.abs(D_otimes.real))):
        raise ValueError('D_otimes has a significant imaginary part. The crystal solver uses real densities.')
    return D_otimes.real


def crystal_D_otimes(directory, transitions, cutoff, grid_level, *, cutoff_tol_eV=0.005, report=False):
    """
    Build D_otimes for the molecular images in the dominant disorder group.

    # Arguments:
    - directory::Path: The crystal result directory containing metadata and TD-DFT results.
    - transitions::list[int]: The selected one-based transition indices, in Hamiltonian order.
    - cutoff::float or None: The fixed neighbour centre separation, in Å, or None for screening.
    - grid_level::int: The PySCF molecular quadrature level.
    - cutoff_tol_eV::float: The estimated cutoff error allowed in each site block, in eV.
    - report::bool: Whether to print the selected neighbour counts and ranges.

    # Returns:
    - ndarray: D_otimes in eV, indexed by molecular image and the two transition indices.
    """
    metadata = json.loads((directory / 'crystal_metadata.json').read_text())
    group = next(group for group in metadata['disorder_groups']
                 if str(group['group']) == str(metadata['dominant_group']))
    sites = group['molecules']
    labels = [site['conformer_label'] for site in sites]
    monomers = read_monomers(directory / 'td_dft.h5', labels, transitions)
    # The inversion check is only needed for the neighbour search, not the AO evaluation.
    inversion_symmetric = {label: has_inversion_density(molecule, C_o)
                           for label, (molecule, C_o, _, _, _) in monomers.items()}
    lattice = np.asarray(metadata['lattice']) / lib.param.BOHR
    tau_i = np.array([site['translation'] for site in sites]) / lib.param.BOHR
    # The quaternion stores the proper part of R_i. Restore any inversion using det_R_i.
    R_i = Rotation.from_quat([site['proper_quaternion'] for site in sites], scalar_first=True).as_matrix()
    det_R_i = np.sign([site['det_rotation'] for site in sites])
    R_i *= det_R_i[:, None, None]

    inverse_lattice = np.linalg.inv(lattice)
    if cutoff is None:
        grids = {label: screening_grid(molecule, C_o)
                 for label, (molecule, C_o, _, _, _) in monomers.items()}
        response = {label: response_coefficients(C_o, C_v, X, Y)
                    for label, (_, C_o, C_v, X, Y) in monomers.items()}
        # Leave a shell outside the Gaussian estimate and check the scores there before truncating.
        shell_width = 0.5 * np.cbrt(abs(np.linalg.det(lattice)) / len(sites))
        search_radius = screening_range(monomers, len(transitions), cutoff_tol_eV) + shell_width
        symmetry_tolerance = max(1e-8, metadata.get('symmetry_tolerance', 0.0) / lib.param.BOHR)
        # Reserve one quarter of the budget for the estimate at the edge of the search sphere.
        outer_tolerance = cutoff_tol_eV / 4
    else:
        search_radius = cutoff / lib.param.BOHR
    D_otimes = np.zeros((len(sites), len(transitions), len(transitions)))
    equivalent_environments = {}
    for active, label in enumerate(labels):
        neighbours = neighbour_images(labels, tau_i, R_i, inversion_symmetric, active,
                                      lattice, inverse_lattice, search_radius)

        # Reuse the block if the active monomer and all R_alpha_gamma and tau_alpha_gamma agree.
        key = label, tuple(sorted((name, *R_alpha_gamma.ravel().round(10), *tau_alpha_gamma.round(10))
                                  for name, R_alpha_gamma, tau_alpha_gamma in neighbours))
        if key not in equivalent_environments:
            molecule, C_o, C_v, X, Y = monomers[label]
            if cutoff is None:
                radius = search_radius
                C_response = response[label]
                scores = neighbour_scores(molecule, C_o, C_response, neighbours, grids)
                distances = np.array([np.linalg.norm(tau_alpha_gamma) for _, _, tau_alpha_gamma in neighbours])
                outer_score = scores[distances > radius - shell_width].sum()
                while outer_score > outer_tolerance:
                    # Keep the scores already computed and evaluate only the next shell.
                    shell = neighbour_images(labels, tau_i, R_i, inversion_symmetric, active,
                                             lattice, inverse_lattice, radius + shell_width, radius)
                    shell_scores = neighbour_scores(molecule, C_o, C_response, shell, grids)
                    neighbours.extend(shell)
                    scores = np.concatenate((scores, shell_scores))
                    outer_score = shell_scores.sum()
                    radius += shell_width
                distances = np.array([np.linalg.norm(tau_alpha_gamma) for _, _, tau_alpha_gamma in neighbours])
                kept, omitted = select_neighbours(distances, scores, cutoff_tol_eV - outer_tolerance,
                                                  symmetry_tolerance)
                neighbours = [neighbours[index] for index in kept]
                if report:
                    farthest = distances[kept].max(initial=0) * lib.param.BOHR
                    print(f'  TFD image {active + 1}: {len(kept)} neighbours to {farthest:.2f} Å, '
                          f'estimated cutoff error {1e3 * (omitted + outer_score):.3g} meV', flush=True)
            environment = [(monomers[name][0], monomers[name][1], R_alpha_gamma, tau_alpha_gamma)
                           for name, R_alpha_gamma, tau_alpha_gamma in neighbours]
            if environment:
                V_otimes = integrate_V_otimes(molecule, C_o, environment, grid_level)
                equivalent_environments[key] = contract_D_otimes(V_otimes, C_o, C_v, X, Y)
            else:
                equivalent_environments[key] = np.zeros_like(D_otimes[active])
        D_otimes[active] = equivalent_environments[key]
    if not np.isfinite(D_otimes).all():
        raise ValueError('D_otimes contains a non-finite value.')
    return D_otimes
