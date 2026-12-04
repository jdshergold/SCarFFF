
from rdkit import Chem
from rdkit.Chem import AllChem, rdDistGeom
from pyscf import gto, dft
from pyscf.lib import logger
from pyscf.tools import cubegen
from pyscf.geomopt.geometric_solver import optimize
import plotly.graph_objects as go
import h5py
import numpy as np
import os
import psutil
import warnings
from contextlib import redirect_stdout, redirect_stderr
from time import perf_counter

from .output import print_stage_timings


# Atomic numbers for elements up to Mo, used for weighting when flattening molecule.
ATOMIC_NUMBERS = {
    "H": 1,
    "He": 2,
    "Li": 3,
    "Be": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Ne": 10,
    "Na": 11,
    "Mg": 12,
    "Al": 13,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Ar": 18,
    "K": 19,
    "Ca": 20,
    "Sc": 21,
    "Ti": 22,
    "V": 23,
    "Cr": 24,
    "Mn": 25,
    "Fe": 26,
    "Co": 27,
    "Ni": 28,
    "Cu": 29,
    "Zn": 30,
    "Ga": 31,
    "Ge": 32,
    "As": 33,
    "Se": 34,
    "Br": 35,
    "Kr": 36,
    "Rb": 37,
    "Sr": 38,
    "Y": 39,
    "Zr": 40,
    "Nb": 41,
    "Mo": 42,
}

BOHR_TO_ANGSTROM = 0.529177210903

def get_rdkit_optimised_geometry(smiles="C1=CC=CC=C1", n_top=5, energy_thresh=0.1):
    """Use RDKit to generate quasi-optimal molecular geometry for a given SMILES string.

    # Arguments:
    - smiles::str: SMILES string representing the molecule (default: benzene).

    # Returns:
    - coordinates::list: List of atom symbols and their coordinates.
    - ring_indices::tuple: Tuple of ring atom indices (if any).
    """

    # Create molecule from SMILES string.
    molecule = Chem.MolFromSmiles(smiles)

    # Add hydrogen atoms.
    molecule = Chem.AddHs(molecule)

    # Set up embedding parameters with pruning to avoid conformers that are too similar.
    params = AllChem.ETKDGv3()
    params.randomSeed = 79911030
    params.numThreads = 0  # Use all threads.
    params.pruneRmsThresh = (
        0.3  # Drop any conformers that are the same to within 0.3 Angstrom.
    )

    # Generate the conformers.
    cids = AllChem.EmbedMultipleConfs(molecule, numConfs=30, params=params)

    # Check that we have at least one valid conformer, otherwise fall back to random coords and no basic knowledge.
    # This should hopefully only come up for very large or unusual molecules, such as fullerenes.
    if list(cids) == []:
        print("  Warning: no conformers generated. Retrying with relaxed parameters.", flush=True)
        params.useRandomCoords = True
        params.useBasicKnowledge = False
        params.useExpTorsionAnglePrefs = True
        params.useSmallRingTorsions = True
        cids = AllChem.EmbedMultipleConfs(molecule, numConfs=30, params=params)

    # Optimise all conformers with MMFF94, then greedily select up to n_top unique ones.
    # Two conformers are treated as duplicates if their energies are within energy_thresh kcal/mol.
    results = AllChem.MMFFOptimizeMoleculeConfs(molecule, numThreads=0, mmffVariant="MMFF94")

    energies = [res[1] for res in results]
    # First find n_top unique conformers with the lowest energies.
    selected_cids = []
    selected_energies = []
    for idx in np.argsort(energies):
        e = energies[int(idx)]
        if any(abs(e - se) < energy_thresh for se in selected_energies):
            continue
        selected_cids.append(int(cids[int(idx)]))
        selected_energies.append(e)
        if len(selected_cids) == n_top:
            break

    # Then store their coordinates.
    top_conformers = []
    for cid in selected_cids:
        conf = molecule.GetConformer(cid)
        coordinates = []
        for i in range(molecule.GetNumAtoms()):
            atom = molecule.GetAtomWithIdx(i)
            pos = conf.GetAtomPosition(i)
            coordinates.append([atom.GetSymbol(), pos.x, pos.y, pos.z])
        top_conformers.append(coordinates)

    # Get the ring information.
    ring_indices = molecule.GetRingInfo().AtomRings()

    return top_conformers, ring_indices

def get_dft_optimised_geometry(coords, basis="6-31g*", xc="b3lyp", use_gpu=False):
    """
    Use PySCF to generate optimised molecular geometry for a given SMILES string.

    # Arguments:
    - coords::list: List of atom symbols and their coordinates, which should already be optimised by RDKit.
    - basis::str: Basis set for the calculation (default: '6-31g*').
    - xc::str: Exchange-correlation functional to use (default: 'b3lyp').
    - use_gpu::bool: Whether to run the DFT calculation on a GPU (default: False).

    # Returns:
    - coordinates::list: List of atom symbols and their coordinates.
    """

    # Create the PySCF molecule.
    mol = create_pyscf_mol(coords, basis=basis)
    mf = dft.RKS(mol)
    mf.xc = xc
    mf = mf.density_fit()

    # Silence this part. It's very noisy. This includes error messages, which aren't actually errors from geometric.
    mf.verbose = 0
    mf.mol.verbose = 0

    print("  Optimising geometry with PySCF...", flush=True)
    if use_gpu:
        mf = mf.to_gpu()

    # Run the geometry optimisation. Be quiet.
    with open(os.devnull, "w") as devnull, redirect_stdout(devnull), redirect_stderr(devnull):
        mol_eq = optimize(mf)

    if use_gpu:
        mf = mf.to_cpu()
    
    # Extract the optimised coordinates and convert back to Angstrom from Bohr.
    # Note that PySCF returns coordinates in Bohr units, whereas RDKit uses Angstrom. This is why we don't convert the input coords/ones that do not use the DFT optimisation.
    coordinates = [[atom[0], atom[1][0] * BOHR_TO_ANGSTROM, atom[1][1] * BOHR_TO_ANGSTROM, atom[1][2] * BOHR_TO_ANGSTROM] for atom in mol_eq._atom]

    return coordinates


def flatten_molecule_ring(coordinates, ring_indices):
    """
    Flatten the molecule based on any rings. First find the vectors perpendicular to each ring plane,
    then rotate the average vector onto the z-axis. Then rotate the molecule such that the first principal
    direction in the xy-plane points along the x-axis.

    # Arguments:
    - coordinates::list: List of atom coordinates and their symbols.
    - ring_indices::tuple: Tuple of ring atom indices (if any).

    # Returns:
    - flattened_coordinates::list: List of flattened atom coordinates and their symbols.
    """

    # If no rings, just flatten based on whole molecule.
    if len(ring_indices) == 0:
        print("  Geometry: no rings found. Flattening the whole molecule.")
        return flatten_molecule(coordinates)

    # Separate the symbols and coordinates.
    symbols = [atom[0] for atom in coordinates]
    coordinates = np.array([[atom[1], atom[2], atom[3]] for atom in coordinates])
    weights = np.array([ATOMIC_NUMBERS[symbol] for symbol in symbols])

    centred_coords = coordinates - np.average(coordinates, axis=0, weights=weights)

    normals = []
    ring_weights = [
        sum(ATOMIC_NUMBERS[symbols[i]] for i in ring) for ring in ring_indices
    ]
    # Compute the normal vectors for each ring using PCA.
    for ring in ring_indices:
        ring_coords = centred_coords[np.array(ring)]
        cov_matrix = np.cov(ring_coords, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        # Sort eigenvalues and eigenvectors. The [::-1] ensures that they will be sorted in descending order.
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # The normal vector is the eigenvector corresponding to the smallest eigenvalue.
        normal = eigenvectors[:, -1]
        normals.append(normal)

    # Find the weighted average normal vector.
    avg_normal = np.average(normals, axis=0, weights=ring_weights)

    # Rotate the average normal vector onto the z-axis.
    rperp = np.sqrt(avg_normal[0] ** 2 + avg_normal[1] ** 2)  # rperp = sqrt(x^2 + y^2).
    r = np.sqrt(avg_normal[2] ** 2 + rperp**2)  # r = sqrt(z^2 + rperp^2).

    if rperp == 0:
        # The average normal vector is already parallel to the z-axis.
        R = np.eye(3)
    else:
        R = np.array(
            [
                [
                    avg_normal[0] * avg_normal[2] / (r * rperp),
                    avg_normal[1] * avg_normal[2] / (r * rperp),
                    -rperp / r,
                ],
                [-avg_normal[1] / rperp, avg_normal[0] / rperp, 0],
                [avg_normal[0] / r, avg_normal[1] / r, avg_normal[2] / r],
            ]
        )

    # Apply the rotation to the centred coordinates.
    rotated_coords = [R @ coord for coord in centred_coords]

    # Now find the principal directions in the xy-plane.
    rotated_coords = np.array(rotated_coords)
    cov_matrix = np.cov(rotated_coords[:, :2], rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    # Sort eigenvalues and eigenvectors. The [::-1] ensures that they will be sorted in descending order.
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    v1 = eigenvectors[:, 0]

    # Now find the matrix rotates the first principal direction onto the x-axis (but in 3D).
    r = np.sqrt(v1[0] ** 2 + v1[1] ** 2)  # r = sqrt(x1^2 + y1^2).

    if r == 0:
        # The first principal direction is already parallel to the x-axis.
        R2 = np.eye(3)
    else:
        R2 = np.array(
            [[v1[0] / r, v1[1] / r, 0], [-v1[1] / r, v1[0] / r, 0], [0, 0, 1]]
        )

    # Apply the second rotation to the rotated coordinates.
    flattened_coordinates = [R2 @ coord for coord in rotated_coords]
    flattened_coordinates = [
        [
            symbols[i],
            flattened_coordinates[i][0],
            flattened_coordinates[i][1],
            flattened_coordinates[i][2],
        ]
        for i in range(len(symbols))
    ]

    return flattened_coordinates


def flatten_molecule(coordinates):
    """
    Shift the mean of the molecule coordinates to the origin, and then rotate such that
    the first principal direction points along the x-axis, and the second principal direction
    points along the y-axis.

    # Arguments:
    - coordinates::list: List of atom coordinates and their symbols.

    # Returns:
    - flattened_coordinates::list: List of flattened atom coordinates and their symbols.
    """

    # Separate the symbols and coordinates.
    symbols = [atom[0] for atom in coordinates]
    coordinates = np.array([[atom[1], atom[2], atom[3]] for atom in coordinates])
    weights = np.array([ATOMIC_NUMBERS[symbol] for symbol in symbols])

    # Compute the weighted mean of the coordinates.
    mean = np.average(coordinates, axis=0, weights=weights)

    # Centre both the active coordinates and full set of coordinates.
    centred_coords = coordinates - mean

    # Compute the covariance matrix. Rowvar saves us transposing the input.
    cov_matrix = np.cov(centred_coords, rowvar=False)

    # Compute the eigenvalues and eigenvectors.
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    # Sort eigenvalues and eigenvectors. The [::-1] ensures that they will be sorted in descending order.
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Construct the matrix that rotates the first principal direction onto the x-axis.
    v1, v2 = eigenvectors[:, 0], eigenvectors[:, 1]

    rperp1 = np.sqrt(v1[1] ** 2 + v1[2] ** 2)  # rperp1 = sqrt(y1^2 + z1^2).
    r1 = np.sqrt(v1[0] ** 2 + rperp1**2)  # r1 = sqrt(x1^2 + rperp1^2).

    if rperp1 == 0:
        # The first principal direction is already parallel to the x-axis.
        R1 = np.eye(3)
    else:
        R1 = np.array(
            [
                [v1[0] / r1, v1[1] / r1, v1[2] / r1],
                [0, -v1[2] / rperp1, v1[1] / rperp1],
                [
                    rperp1 / r1,
                    -v1[0] * v1[1] / (r1 * rperp1),
                    -v1[0] * v1[2] / (r1 * rperp1),
                ],
            ]
        )

    # Apply the rotation R1 to the second principal direction.
    v2_rot = R1 @ v2
    rperp2 = np.sqrt(v2_rot[1] ** 2 + v2_rot[2] ** 2)  # rperp2 = sqrt(y2'^2 + z2'^2).

    # This now lives in the yz-plane. We just need to rotate about the x-axis to align it with y.
    R2 = np.array(
        [
            [1, 0, 0],
            [0, v2_rot[1] / rperp2, v2_rot[2] / rperp2],
            [0, -v2_rot[2] / rperp2, v2_rot[1] / rperp2],
        ]
    )

    # Find the combined rotation matrix.
    Rtot = R2 @ R1

    # Apply the rotation to the centred coordinates, and add back the symbols.
    flattened_coordinates = [Rtot @ coord for coord in centred_coords]
    flattened_coordinates = [
        [
            symbols[i],
            flattened_coordinates[i][0],
            flattened_coordinates[i][1],
            flattened_coordinates[i][2],
        ]
        for i in range(len(symbols))
    ]

    return flattened_coordinates

def plot_molecule_3d_interactive(coordinates, output_directory="."):
    """Save the atomic positions plot to an HTML file using Plotly.

    # Arguments:
    - coordinates::list: List of atom symbols and their coordinates.
    - output_directory::str: Directory path to save the plot (default: ".").
    """

    # Extract data.
    symbols = [atom[0] for atom in coordinates]
    x = [atom[1] for atom in coordinates]
    y = [atom[2] for atom in coordinates]
    z = [atom[3] for atom in coordinates]

    # Colour and size mapping.
    colours = ["black" if s == "C" else "lightgray" for s in symbols]
    sizes = [15 if s == "C" else 8 for s in symbols]

    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="markers+text",
                marker=dict(size=sizes, color=colours),
                text=symbols,
                textposition="middle right",
            )
        ]
    )

    fig.update_layout(
        title="Molecule",
        scene=dict(xaxis_title="X (Å)", yaxis_title="Y (Å)", zaxis_title="Z (Å)"),
    )

    fig.write_html(f"{output_directory}/molecule_3d.html")
    print(f"  Saved: {output_directory}/molecule_3d.html")


def get_max_memory_mb():
    # In a Slurm job, SLURM_MEM_PER_NODE is the allocated memory in MB — use 90% of it.
    slurm_mem = os.environ.get("SLURM_MEM_PER_NODE")
    if slurm_mem:
        return int(int(slurm_mem) * 0.9)
    # Otherwise use 80% of currently available system memory.
    return int(psutil.virtual_memory().available / 1024**2 * 0.8)


def free_gpu_memory():
    """Hand this calculation's device memory back before the next one starts."""
    
    import gc
    import cupy

    gc.collect()
    cupy.get_default_memory_pool().free_all_blocks()


def create_pyscf_mol(coordinates, basis="ccpvdz"):
    """Create a PySCF molecule object with the optimised geometry.

    # Arguments:
    - coordinates::list: List of atom symbols and their coordinates.
    - basis::str: Basis set for the calculation (default: 'ccpvdz').

    # Returns:
    - mol::Mole: The PySCF molecule object.
    """

    mol = gto.Mole()
    mol.verbose = logger.WARN
    mol.atom = coordinates
    mol.basis = basis
    mol.symmetry = False  # True
    mol.max_memory = get_max_memory_mb()
    mol.build()
    return mol


def print_excited_states(td):
    """Print information about excited states from TD-DFT calculation.

    # Arguments:
    - td::TDDFT: The TD-DFT object containing excited state information.
    """
    energies = np.asarray(td.e) * 27.211396  # Convert from Hartree to eV.
    print(f"  Excited state energies: {energies.min():.4f}–{energies.max():.4f} eV")


def calculate_excited_states(mol, nstates=10, xc="b3lyp", use_gpu=False, timings=None):
    """Run TD-DFT calculation to find excited states.

    # Arguments:
    - mol::Mole: The PySCF molecule object.
    - nstates::Int: The number of excited states to calculate (default: 10).
    - xc::str: Exchange-correlation functional to use (default: 'b3lyp').
    - use_gpu::bool: Whether to run the DFT and TD-DFT calculations on a GPU (default: False).
    - timings::list or None: Where to collect the DFT and TD-DFT elapsed times.
    """

    # First run DFT calculation.
    dft_started = perf_counter()
    if use_gpu:
        # Build the mean-field object on the GPU from the outset.
        from gpu4pyscf.dft import rks

        mf = rks.RKS(mol, xc=xc).density_fit()
    else:
        mf = dft.RKS(mol)
        mf.xc = xc
        mf = mf.density_fit()
    mf.verbose = logger.WARN

    print("  Computing ground state DFT...", flush=True)
    mf.kernel()

    # Check if SCF converged.
    if not mf.converged:
        print("  Failed: ground state DFT did not converge.", flush=True)
        if use_gpu:
            free_gpu_memory()
        return None, None
    if timings is not None:
        timings.append(('Ground state DFT', perf_counter() - dft_started))

    # Run TD-DFT calculation for excited states. Build it straight from the mean-field
    # object we just converged, so it is created on whichever device that ran on and
    # reuses the ground state's density-fitting integrals.
    tddft_started = perf_counter()
    td = mf.TDDFT()
    td.verbose = logger.WARN
    td.nstates = nstates

    if use_gpu:
        from gpu4pyscf.lib.cupy_helper import get_avail_mem

        # max_memory bounds the Davidson trial space, which gpu4pyscf keeps on the GPU, so
        # it has to be sized from the device and not from mol.max_memory's host figure.
        # Read here it already accounts for the ground state's resident integrals.
        td.max_memory = get_avail_mem() / 1024**2 * 0.25

    print("  Computing TD-DFT excited states...", flush=True)
    td.kernel()

    # Move back to CPU if GPU was used, now that only the amplitudes are still needed, and
    # release the device memory so the next conformer starts from a clean card.
    if use_gpu:
        td = td.to_cpu()
        mf = mf.to_cpu()
        free_gpu_memory()
    if timings is not None:
        timings.append(('TD-DFT', perf_counter() - tddft_started))

    # Print results.
    print_excited_states(td)

    return mf, td


def write_nto(mol, ID, wghts, nto):
    """Write out the dominant occupied/virtual NTO pair in cube format for visualization/portability.

    # Arguments:
    - mol::Mole: The PySCF molecule object.
    - ID::str: Identifier for the NTO pair.
    - wghts::np.ndarray: Weights of the NTOs.
    - nto::np.ndarray: NTO coefficients.
    """
    nocc = len(wghts)
    cubegen.orbital(mol, ID + "occ.cube", nto[:, 0])
    cubegen.orbital(mol, ID + "vir.cube", nto[:, nocc])


def get_xy(tdobj, state=1):
    """
    Returns the TD-DFT X and Y matrices in the MO basis for a given excited state.

    These are PySCF's matrices exactly as returned, i.e. the per-spin-channel
    X_alpha and Y_alpha. For the RKS singlets we use, X_alpha = X_beta, so PySCF
    only reports the common matrix, which is normalised to

        sum_ia (|X_ia|^2 - |Y_ia|^2) = 1/2,

    rather than the 1 you would get from summing both spin channels. We deliberately
    do NOT rescale here. Instead, SCarFFF carries the per-spin-channel matrices
    unmodified, and the factor of 2 for the two spin channels is applied later by
    whatever needs it. This avoids having to track how many powers of
    X and Y a given density carries.

    X and Y are kept separate rather than being combined into any TDMs.
    Building the density matrices is left to SCarFFF, as it depends on the
    density in question.

    # Arguments:
    - tdobj::TDDFT: The TD-DFT object containing excited state information.
    - state::int: The excited state to analyze (default: 1).

    # Returns:
    - X::np.ndarray: The excitation amplitudes, with shape (n_occupied, n_virtual).
    - Y::np.ndarray: The de-excitation amplitudes, with the same shape.
    """
    state_id = state - 1
    return tdobj.xy[state_id][0], tdobj.xy[state_id][1]


def select_conformer_by_dft_sp(conformers, basis="6-31g*", xc="b3lyp", use_gpu=False):
    """Run a DFT single-point on each conformer and return the one with the lowest energy.

    # Arguments:
    - conformers::list: List of conformer coordinate lists (each in [[symbol, x, y, z], ...] format).
    - basis::str: Basis set for the calculation.
    - xc::str: Exchange-correlation functional.
    - use_gpu::bool: Whether to run on GPU.

    # Returns:
    - coordinates::list: Coordinates of the lowest-energy conformer.
    """
    best_coords = None
    best_energy = float("inf")

    for i, coords in enumerate(conformers):
        print(f"  Ranking conformer {i + 1}/{len(conformers)} by DFT energy...", flush=True)
        mol = create_pyscf_mol(coords, basis=basis)
        mf = dft.RKS(mol)
        mf.xc = xc
        mf = mf.density_fit()
        mf.verbose = 0
        if use_gpu:
            mf = mf.to_gpu()
        mf.kernel()
        if use_gpu:
            mf = mf.to_cpu()
            free_gpu_memory()
        if mf.converged and mf.e_tot < best_energy:
            best_energy = mf.e_tot
            best_coords = coords

    if best_coords is None:
        print("  Warning: all DFT single-points failed to converge. Using the MMFF94 minimum. "
              "Further results may be unreliable.", flush=True)
        best_coords = conformers[0]

    return best_coords


def run_td_dft_analysis(
    smiles="C1=CC=CC=C1",
    basis="6-31g*",
    xc="b3lyp",
    nstates=5,
    output_directory=".",
    ring_flatten=True,
    use_gpu=False,
    dft_optimisation=False,
    precision="float64",
    plot_molecule_3d=False,
    filename="td_dft.h5",
):
    """Perform the TD-DFT analysis for a given molecule and save the results to an HDF5 file.

    Arguments:
        smiles::str: SMILES string representing the molecule (default: benzene).
        basis::str: Basis set for the calculation (default: '6-31g*').
        xc::str: Exchange-correlation functional to use (default: 'b3lyp').
        nstates::int: Number of states for the form factors. TD-DFT computes three extra states to avoid missing degenerate states (default: 5).
        output_directory::str: Directory path to save the results (default: '.').
        ring_flatten::bool: Whether to flatten based on just ring coordinates, or the whole molecule.
        dft_optimisation::bool: Whether to use DFT for geometry optimisation after RDKit (default: False).
        use_gpu::bool: Whether to run the DFT and TD-DFT calculations on a GPU (default: False).
        precision::str: Floating point precision to use when saving results ('float32' or 'float64').
        plot_molecule_3d::bool: Whether to generate the interactive 3D molecule plot (default: False).
        filename::str: The TD-DFT output filename.

    Returns:
        tuple: Contains coordinates, molecule object, mean-field object, TD-DFT object, and the (X, Y) pairs.
    """
    if nstates < 1:
        raise ValueError("nstates must be a positive integer.")

    geometry_started = perf_counter()
    geometry_times = []
    print("  Optimising geometry with RDKit...", flush=True)
    top_conformers, ring_indices = get_rdkit_optimised_geometry(smiles=smiles)
    geometry_times.append(('RDKit geometry', perf_counter() - geometry_started))

    if dft_optimisation:
        ranking_started = perf_counter()
        print(f"  Ranking {len(top_conformers)} conformers by DFT energy...", flush=True)
        coords0 = select_conformer_by_dft_sp(top_conformers, basis=basis, xc=xc, use_gpu=use_gpu)
        geometry_times.append(('Conformer ranking', perf_counter() - ranking_started))
        optimisation_started = perf_counter()
        coords = get_dft_optimised_geometry(coords0, basis=basis, xc=xc, use_gpu=use_gpu)
        geometry_times.append(('DFT geometry optimisation', perf_counter() - optimisation_started))
    else:
        coords = top_conformers[0]

    flatten_started = perf_counter()
    print("  Flattening molecule...", flush=True)
    if ring_flatten:
        coords = flatten_molecule_ring(coords, ring_indices=ring_indices)
    else:
        coords = flatten_molecule(coords)
    geometry_times.append(('Flattening', perf_counter() - flatten_started))

    if plot_molecule_3d:
        plot_molecule_3d_interactive(coords, output_directory)
    print_stage_timings('Geometry preparation', geometry_times, perf_counter() - geometry_started)

    return run_td_dft_analysis_from_coordinates(
        coordinates=coords,
        species=smiles,
        basis=basis,
        xc=xc,
        nstates=nstates,
        output_directory=output_directory,
        use_gpu=use_gpu,
        precision=precision,
        plot_molecule_3d=False,
        filename=filename,
    )


def run_td_dft_analysis_from_coordinates(
    coordinates,
    species="molecule",
    basis="6-31g*",
    xc="b3lyp",
    nstates=5,
    output_directory=".",
    use_gpu=False,
    precision="float64",
    plot_molecule_3d=False,
    filename="td_dft.h5",
    conformer=None,
):
    """Perform the TD-DFT analysis for a specified geometry and save the results to an HDF5 file.

    Arguments:
        coordinates::list: List of atom symbols and their coordinates.
        species::str: Label used to identify the system in the output HDF5 file.
        basis::str: Basis set for the calculation (default: '6-31g*').
        xc::str: Exchange-correlation functional to use (default: 'b3lyp').
        nstates::int: Number of states for the form factors. TD-DFT computes three extra states (default: 5).
        output_directory::str: Directory path to save the results (default: '.').
        use_gpu::bool: Whether to run the DFT and TD-DFT calculations on a GPU (default: False).
        precision::str: Floating point precision to use when saving results ('float32' or 'float64').
        plot_molecule_3d::bool: Whether to generate the interactive 3D molecule plot (default: False).
        filename::str: The TD-DFT output filename.
        conformer::str or None: The conformer label to save under, for a crystal whose conformers
            share one file. None saves a single molecule at the file's root.

    Returns:
        tuple: Contains coordinates, molecule object, mean-field object, TD-DFT object, and the (X, Y) pairs.
    """

    if nstates < 1:
        raise ValueError("nstates must be a positive integer.")

    started = perf_counter()
    stage_times = []
    print(f"\n  {species} · {xc} / {basis} · {'GPU' if use_gpu else 'CPU'}")
    mol = create_pyscf_mol(coordinates, basis=basis)

    if plot_molecule_3d:
        plot_molecule_3d_interactive(coordinates, output_directory)

    nstates_td_dft = nstates + 3
    print(f"  States: {nstates} saved + 3 buffer")
    mf, td = calculate_excited_states(mol, nstates=nstates_td_dft, xc=xc, use_gpu=use_gpu,
                                      timings=stage_times)
    if mf is None:
        raise ValueError("DFT calculation did not converge.")
    else:
        if len(td.e) < nstates_td_dft or len(td.xy) < nstates_td_dft:
            raise ValueError(
                f"TD-DFT returned {min(len(td.e), len(td.xy))} states; "
                f"{nstates_td_dft} are required for {nstates} form factors and the three-state buffer."
            )
        if not np.all(td.converged):
            raise ValueError("Not all requested TD-DFT states converged, including the three-state buffer.")
        print(f"  Convergence: ground state and all {nstates_td_dft} excited states converged")

    save_started = perf_counter()

    # Save amplitudes only for the states used in the form factors.
    mxXY = [get_xy(td, state=i + 1) for i in range(nstates)]

    # Find which MOs are occupied and which are virtual.
    occupations = mf.mo_occ
    occ_mask = occupations > 0

    # Extract the molecular orbital coefficients. We save these and X and Y rather than an
    # assembled density matrix, so that SCarFFF can build whichever density it needs.
    orbo = mf.mo_coeff[:, occ_mask]
    orbv = mf.mo_coeff[:, ~occ_mask]

    # Prepare data for saving to file.
    # PySCF stores mol._atom in Bohr, so these coordinates are in Bohr, not Angstroms.
    geometry = [[atom[0], atom[1][0], atom[1][1], atom[1][2]] for atom in mol._atom]
    ao_labels = [str(label) for label in mol.ao_labels()]
    # Save energies only for the states used in the form factors.
    energies = [float(energy * 27.211396) for energy in td.e[:nstates]]  # Convert Hartree to eV.

    # Extract the oscillator strengths.
    oscillator_strengths = np.array(
        td.oscillator_strength()[:nstates], dtype=float
    )

    # Set the output precision.
    precision = precision.lower()
    if precision not in ("float32", "float64"):
        raise ValueError(f"Unsupported precision {precision} specified. Suppported types are float32 and float64.")
    float_dtype = np.float32 if precision == "float32" else np.float64
    complex_dtype = np.complex64 if precision == "float32" else np.complex128

    # A single molecule is written to a temporary file and moved into place once it is whole. A
    # crystal's conformers share one file, so each is added to the file that is already there.
    output_file = os.path.join(output_directory, filename)
    temporary_file = output_file + ".tmp"
    target, mode = (temporary_file, "w") if conformer is None else (output_file, "a")
    with h5py.File(target, mode) as f:
        # The molecule's own datasets sit at the root for a single molecule, and in its own group
        # for one conformer of a crystal.
        if conformer is None:
            molecule = f
        else:
            # Start from nothing if this conformer was saved by an earlier run.
            if f"conformers/{conformer}" in f:
                del f[f"conformers/{conformer}"]
            molecule = f.create_group(f"conformers/{conformer}")

        # Store the molecule metadata as attributes.
        molecule.attrs["species"] = species
        f.attrs["basis"] = basis
        f.attrs["xc"] = xc
        f.attrs["nstates_td_dft"] = len(td.e)

        # Store the geometry.
        atom_symbols = [atom[0] for atom in geometry]
        atom_coords = np.array([[atom[1], atom[2], atom[3]] for atom in geometry], dtype=float_dtype)

        # Save the atom symbols and coordinates.
        dt = h5py.string_dtype(encoding="utf-8")
        molecule.create_dataset("atom_symbols", data=atom_symbols, dtype=dt)
        molecule.create_dataset("atom_coordinates", data=atom_coords).attrs["units"] = "bohr"

        # Store the AO labels.
        molecule.create_dataset("ao_labels", data=ao_labels, dtype=dt)

        # Store the transition energies in eV, and the oscillator strengths.
        molecule.create_dataset("Delta_E_eV", data=np.array(energies, dtype=float_dtype)).attrs["units"] = "eV"
        molecule.create_dataset("f_osc", data=np.asarray(oscillator_strengths, dtype=float_dtype))

        # Store the occupied and virtual MO coefficients, shared across all transitions.
        molecule.create_dataset("C_o", data=np.asarray(orbo, dtype=complex_dtype))
        molecule.create_dataset("C_v", data=np.asarray(orbv, dtype=complex_dtype))

        # Store the per-transition X and Y amplitudes.
        for i, (X, Y) in enumerate(mxXY):
            molecule.create_dataset(f"X_state_{i+1}", data=np.asarray(X, dtype=complex_dtype))
            molecule.create_dataset(f"Y_state_{i+1}", data=np.asarray(Y, dtype=complex_dtype))

    if conformer is None:
        os.replace(temporary_file, output_file)
    stage_times.append(('Extract amplitudes and save', perf_counter() - save_started))
    print_stage_timings('TD-DFT', stage_times, perf_counter() - started)
    print(f"  Saved-state energies: {min(energies):.4f}–{max(energies):.4f} eV")
    print(f"  Saved: {output_file}")

    return coordinates, mol, mf, td, mxXY

