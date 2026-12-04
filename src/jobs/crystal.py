import warnings

import numpy as np
from networkx.algorithms import isomorphism
from scipy.spatial.transform import Rotation
from pymatgen.analysis.dimensionality import get_structure_components
from pymatgen.analysis.local_env import JmolNN
from pymatgen.core import Molecule, Structure
from pymatgen.core.operations import SymmOp
from pymatgen.io.cif import CifParser, str2float
from pymatgen.symmetry.analyzer import PointGroupAnalyzer, SpacegroupAnalyzer

# How far an atom may sit from where it is expected and still count as the same atom, in Angstroms.
# This effectively determines what counts as different conformers.
SYMMETRY_TOLERANCE = 0.01  # Å

# Fractional coordinates this close to a cell face are treated as sitting on it when wrapping
# molecule centroids into the primary unit cell.
CELL_WRAP_TOLERANCE = 1.0e-8


def kabsch_rotation(x_ref, x_prime):
    """
    Compute the rotation matrix R that best maps x_ref onto x_prime (Kabsch algorithm).

    There's an exact version, but the SVD version is more numerically stable.
    This is just the Kabsch algorithm. It follows from:
    R x ~= x' (here it is exactly equal).
    The goal is to minimise ||R x - x'|| = Tr(x^T x) + Tr(x'^T x') - 2 Tr(x'^T R x),
    or equivalently maximise the last term Tr(x'^T R x) = Tr(R x x'^T).
    Define H = x x'^T, and perform an SVD, H = U S V^T, then also define M = V^T R U, which is orthogonal.
    Then we have to maximise Tr(M S) = sum_k S_{kk} M_{kk}, since S is diagonal.
    Since M is orthogonal, M_{kk} <= 1, and S_{kk} >= 0, the maximum is for the identity M = I.
    This tells us to solve V^T R U = I, which is equivalent to R = V U^T.

    Args:
        x_ref:   (3, N) array — reference coordinates (column vectors).
        x_prime: (3, N) array — coordinates to rotate onto the reference.

    Returns:
        R: (3, 3) rotation matrix such that R @ x_ref ~= x_prime.
    """
    H = x_ref @ x_prime.T
    U, _, Vt = np.linalg.svd(H)
    return Vt.T @ U.T


def parse_cif_structure(path):
    """
    Parse a CIF file into a pymatgen Structure object.

    # Arguments:
    - path::str: Path to the CIF file.

    # Returns:
    - structure::Structure: The parsed structure.
    """
    # Some older CIFs list symmetry-expanded atoms explicitly, such that applying symmetry ops
    # produces doubly-occupied sites (occupancy 2). Retrying with a higher
    # occupancy_tolerance lets pymatgen rescale those back to 1.0.
    for tol in (1.0, 2.1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parser = CifParser(path, occupancy_tolerance=tol)
                structures = parser.parse_structures(primitive=False)
            if structures:
                return structures[0]
        except ValueError:
            continue
    raise ValueError(f"Could not parse CIF: {path}")


def build_coordinate_list(atom_symbols, atom_coordinates):
    """
    Build the coordinate list format expected by the TD-DFT code.

    # Arguments:
    - atom_symbols::list: The atomic symbols.
    - atom_coordinates::list: The Cartesian coordinates in Angstroms.

    # Returns:
    - coordinates::list: List of atom symbols and their coordinates.
    """

    coordinates = []
    for symbol, coord in zip(atom_symbols, atom_coordinates):
        coordinates.append([symbol, coord[0], coord[1], coord[2]])

    return coordinates


def rotation_matrix_to_quaternion(rotation_matrix):
    """
    Convert a proper rotation matrix into a unit quaternion in scalar-first ordering.

    # Arguments:
    - rotation_matrix::np.ndarray: A proper 3x3 rotation matrix.

    # Returns:
    - q::list: The quaternion [w, x, y, z].
    """
    q = Rotation.from_matrix(rotation_matrix).as_quat()
    
    # Scipy returns [x, y, z, w], but we want it in the form [w, x, y, z].
    return [q[3], q[0], q[1], q[2]]             


def read_symmetry_operations(raw_block, structure):
    """
    Collect the crystal's symmetry operations, in Cartesian form.

    # Arguments:
    - raw_block::dict: The CIF block as parsed by pymatgen.
    - structure::Structure: The expanded structure.

    # Returns:
    - list[dict]: Each operation's Cartesian rotation and translation in Angstroms.
    """

    fractional = []
    for key in ("_symmetry_equiv_pos_as_xyz", "_space_group_symop_operation_xyz"):
        if key in raw_block:
            value = raw_block[key]
            strings = [value] if isinstance(value, str) else list(value)
            fractional += [SymmOp.from_xyz_str(s.strip().strip("'\"")) for s in strings]
            break

    try:
        analyzer = SpacegroupAnalyzer(structure, symprec=SYMMETRY_TOLERANCE)
        fractional += list(analyzer.get_symmetry_operations())
    except Exception as error:
        # Use the file, rather than the structure if it is unreadable.
        warnings.warn(f"Could not search {structure.formula} for symmetry operations, so only the "
                      f"ones the CIF states will be used: {error}")

    direct = structure.lattice.matrix  # Rows are a1, a2, a3.
    operations, seen = [], set()
    for operation in fractional:
        # Two operations differing by a lattice vector are the same operation.
        key = (tuple(np.round(operation.rotation_matrix, 4).ravel()),
               tuple(np.round(np.mod(operation.translation_vector, 1.0), 4)))
        if key in seen:
            continue
        seen.add(key)
        # The operation acts on fractional coordinates, the form factor code works in Cartesian.
        # With x_cart = Aᵀ x_frac, a fractional (P, p) becomes (Aᵀ P A⁻ᵀ, Aᵀ p).
        rotation = direct.T @ operation.rotation_matrix @ np.linalg.inv(direct.T)
        translation = direct.T @ operation.translation_vector
        operations.append({"rotation": rotation.tolist(),
                           "translation": translation.tolist()})
    return operations


def molecular_point_group(species, coordinates):
    """
    Find the rotations and reflections that map a molecule onto itself.

    # Arguments:
    - species::list: The element of each atom.
    - coordinates::ndarray: The atom positions about the molecule's centroid, in Angstroms.

    # Returns:
    - list: The 3x3 matrices of the molecule's point group.
    """

    molecule = Molecule(species, np.asarray(coordinates))
    analyzer = PointGroupAnalyzer(molecule, tolerance=SYMMETRY_TOLERANCE)
    matrices = []
    for operation in analyzer.get_symmetry_operations():
        rotation = np.asarray(operation.rotation_matrix)
        if not any(np.allclose(rotation, seen, atol=1.0e-6) for seen in matrices):
            matrices.append(rotation)
    return [matrix.tolist() for matrix in matrices]


def orientation_tolerance(coordinates):
    """
    Turn the atom tolerance into one on a rotation matrix, for this molecule's size.

    # Arguments:
    - coordinates::ndarray: The atom positions about the molecule's centroid, in Angstroms.

    # Returns:
    - float: The largest tolerable difference in a rotation matrix element.
    """

    radius = float(np.max(np.linalg.norm(np.asarray(coordinates), axis=1)))
    return SYMMETRY_TOLERANCE / max(radius, SYMMETRY_TOLERANCE)


def get_crystal_data(cif_path):
    """
    Parse a CIF and identify the distinct conformers and their images in the unit cell.

    # Arguments:
    - cif_path::str: Path to the CIF file.

    # Returns:
    - crystal_data::dict: Crystal data for the pipeline.
    """

    structure = parse_cif_structure(cif_path)

    # Read disorder groups from the raw CIF block and build a label -> group mapping.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw_block = next(iter(CifParser(cif_path).as_dict().values()))

    site_labels = raw_block["_atom_site_label"]
    site_disorder_groups = raw_block.get("_atom_site_disorder_group", ["."] * len(site_labels)) # Get the disorder group, or use "." if not present.
    site_occupancies = raw_block.get("_atom_site_occupancy", ["1"] * len(site_labels)) # Get the occupancy, or use 1 if not present.
    label_to_group = dict(zip(site_labels, site_disorder_groups))
    # Occupancies may carry a standard uncertainty, as in "0.823(11)", which float() rejects.
    group_to_occ = {g: str2float(o) for l, g, o in zip(site_labels, site_disorder_groups, site_occupancies) if g not in (".", "0")}

    # Tag each site in the fully-expanded structure with its disorder group via its label.
    site_groups = [label_to_group.get(site.label, ".") for site in structure]

    # Find the distinct non-trivial disorder groups.
    unique_disorder_groups = sorted(set(g for g in site_groups if g not in (".", "0"))) or [None]

    # Define the node matching function, which checks that the species are the same.
    node_match = lambda d1, d2: str(d1.get("specie", "")) == str(d2.get("specie", ""))

    conformer_coordinates = {}  # This has structure label:reference_coords,  with reference coords and array of shape (N,3), centred at the origin.
    conformer_species = {}  # This has structure label:element_strings.
    conformer_graphs = {}  # This has structure label:molecule Graph, and is used for isomorphism matching.
    next_label_ord = [ord("A")]  # Ord maps unicode to a number, e.g. "A -> 1, B -> 2". Not actually 1 or 2, but for illustration purposes.

    def next_label():
        # Increment the label and turn it into a character.
        label = chr(next_label_ord[0])
        next_label_ord[0] += 1
        return label

    nn = JmolNN()
    disorder_groups = []

    for group in unique_disorder_groups:
        # Build filtered lists for each disorder group.
        # This includes the omnipresent (group "." or "0") and this specific group's atoms.
        filtered_coordinates_list = []
        filtered_species_list = []

        for site, site_group in zip(structure, site_groups):
            if site_group in (".", "0") or site_group == group:
                filtered_coordinates_list.append(site.coords)
                filtered_species_list.append(list(site.species.as_dict().keys())[0])

        # Now we find the individual molecules. First create a new structure with only the relevant sites.
        group_structure = Structure(
            lattice = structure.lattice,
            species = filtered_species_list,
            coords  = filtered_coordinates_list,
            coords_are_cartesian = True,
        )
        bond_structure = nn.get_bonded_structure(group_structure)

        # Break this up into molecules.
        # e.g. components[0]["molecule_graph"].molecule.sites contains all of the stuff in the first molecule.
        components = get_structure_components(bond_structure, inc_site_ids=True, inc_molecule_graph=True)

        group_molecules = []

        # Loop over molecules.
        for component in components:
            mol_graph = component["molecule_graph"]

            # Loop over sites in each molecule to extract coordinates and species.
            mol_coordinates = []
            mol_species = []
            sites = mol_graph.molecule.sites

            for site in sites:
                # Get the element. Should only be one in the dict.
                site_dict = site.species.as_dict()
                element = list(site_dict.keys())[0]

                mol_coordinates.append(site.coords)
                mol_species.append(element)

            # Move the molecule to the origin without flattening it. The centroid we subtract here
            # is the translation vector tau_{A,i} mapping the reference monomer onto this image, so
            # keep it rather than throwing it away, as the crystal form factor needs it for the
            # exp(i q . tau) phases.
            mol_coordinates = np.array(mol_coordinates)
            mol_centroid = mol_coordinates.mean(axis=0)
            mol_coordinates = mol_coordinates - mol_centroid

            # Wrap tau into the primary unit cell. Splitting a molecule's position into "which cell"
            # and "where in the cell" is a convention, and shifting tau by a lattice vector R0
            # rescales its phase by exp(i k . R0), which is not 1. Pinning tau to fractional
            # coordinates in [0, 1) makes that split canonical, so the phases here and the lattice
            # sums in the Bloch Hamiltonian agree on which cell each molecule belongs to.
            # Snap fractional coordinates that land within numerical noise of a cell face, so a
            # centroid at -1e-16 wraps to 0 rather than to just under 1 (a whole lattice vector out).
            mol_fractional = np.mod(structure.lattice.get_fractional_coords(mol_centroid), 1.0)
            mol_fractional[np.isclose(mol_fractional, 1.0, atol=CELL_WRAP_TOLERANCE)] = 0.0
            mol_translation = structure.lattice.get_cartesian_coords(mol_fractional)

            # Check this molecule against each known conformer using graph matching + Kabsch. The
            # fit is scored by how far the worst atom lands from where the reference puts it, so
            # that it is the same measure of "same place" the symmetry tests use.
            best_label = None
            best_distance = np.inf
            best_R = None
            best_mapping = None

            for label, ref_coords in conformer_coordinates.items():
                mapper = isomorphism.GraphMatcher(conformer_graphs[label], mol_graph.graph.to_undirected(), node_match=node_match)

                if not mapper.is_isomorphic():
                    continue

                # Check each isomorphism, and pick the one that superimposes best.
                for mapping in mapper.isomorphisms_iter():
                    new_indices = [mapping[ref_idx] for ref_idx in range(len(mapping))]
                    x_prime = mol_coordinates[new_indices].T
                    x_ref = ref_coords.T
                    R = kabsch_rotation(x_ref, x_prime)
                    distance = np.max(np.linalg.norm(x_ref - R.T @ x_prime, axis=0))
                    if distance < best_distance:
                        best_distance = distance
                        best_R = R
                        best_label = label
                        best_mapping = new_indices

            # If the best match is above threshold, this is a new conformer.
            if best_distance >= SYMMETRY_TOLERANCE:
                best_label = next_label()
                conformer_coordinates[best_label] = mol_coordinates
                conformer_species[best_label] = mol_species
                conformer_graphs[best_label] = mol_graph.graph.to_undirected()
                best_R = np.eye(3) # The map is just the identity for the new conformer.
                best_mapping = list(range(len(mol_coordinates))) # And so is the atom ordering.

            # Find the proper rotation matrix for this conformer, and save the determinant for future reference.
            det_R = float(np.linalg.det(best_R))
            proper_rotation = det_R * best_R

            group_molecules.append({
                "conformer_label": best_label,
                "det_rotation": det_R,
                "proper_rotation": proper_rotation.tolist(),
                # tau_{A,i}, the translation from the cell origin to this image's centroid, in Angstroms.
                "translation": mol_translation.tolist(),
                # Maps reference conformer atom index -> this image's atom index. Not needed for the
                # form factor, which is a whole-molecule object, but the nuclear Z_I term in the
                # diagonal Frenkel correction needs to know which atom is which.
                "atom_mapping": [int(idx) for idx in best_mapping],
            })

        disorder_groups.append({
            "group": "1" if group is None else str(group),
            "occupancy": group_to_occ.get(group, 1.0),
            "molecules": group_molecules,
        })

    conformers = {}
    conformer_labels = list(conformer_coordinates)

    for label in conformer_labels:
        conformers[label] = {
            "atom_symbols": list(conformer_species[label]),
            "atom_coordinates": conformer_coordinates[label].tolist(),
            # A molecule's orientation only fixes it up to its own symmetry, so the crystal
            # symmetry search needs to know what that symmetry is.
            "point_group": molecular_point_group(conformer_species[label],
                                                 conformer_coordinates[label]),
            "orientation_tolerance": orientation_tolerance(conformer_coordinates[label]),
        }

    # The dominant disorder group is the one with the highest occupancy. For now the crystal
    # excitation treatment runs on this group alone, but we keep every group in the metadata so
    # that a proper (Monte Carlo) disorder treatment later has what it needs.
    dominant_group = max(disorder_groups, key=lambda g: g["occupancy"])["group"]

    crystal_data = {
        "cif_path": str(cif_path),
        "conformer_labels": conformer_labels,
        "conformers": conformers,
        # Rows are the direct lattice vectors a1, a2, a3 in Angstroms.
        "lattice": structure.lattice.matrix.tolist(),
        "dominant_group": dominant_group,
        "disorder_groups": disorder_groups,
        # The operations the CIF states, which is where the crystal symmetry comes from.
        "symmetry_operations": read_symmetry_operations(raw_block, structure),
    }

    return crystal_data


def build_crystal_metadata(crystal_data):
    """
    Build the minimal crystal metadata required to reconstruct the crystal later.
    Coordinates will be saved in the TD-DFT output, so no need to save them here.

    # Arguments:
    - crystal_data::dict: Crystal data returned by get_crystal_data.

    # Returns:
    - crystal_metadata::dict: The reduced crystal metadata for JSON output.
    """

    disorder_groups = []
    for disorder_group in crystal_data["disorder_groups"]:
        group_molecules = []
        
        # Write out the molecules in each disorder group.
        for molecule in disorder_group["molecules"]:
            group_molecules.append({
                "conformer_label": molecule["conformer_label"],
                "det_rotation": molecule["det_rotation"],
                "proper_quaternion": rotation_matrix_to_quaternion(molecule["proper_rotation"]),
                "translation": molecule["translation"],
                "atom_mapping": molecule["atom_mapping"],
            })

        # Append each disorder group.
        disorder_groups.append({
            "group": disorder_group["group"],
            "occupancy": disorder_group["occupancy"],
            "molecules": group_molecules,
        })

    crystal_metadata = {
        "conformer_labels": list(crystal_data["conformer_labels"]),
        "lattice": crystal_data["lattice"],  # Angstroms, rows are a1, a2, a3.
        "dominant_group": crystal_data["dominant_group"],
        "disorder_groups": disorder_groups,
        # Cartesian rotations and translations in Angstroms, read from the CIF.
        "symmetry_operations": crystal_data["symmetry_operations"],
        # Each conformer's own point group, as 3x3 Cartesian rotations.
        "point_groups": {label: crystal_data["conformers"][label]["point_group"]
                         for label in crystal_data["conformer_labels"]},
        # How far two orientations of one conformer may differ, given its size.
        "orientation_tolerances": {label: crystal_data["conformers"][label]["orientation_tolerance"]
                                   for label in crystal_data["conformer_labels"]},
        # How far an atom may sit from where it is expected, in Angstroms.
        "symmetry_tolerance": SYMMETRY_TOLERANCE,
    }

    return crystal_metadata
