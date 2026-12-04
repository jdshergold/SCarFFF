# This script computes spherical form factors and the crystal response for a resolved job.

using HDF5
using CUDA
using JSON
using Quaternionic

# Import everything that we need from SCarFFF.
using StaticArrays
using SCarFFF: compute_cartesian_form_factor, compute_fft_form_factor, compute_spherical_form_factor
using SCarFFF.SphericalFormFactor: CrystalImage, build_excitation_basis, build_crystal_lattice,
                                  compute_spherical_form_factor_with_densities,
                                  rotate_R_tensors, rotate_crystal_R_tensors,
                                  compute_coherent_unit_cell_f_sq_lm,
                                  compute_incoherent_unit_cell_f_sq_lm, project_f_sq_lm,
                                  band_energy_range, build_energy_grid, describe_energy_grid,
                                  incoherent_intensity_lm_E, integrate_energy, trim_energy_axis,
                                  enumerate_neighbour_cells, compute_couplings,
                                  compute_crystal_corrections, default_angular_grid,
                                  choose_ewald_parameters, build_ewald_long_range,
                                  D_TRUNCATION, J_TRUNCATION, D_COST, J_COST,
                                  compute_ewald_D, subtract_self_term!,
                                  check_dipole_against_oscillator_strength,
                                  image_translation_span, supercell_radius,
                                  set_D_couplings!,
                                  choose_short_range_grid, short_range_scales, short_range_coefficients,
                                  derive_symmetry_operations, MoleculeMatching, build_stars,
                                  star_reduction_factor, choose_compatible_phi_count
using SCarFFF.SphericalFormFactor.PrecomputeGaunt: precompute_gaunt_coefficients
using SCarFFF.SphericalFormFactor.CrystalLattice: KEV_TO_INV_ANGSTROM
using SCarFFF.SphericalFormFactor.BlochHamiltonian: BlochEigensystem, solve_bloch_energies!
using SCarFFF.StageTimings: print_stage_timings, print_heading, summarise_timings
using SCarFFF.MemoryBudget: check_memory
using .MolecularResults: write_complete_result
using Printf



function manifold_spreads(uncoupled::Vector{T}, coupled::Vector{T}) where {T<:AbstractFloat}
    """
    The width of each Davydov multiplet.

    A monomer transition appears once per molecule in the cell, so with no couplings the spectrum is
    a set of degenerate blocks, one block per transition s holding n_images copies of ΔE_s. Turning
    the couplings on splits each block into a Davydov multiplet. For the block of crystal states
    n = a to b that came from one monomer energy, this returns its width

        W_s = max_{n = a..b} ΔE_n - min_{n = a..b} ΔE_n.

    D moves the mean of a block, J sets its width.

    # Arguments:
    - uncoupled::Vector{T}: The uncoupled energies, ascending.
    - coupled::Vector{T}: The coupled energies, ascending.

    # Returns:
    - Vector{T}: One width per block, in eV.
    """

    # Walk through the uncoupled energies, closing a block each time the value changes.
    spreads = T[]
    start = 1
    for state in 2:(length(uncoupled) + 1)
        if state > length(uncoupled) || !isapprox(uncoupled[state], uncoupled[start]; rtol = 1e-8)
            block = @view coupled[start:(state - 1)]
            push!(spreads, maximum(block) - minimum(block))
            start = state
        end
    end

    return spreads
end

function gamma_point_energies(
        basis, lattice, couplings, long_range, ::Type{T},
    ) where {T<:AbstractFloat}
    """
    Get the crystal states at Γ beside the monomer energies they came from.

    With no couplings H is diag(E), so its spectrum is just the monomer energies repeated once per
    molecule in the cell. Turning J and D on and solving at k = 0 gives the crystal spectrum. Both
    are sorted ascending, so comparing them state by state shows what the crystal did.

    # Arguments:
    - basis: The localised excitation basis.
    - lattice: The crystal lattice, unused beyond matching the solver signature.
    - couplings: The real-space couplings, or nothing.
    - long_range: The Ewald long-range data, or nothing.
    - T::Type: The floating point type.

    # Returns:
    - Tuple: The uncoupled and coupled energies, ascending, in eV.
    """

    # Get the crystal spectrum at the Gamma point.
    n_lambda_i = length(basis.Delta_E_monomer)
    n_neighbour_cells = couplings === nothing ? 0 : length(couplings.Delta_R)
    eigensystem = BlochEigensystem(basis, long_range; n_neighbour_cells = n_neighbour_cells, vecs = false)
    solve_bloch_energies!(eigensystem, basis, SVector{3, T}(0, 0, 0), couplings, long_range)

    # Get the monomer spectrum at the Gamma point.
    uncoupled = sort(basis.Delta_E_monomer)
    coupled = eigensystem.Delta_E

    return uncoupled, coupled
end


function print_gamma_point_shifts(uncoupled, coupled)
    """
    Print one row per Γ-point multiplet.

    # Arguments:
    - uncoupled::Vector: The sorted monomer energies, in eV.
    - coupled::Vector: The sorted crystal energies at Γ, in eV.
    """

    # Fixed-width columns, with a rule between manifolds so the Davydov blocks are visible.
    println("\n  Γ-point splitting")
    println("  ", "-"^65)
    println("  States   Monomer [eV]   Crystal range [eV]    Splitting [meV]")
    start = 1
    for state in 2:(length(uncoupled) + 1)
        if state > length(uncoupled) || !isapprox(uncoupled[state], uncoupled[start]; rtol = 1e-8)
            block = @view coupled[start:(state - 1)]
            states = start == state - 1 ? string(start) : "$(start)–$(state - 1)"
            @printf("  %6s   %12.4f   %8.4f–%-8.4f   %15.1f\n",
                    states, uncoupled[start], minimum(block), maximum(block),
                    1000 * (maximum(block) - minimum(block)))
            start = state
        end
    end

    spreads = manifold_spreads(uncoupled, coupled)
    @printf("\n  Largest |energy shift|: %.1f meV\n", 1000 * maximum(abs, coupled .- uncoupled))
    @printf("  Largest Davydov splitting: %.1f meV\n", 1000 * maximum(spreads))

    return nothing
end


function lm_key_table(l_max::Int)::Matrix{Int}
    """
    List the (ℓ, m) belonging to each key, where key(ℓ, m) = ℓ^2 + (ℓ + m) + 1.

    # Arguments:
    - l_max::Int: The largest ℓ in the expansion.

    # Returns:
    - lm_keys::Matrix{Int}: The ℓ and m of every key, with dimensions (2, n_keys).
    """

    lm_keys = Matrix{Int}(undef, 2, (l_max + 1)^2)
    for l in 0:l_max, m in (-l):l
        key = l * l + (l + m) + 1
        lm_keys[1, key] = l
        lm_keys[2, key] = m
    end
    return lm_keys
end

function sum_over_states(state_f_sq_lm::Array{T, 3}) where {T<:AbstractFloat}
    """
    Sum f_{ℓm}^2 over the states, giving the energy integral of S_{ℓm}:

        ∫dE S_{ℓm}(q, E) = ∑_n f²_{n,uc;ℓm}(q).

    The states are the bands n for a coherent crystal and the monomer transitions for an
    incoherent one.

    # Arguments:
    - state_f_sq_lm::Array{T,3}: The per-state coefficients, with the state index first.

    # Returns:
    - S_lm_integrated::Array{T,2}: The summed coefficients.
    """

    return dropdims(sum(state_f_sq_lm, dims = 1), dims = 1)
end

function build_symmetry_inputs(crystal_metadata, conformer_labels::Vector{String}, ::Type{T}) where {T<:AbstractFloat}
    """
    Read the symmetry operations from the CIF.

    # Arguments:
    - crystal_metadata::Dict{String, Any}: The crystal metadata read from JSON.
    - conformer_labels::Vector{String}: The conformer labels, whose order sets the conformer indices.
    - T::Type: The floating point type to use.

    # Returns:
    - Tuple: The candidate operations and the matching data, or nothing for each if the metadata
      predates them and the operations have to be worked out from the images instead.
    """

    if !haskey(crystal_metadata, "symmetry_operations") || !haskey(crystal_metadata, "point_groups")
        return nothing, nothing
    end

    candidates = Tuple{SMatrix{3, 3, T, 9}, SVector{3, T}}[]
    for operation in crystal_metadata["symmetry_operations"]
        rotation = SMatrix{3, 3, T, 9}(reduce(vcat,
            [reshape(T.(row), 1, 3) for row in operation["rotation"]]))
        push!(candidates, (rotation, SVector{3, T}(T.(operation["translation"]))))
    end
    isempty(candidates) && return nothing, nothing

    point_groups = Vector{SMatrix{3, 3, T, 9}}[]
    tolerances = T[]
    for label in conformer_labels
        group = SMatrix{3, 3, T, 9}[]
        for rotation in crystal_metadata["point_groups"][label]
            push!(group, SMatrix{3, 3, T, 9}(reduce(vcat,
                [reshape(T.(row), 1, 3) for row in rotation])))
        end
        push!(point_groups, group)
        push!(tolerances, T(crystal_metadata["orientation_tolerances"][label]))
    end
    distance = T(get(crystal_metadata, "symmetry_tolerance", 0.1))

    return candidates, MoleculeMatching{T}(point_groups, tolerances, distance)
end

function build_dominant_group_images(crystal_metadata, conformer_labels::Vector{String}, ::Type{T}) where {T<:AbstractFloat}
    """
    Collect the molecules of the dominant disorder group as CrystalImage objects, for the coherent
    crystal treatment.

    The coherent Frenkel exciton treatment assumes a perfect, ordered crystal, so for now it runs on
    the highest-occupancy disorder group alone. Every group is still parsed and carried in the
    metadata, so that a proper (Monte Carlo) disorder treatment can use them later.

    # Arguments:
    - crystal_metadata::Dict{String, Any}: The crystal metadata read from JSON.
    - conformer_labels::Vector{String}: The conformer labels, whose order sets the conformer indices.
    - T::Type: The floating point type to use.

    # Returns:
    - images::Vector{CrystalImage{T}}: The molecules of the dominant group.
    - group_name::String: The name of the group used.
    - occupancy::T: That group's occupancy.
    """

    haskey(crystal_metadata, "dominant_group") ||
        error("The crystal metadata has no 'dominant_group' entry. Re-run td_dft.py to regenerate crystal_metadata.json with the lattice and translation data the coherent path needs.")

    # Get the dominant group, and turn labels to indices (A -> 1, B -> 2,...).
    dominant_group = string(crystal_metadata["dominant_group"])
    label_to_index = Dict(label => idx for (idx, label) in enumerate(conformer_labels))

    # Find the index of the dominant group.
    group_index = findfirst(g -> string(g["group"]) == dominant_group, crystal_metadata["disorder_groups"])
    group_index === nothing && error("The dominant disorder group '$(dominant_group)' is not present in the metadata.")
    disorder_group = crystal_metadata["disorder_groups"][group_index]

    # Initialise the list of images.
    images = CrystalImage{T}[]
    for molecule in disorder_group["molecules"]
        # Check that the molecule has all the required data.
        haskey(molecule, "translation") ||
            error("A molecule in the crystal metadata has no 'translation'. Re-run td_dft.py to regenerate crystal_metadata.json.")

        label = molecule["conformer_label"]
        haskey(label_to_index, label) || error("No conformer found for label $(label).")

        # Add the data of the molecule to the image list.
        push!(images, CrystalImage{T}(
            label_to_index[label],
            Quaternionic.rotor(T.(molecule["proper_quaternion"])),
            T(molecule["det_rotation"]),
            SVector{3, T}(T.(molecule["translation"])),
        ))
    end

    isempty(images) && error("The dominant disorder group '$(dominant_group)' contains no molecules.")

    return images, dominant_group, T(disorder_group["occupancy"])
end

function run_crystals(job)
    """
    Compute the conformer form factors and crystal response for each selected crystal.

    # Arguments:
    - job::Dict: The resolved crystal job.

    # Returns:
    - Vector{String}: The numbers of crystals whose calculations failed.
    """

    settings, crystal = job["spherical"], job["crystal"]
    use_gpu = job["execution"]["gpu"]
    use_gpu && !CUDA.functional() && error("A GPU was requested but CUDA is not functional.")
    crystal_order = crystal["order"]
    coupling_method = crystal["coupling_method"]
    coupling_cutoff = crystal["coupling_cutoff"]
    epsilon_tot = crystal["ewald_epsilon_tot"]
    ewald_kappa = crystal["ewald_kappa"]
    epsilon_b = crystal["epsilon_b"] == "inf" ? Inf : crystal["epsilon_b"]
    q_bc = crystal["q_bc"]
    energy_step = crystal["energy_step"]
    need_structure_factor = crystal["structure_function"]
    need_incoherent_reference = crystal["incoherent_reference"]
    band_range_star_stride = crystal["band_range_star_stride"]
    band_range_q_stride = crystal["band_range_q_stride"]
    no_couplings = !crystal["couplings"]
    use_D_otimes = crystal["tfd"]
    selected_transitions = job["transitions"] == "all" ? collect(1:job["nstates"]) : Int.(job["transitions"])
    force_recomp = settings["force_recomputation"]
    T = job["execution"]["precision"] == "float32" ? Float32 : Float64

    # Which monomer quantities reach the file, which is separate from which ones are computed.
    save = String.(settings["save"])

    # Cast variables to correct types.
    typed_zero = zero(T)
    type_suffix = T == Float32 ? "_f32" : "_f64"

    entries =[(number=system["number"], kind="crystal", display_name=system["label"],
                input_value=system["input"]) for system in job["systems"]]
    run_directory = job["output"]
    failures = String[]

    # Process each molecule or crystal.
    for (entry_index, entry) in enumerate(entries)
        mol_num = entry.number
        mol_output_dir = joinpath(run_directory, string(mol_num))
        system = job["systems"][entry_index]
        form_factor_signature = system["form_factor_signature"]

        print_heading("FORM FACTORS", entry.display_name, entry_index, length(entries))

        # Check if the TD-DFT calculation failed for this molecule or crystal.
        failed_marker = joinpath(mol_output_dir, ".tddft_failed")
        if isfile(failed_marker)
            @warn "TD-DFT was marked as failed for entry $mol_num. Skipping."
            push!(failures, string(mol_num))
            continue
        end

        # Check if the crystal data is missing.
        crystal_metadata_path = joinpath(mol_output_dir, "crystal_metadata.json")
        if !isfile(crystal_metadata_path)
            @warn "No crystal metadata found at $(crystal_metadata_path). Skipping entry $mol_num."
            push!(failures, string(mol_num))
            continue
        end

        # Wrap the form factor computation in a try/catch so that a single molecule failing
        # (e.g. due to missing or corrupt data) does not crash the entire batch.
        try

        # Parse spherical-specific parameters.
        q_max = settings["q_max"]
        N_q = settings["n_q"]
        N_theta = settings["n_theta"]
        N_phi = settings["n_phi"]
        l_max = settings["l_max"]

        # Size the angular grid from l_max unless it was set explicitly.
        default_theta, default_phi = max.(3, default_angular_grid(l_max))
        N_theta = N_theta > 0 ? N_theta : default_theta
        N_phi = N_phi > 0 ? N_phi : default_phi
        threshold_val = T(settings["threshold"])
        need_grid = "f_s" in save
        # Both crystal orders rotate each conformer's R tensor into every image's orientation,
        # so it is kept whether or not it was asked for as an output.
        need_R = true
        grid_settings = "Reduce spherical.n_q, n_theta, n_phi or l_max, or use float32."
        n_keys = (Int128(l_max) + 1)^2
        check_memory("the crystal angular grid", 4 * sizeof(T) * n_keys * N_theta * N_phi,
                     grid_settings)

        # Widen the grid by a few points if necessary to maximise the symmetry reduction. Only
        # the coherent order diagonalises, so only it benefits.
        if crystal_order == "coherent"
            grid_metadata = JSON.parsefile(joinpath(mol_output_dir, "crystal_metadata.json"))
            grid_images, _, _ = build_dominant_group_images(
                grid_metadata, String.(grid_metadata["conformer_labels"]), T)
            grid_lattice = build_crystal_lattice(
                reduce(vcat, [reshape(T.(row), 1, 3) for row in grid_metadata["lattice"]]), T)
            grid_candidates, grid_matching = build_symmetry_inputs(
                grid_metadata, String.(grid_metadata["conformer_labels"]), T)
            widened_N_phi = choose_compatible_phi_count(
                N_theta, N_phi,
                derive_symmetry_operations(grid_images, grid_lattice;
                                           candidates = grid_candidates,
                                           matching = grid_matching))
            if widened_N_phi != N_phi
                println("  Angular grid: n_φ increased from $(N_phi) to $(widened_N_phi) for crystal symmetry.")
                N_phi = widened_N_phi
            end
        end

        check_memory("the crystal momentum grids", sizeof(T) * (Int128(N_q) + N_theta + N_phi),
                     grid_settings)
        # Define the momentum grid.
        q_grid = collect(range(typed_zero, T(q_max), length=N_q))
        theta_grid = collect(range(typed_zero, T(π), length=N_theta))
        phi_grid = collect(range(typed_zero, T(2π), length=N_phi))

            # Find the metadata containing groups and rotations.
            crystal_metadata_path = joinpath(mol_output_dir, "crystal_metadata.json")
            crystal_metadata = JSON.parsefile(crystal_metadata_path)
            conformer_labels = String.(crystal_metadata["conformer_labels"])
            if isempty(conformer_labels)
                error("No conformers found in $(crystal_metadata_path).")
            end

            # All of the cell's conformers sit in one TD-DFT file, each in its own group.
            td_h5 = joinpath(mol_output_dir, "td_dft.h5")
            if !isfile(td_h5)
                error("No TD-DFT results found at $(td_h5).")
            end
            transition_indices = selected_transitions
            n_transitions = Int128(length(transition_indices))
            groups = crystal_metadata["disorder_groups"]
            dominant = string(crystal_metadata["dominant_group"])
            group_index = findfirst(g -> string(g["group"]) == dominant, groups)
            group_index === nothing && error("The dominant disorder group '$(dominant)' is not present in the metadata.")
            n_images = length(groups[group_index]["molecules"])
            n_conformers = length(conformer_labels)
            n_densities = n_transitions
            if crystal_order == "coherent" && !no_couplings
                # Each monomer retains f, Ξ and one Δ per unordered pair of transitions.
                n_densities += 1 + n_transitions * (n_transitions + 1) ÷ 2
            end
            bytes_per_q = sizeof(Complex{T}) * n_keys * n_densities
            coefficient_bytes = bytes_per_q * N_q * (n_conformers + n_images)
            if need_grid
                coefficient_bytes += sizeof(Complex{T}) * n_transitions *
                                     N_q * N_theta * N_phi * n_conformers
            end
            coefficient_bytes += sizeof(T) * (n_images * n_transitions)^2
            coefficient_settings = "Reduce spherical.n_q or l_max, select fewer transitions, or use float32."
            check_memory("the monomer and crystal form-factor coefficients",
                         coefficient_bytes, coefficient_settings)

            println("  $(length(conformer_labels)) conformer(s) ·$(length(transition_indices)) transitions · ℓ_max = $(l_max)")
            println("  q: 0–$(q_max) keV, (n_q, n_θ, n_φ) = ($(N_q), $(N_theta), $(N_phi))")
            selected_transitions == collect(1:job["nstates"]) ||
                println("  Transition indices: $(transition_indices)")

            # Create a results dict for each conformer group.
            conformer_results = Dict{String, Any}()
            monomer_times = Vector{Pair{String, Float64}}[]
            monomer_totals = Float64[]
            dipole_errors = Pair{String, Float64}[]

            # Only the Ewald split has a Q = 0 term, so only it needs the dipole at q_bc.
            need_q_bc = crystal_order == "coherent" && !no_couplings && coupling_method == "ewald"

            # Compute the spherical form factor for each conformer group.
            for conformer_label in conformer_labels
                monomer_started = time_ns()
                molecular_times = Pair{String, Float64}[]
                println("  Computing spherical monomer form factors: conformer $(conformer_label)...")
                flush(stdout)
                td_group = "conformers/$(conformer_label)"

                # The coherent correction also needs Δ and Ξ. They go through the same R
                # contraction, but remain internal rather than changing the molecular output.
                need_Delta_and_Xi = crystal_order == "coherent" && !no_couplings
                Delta_and_Xi = nothing
                if need_Delta_and_Xi
                    R_tensor, f_s, f_sq_lm, Delta_E_eV, Delta_and_Xi =
                        compute_spherical_form_factor_with_densities(
                            q_grid,
                            theta_grid,
                            phi_grid,
                            l_max,
                            td_h5,
                            td_dft_group=td_group,
                            transition_indices=transition_indices,
                            force_recomputation=force_recomp,
                            threshold=threshold_val,
                            use_gpu=use_gpu,
                            need_grid=need_grid,
                            need_R=need_R,
                            need_f_sq_lm=true,
                            need_short_range=need_q_bc,
                            timings=molecular_times
                        )
                else
                    R_tensor, f_s, f_sq_lm, Delta_E_eV = compute_spherical_form_factor(
                        q_grid,
                        theta_grid,
                        phi_grid,
                        l_max,
                        td_h5,
                        td_dft_group=td_group,
                        transition_indices=transition_indices,
                        force_recomputation=force_recomp,
                        threshold=threshold_val,
                        use_gpu=use_gpu,
                        need_grid=need_grid,
                        need_R=need_R,
                        need_f_sq_lm=true,
                        timings=molecular_times
                    )
                end

                # The Ewald Q = 0 term needs the transition dipole, which is the q → 0 limit of f_{1m}(q)/q.
                R_bc = nothing
                Delta_bc = nothing
                Xi_bc = nothing
                if need_q_bc
                    dipole_started = time_ns()
                    dipole_times = Pair{String, Float64}[]
                    # We have to include the q = 0 point since there's a check for neutrality at the origin.
                    R_both, _, _, _, Delta_and_Xi_bc =
                        compute_spherical_form_factor_with_densities(
                            T[0, q_bc],
                            theta_grid,
                            phi_grid,
                            l_max,
                            td_h5,
                            td_dft_group=td_group,
                            transition_indices=transition_indices,
                            force_recomputation=force_recomp,
                            threshold=threshold_val,
                            use_gpu=use_gpu,
                            need_grid=false,
                            need_R=true,
                            need_f_sq_lm=false,
                            timings=dipole_times
                        )
                    R_bc = R_both[:, 2:2, :]
                    Delta_bc = Delta_and_Xi_bc.Delta_R[:, 2:2, :]
                    Xi_bc = Delta_and_Xi_bc.Xi_R[:, 2:2, :]

                    # TD-DFT reports the oscillator strength, which fixes the dipole without
                    # going near the form factor, so it catches a broken ℓ = 1 coefficient.
                    f_osc = h5open(td_h5, "r") do io
                        T.(read(io[td_group], "f_osc"))[transition_indices]
                    end
                    dipole_error = check_dipole_against_oscillator_strength(
                        R_bc, T(q_bc * KEV_TO_INV_ANGSTROM),
                        T.(Delta_E_eV), f_osc, l_max)
                    push!(molecular_times, "Ewald dipoles" => (time_ns() - dipole_started) / 1e9)
                    push!(dipole_errors, conformer_label => Float64(dipole_error))
                end

                if job["verification"]["oscillator_strength"]
                    n_fit = searchsortedlast(q_grid, job["verification"]["q_max_fit"])
                    n_fit >= 2 || error("The oscillator strength check needs two q points below q_max_fit.")
                    reference = h5open(io -> read(io[td_group], "f_osc"), td_h5, "r")
                    for (i, s) in enumerate(transition_indices)
                        mean = perform_angular_average(abs2.(f_s[i, 1:n_fit, :, :]), theta_grid, phi_grid)
                        moment = compute_transition_dipole_moment(mean, q_grid[1:n_fit])
                        fitted = 2 * ELECTRON_MASS_KEV * Delta_E_eV[i] * 0.001 * moment
                        @printf("  Oscillator strength · conformer %s, transition %d: fitted %.6g; TD-DFT %.6g\n",
                                conformer_label, s, fitted, reference[s])
                    end
                end

                conformer_results[conformer_label] = (
                    R_tensor = R_tensor,
                    f_s = f_s,
                    f_sq_lm = f_sq_lm,
                    Delta_E_eV = Delta_E_eV,
                    Delta_and_Xi = Delta_and_Xi,
                    R_bc = R_bc,
                    Delta_bc = Delta_bc,
                    Xi_bc = Xi_bc,
                )

                # Save this conformer's monomer form factors, if any were asked for.
                if !isempty(save)
                    write_results(
                        joinpath(mol_output_dir, "form_factors.h5"), "crystal", form_factor_signature,
                        Dict("q" => (q_grid, "keV"), "theta" => (theta_grid, "rad"),
                             "phi" => (phi_grid, "rad")),
                        transition_indices, Delta_E_eV;
                        f_s = "f_s" in save ? f_s : nothing,
                        f_sq_lm = "f_sq_lm" in save ? f_sq_lm : nothing,
                        R_tensor = "R_tensor" in save ? R_tensor : nothing,
                        group = td_group)
                end
                push!(monomer_times, summarise_timings(molecular_times, [
                    "Molecular data and coefficients" => ("read molecular data", "pair coefficients", "b coefficients"),
                    "Angular tensors" => ("precompute angular tensors",),
                    "D and W tensors" => ("D tensor", "W tensor"),
                    "R tensors" => ("R tensors (transition, Δ, Ξ)", "R tensor", "R tensor (GPU)",
                                    "copy and combine R tensor"),
                    "Form factors on angular grid" => ("spherical grid", "spherical grid (GPU)",
                                                       "copy form factor to CPU"),
                    "|f|² harmonic coefficients" => ("f_sq_lm tensor",),
                    "Short-range envelope" => ("SR Gaussian envelope",),
                    "Ewald dipoles" => ("Ewald dipoles",),
                ]))
                push!(monomer_totals, (time_ns() - monomer_started) / 1e9)
            end
            print_stage_timings("Spherical monomer form factors", monomer_times,
                                ["Conformer $(label)" for label in conformer_labels]; totals = monomer_totals)

            crystal_started = time_ns()
            crystal_times = Pair{String, Float64}[]
            gamma_energies = nothing
            sum_rule_residual = nothing
            D_otimes = nothing

            #Run the crystal computation. Coherent solves the Frenkel exciton Bloch problem and mixes them before
            # squaring, incoherent adds them in intensity with no phases and no mixing.
            crystal_results = nothing
            begin
                haskey(crystal_metadata, "lattice") ||
                    error("The crystal metadata has no 'lattice' entry, which the crystal path needs. Re-run td_dft.py to regenerate crystal_metadata.json.")

                # Construct the lattice and reciprocal lattice.
                lattice_matrix = reduce(vcat, [reshape(T.(row), 1, 3) for row in crystal_metadata["lattice"]])
                lattice = build_crystal_lattice(lattice_matrix, T)

                # Build the list of images of the dominant group.
                images, dominant_group, dominant_occupancy =
                    build_dominant_group_images(crystal_metadata, conformer_labels, T)

                println("\n  $(titlecase(crystal_order)) crystal · $(length(images)) molecules · " *
                        "disorder group $(dominant_group), occupancy $(dominant_occupancy)")

                # Get the R tensors for each conformer.
                conformer_R_tensors = [conformer_results[label].R_tensor for label in conformer_labels]
                any(isnothing, conformer_R_tensors) &&
                    error("The crystal path needs the R tensor for every conformer, but at least one is missing.")

                conformer_energy_lists = [T.(conformer_results[label].Delta_E_eV) for label in conformer_labels]
                basis = build_excitation_basis(images, conformer_energy_lists)

                # Rotate each conformer's coefficients into every image's orientation using D matrices.
                # This keeps all images on the same unrotated q grid.
                stage_times = Pair{String, Float64}[]
                rotated_Delta = nothing
                rotated_Xi = nothing
                rotated_R_bc = nothing
                rotated_Delta_bc = nothing
                rotated_Xi_bc = nothing
                if crystal_order == "coherent" && !no_couplings
                    conformer_Delta = [conformer_results[label].Delta_and_Xi.Delta_R
                                            for label in conformer_labels]
                    conformer_Xi = [conformer_results[label].Delta_and_Xi.Xi_R
                                    for label in conformer_labels]
                    rotate_timing = @timed rotate_crystal_R_tensors(
                        conformer_R_tensors, conformer_Delta, conformer_Xi,
                        images, basis, l_max)
                    rotated_R, rotated_Delta, rotated_Xi = rotate_timing.value
                else
                    rotate_timing = @timed rotate_R_tensors(
                        conformer_R_tensors, images, basis, l_max)
                    rotated_R = rotate_timing.value
                end
                push!(stage_times, "rotate R tensors" => rotate_timing.time)
                rotate_timing = nothing

                # Rotate the dipole terms.
                if need_q_bc
                    conformer_R_bc = [conformer_results[label].R_bc for label in conformer_labels]
                    conformer_Delta_bc = [conformer_results[label].Delta_bc
                                               for label in conformer_labels]
                    conformer_Xi_bc = [conformer_results[label].Xi_bc for label in conformer_labels]
                    rotated_R_bc, rotated_Delta_bc, rotated_Xi_bc = rotate_crystal_R_tensors(
                        conformer_R_bc, conformer_Delta_bc, conformer_Xi_bc,
                        images, basis, l_max)
                end

                # The Brillouin zone folding works in inverse Angstroms, matching the lattice.
                q_grid_invA = T(KEV_TO_INV_ANGSTROM) .* q_grid
                q_bc_invA = T(q_bc * KEV_TO_INV_ANGSTROM)

            if crystal_order != "coherent"
                push!(crystal_times, "Crystal geometry" => (time_ns() - crystal_started) / 1e9)
                println("  Computing incoherent crystal form factors...")
                flush(stdout)
                # Nothing here depends on k, so there is no Bloch problem to solve: no couplings,
                # no Ewald sum, no symmetry stars and no diagonalisation.
                # The unit cell's own |f|^2 on the angular grid is not saved, so it is not built.
                incoherent_timing = @timed compute_incoherent_unit_cell_f_sq_lm(
                    rotated_R, basis, q_grid_invA, theta_grid, phi_grid, l_max;
                    need_grid = false)
                crystal_state_f_sq_lm, _ = incoherent_timing.value
                push!(stage_times, "incoherent f_sq_lm" => incoherent_timing.time)
                push!(crystal_times, "Incoherent crystal form factors" => incoherent_timing.time)

                # Build the energy axis and spread the f_sq_lm coefficients over it.
                # We use the raw monomer energies here for the energy grid, since there are no bands.
                crystal_S_lm = nothing
                crystal_energy_grid = nothing
                if need_structure_factor
                    energy_grid_started = time_ns()
                    # basis.Delta_E_monomer is indexed by λ_i, and the first n_trans entries are just the energies for one molecule.
                    transition_energies = basis.Delta_E_monomer[1:basis.n_transitions]
                    crystal_energy_grid = build_energy_grid(
                        minimum(transition_energies), maximum(transition_energies),
                        T(energy_step))
                    structure_timing = @timed incoherent_intensity_lm_E(
                        crystal_state_f_sq_lm, transition_energies, crystal_energy_grid)
                    crystal_S_lm = structure_timing.value
                    push!(stage_times, "structure function f_sq_lm(q, E)" => structure_timing.time)
                    push!(crystal_times, "Structure function" => (time_ns() - energy_grid_started) / 1e9)
                end

                checks_started = time_ns()

                crystal_results = (
                    order = "incoherent",
                    basis = basis,
                    lattice = lattice,
                    dominant_group = dominant_group,
                    dominant_occupancy = dominant_occupancy,
                    S_lm_integrated = sum_over_states(crystal_state_f_sq_lm),
                    # An unmixed crystal already is the incoherent reference, so saving a copy
                    # of it under a second name would tell a reader nothing.
                    S_lm_integrated_incoherent = nothing,
                    S_lm = crystal_S_lm,
                    energy_grid = crystal_energy_grid,
                    band_summary = nothing,
                    couplings = nothing,
                    cells = nothing,
                    q_short_range = nothing,
                    ewald_parameters = nothing,
                    long_range = nothing,
                )
            else

                # Print a summary of the timing, and symmetry statistics.
                symmetry_timing = @timed begin
                    symmetry_candidates, symmetry_matching =
                        build_symmetry_inputs(crystal_metadata, conformer_labels, T)
                    operations = derive_symmetry_operations(
                        basis.images, lattice;
                        candidates = symmetry_candidates, matching = symmetry_matching)
                    build_stars(theta_grid, phi_grid, operations)
                end
                stars = symmetry_timing.value
                push!(stage_times, "symmetry stars" => symmetry_timing.time)
                println("  Symmetry: $(length(stars.operations)) operations · " *
                        "$(length(theta_grid) * length(phi_grid)) directions → " *
                        "$(length(stars.irreducible_directions)) stars")
                push!(crystal_times, "Crystal geometry and symmetry" => (time_ns() - crystal_started) / 1e9)

                # Print a warning about even ϕ grids losing symmetry speedup.
                iseven(length(phi_grid)) && println(
                    "  Note: N_phi = $(length(phi_grid)) is even, so ϕ -> ϕ + π falls between grid " *
                    "points and roughly half the symmetry operations are unusable. An odd N_phi " *
                    "(the default is 4 * l_max + 1) would recover them at no cost in accuracy.")

                # Build the intermolecular couplings, unless they have been switched off.
                coupling_started = time_ns()
                crystal_couplings = nothing
                J_parameters = nothing
                D_parameters = nothing
                crystal_long_range = nothing
                cells = nothing
                q_sr = nothing
                if no_couplings
                    println("Intermolecular corrections J and D are switched off, so the bands will be flat at the monomer energies.")
                else
                    if coupling_method == "ewald"
                        # J and D converge at different rates, so each gets its own cutoffs to save wasted computation.
                        n_cartesian_pairs = maximum(
                            count(!isempty,
                                  conformer_results[label].Delta_and_Xi.short_range_data.W_ij.ij_bins)
                            for label in conformer_labels)
                        J_parameters = choose_ewald_parameters(
                            lattice, length(basis.images), epsilon_tot, J_TRUNCATION;
                            kappa = ewald_kappa, q_reach = q_grid_invA[end], cost = J_COST,
                            n_transitions = basis.n_transitions, l_max = l_max,
                            n_q = length(q_grid), n_stars = length(stars.irreducible_directions),
                            n_pair = n_cartesian_pairs)
                        D_parameters = choose_ewald_parameters(
                            lattice, length(basis.images), epsilon_tot, D_TRUNCATION;
                            kappa = ewald_kappa, q_reach = q_grid_invA[end], cost = D_COST,
                            n_transitions = basis.n_transitions, l_max = l_max,
                            n_q = length(q_grid), n_stars = length(stars.irreducible_directions))
                        # Pad the cutoff to not miss any molecules. Extra molecules will be dropped later.
                        real_cutoff = max(J_parameters.R_max, D_parameters.R_max) +
                                      image_translation_span(basis)
                    else
                        real_cutoff = T(coupling_cutoff)
                    end

                    cells = enumerate_neighbour_cells(lattice, real_cutoff)

                    # Precompute the Gaunt coefficients for the coupling.
                    coupling_gaunt_path = joinpath(@__DIR__, "..", "data", "gaunt_coefficients",
                                                   "Gaunt_l1$(l_max)_l2$(2 * l_max)_l3$(l_max)$(type_suffix).h5")
                    if force_recomp || !isfile(coupling_gaunt_path)
                        precompute_gaunt_coefficients(l_max, 2 * l_max, l_max, coupling_gaunt_path, T)
                    end

                    if J_parameters === nothing
                        println("  Direct couplings: R_max = $(coupling_cutoff) Å · $(length(cells.Delta_R)) cells")
                        correction_timing = @timed compute_crystal_corrections(
                            rotated_R, rotated_Delta, rotated_Xi,
                            basis, cells, q_grid_invA, l_max, coupling_gaunt_path)
                        crystal_couplings, D_blocks = correction_timing.value
                        push!(stage_times, "couplings J and D" => correction_timing.time)
                    else
                        tau_of_lambda_i = [basis.images[basis.image_of[lambda_i]].tau
                                         for lambda_i in 1:length(basis.Delta_E_monomer)]
                        long_range_timing = @timed build_ewald_long_range(
                            rotated_R, rotated_R_bc, tau_of_lambda_i, basis.image_of, lattice,
                            q_grid_invA, q_bc_invA, l_max,
                            J_parameters; epsilon_b = epsilon_b)
                        crystal_long_range = long_range_timing.value
                        push!(stage_times, "Ewald long-range setup" => long_range_timing.time)

                        # Print a summary of both Ewald splits, against the 3x3x3 supercell as a
                        # familiar length to read the real-space cutoffs against.
                        @printf("\n  Ewald split · δ_tot = %.1e\n", epsilon_tot)
                        println("  ", "-"^54)
                        println("              κ [Å⁻¹]    R_max [Å]    G_max [Å⁻¹]")
                        for (name, split) in (("J", J_parameters), ("D", D_parameters))
                            expected_G = lattice.V_cell * split.G_max^3 / (6 * π^2)
                            @printf("  %-4s %13.4f %12.2f %15.4f\n", name, split.kappa, split.R_max, split.G_max)
                        end
                        println("  Computing crystal couplings...")
                        flush(stdout)

                        correction_timing = @timed compute_crystal_corrections(
                            rotated_R, rotated_Delta, rotated_Xi,
                            basis, cells, q_grid_invA, l_max, coupling_gaunt_path;
                            J_parameters = J_parameters, D_parameters = D_parameters)
                        crystal_couplings, D_blocks_short_range = correction_timing.value
                        push!(stage_times, "short-range J and D(ΔR)" => correction_timing.time)
                        subtract_self_term!(crystal_couplings, crystal_long_range.J_self)

                        D_long_range_timing = @timed compute_ewald_D(
                            rotated_Delta, rotated_Xi,
                            rotated_Delta_bc, rotated_Xi_bc,
                            q_grid_invA, q_bc_invA, basis.n_transitions, l_max,
                            crystal_long_range, D_parameters)
                        # The original Δ and Ξ have made both parts of D. Only f is needed
                        # on the original grid for the band and structure-function calculations.
                        rotated_Delta = nothing
                        rotated_Xi = nothing
                        # Use the available grid D and total J(k) to convert the relative SR tolerance to eV.
                        D_scale, J_scale = short_range_scales(
                            crystal_couplings, D_blocks_short_range .+ D_long_range_timing.value,
                            basis, lattice, crystal_long_range)
                        sr_data = [conformer_results[label].Delta_and_Xi.short_range_data
                                   for label in conformer_labels]
                        # Choose one SR grid for all FF families, marking nodes already present in q_grid.
                        q_sr, saved_indices = choose_short_range_grid(
                            q_grid, sr_data, basis, cells, J_parameters, D_parameters,
                            D_scale, J_scale)
                        missing_points = count(iszero, saved_indices)
                        # If the original grid suffices, keep the SR J and D already computed above.
                        if q_sr != q_grid
                            # The first set of short-range couplings is replaced by the refined one.
                            crystal_couplings = nothing
                            correction_timing = nothing
                            # Count all refined coefficients and the temporary R tensors used to
                            # calculate new q points for one conformer.
                            refined_bytes = bytes_per_q * max((n_conformers + n_images) * length(q_sr),
                                                              n_conformers * length(q_sr) + 2 * missing_points)
                            check_memory("the refined Ewald form-factor coefficients", refined_bytes,
                                         coefficient_settings * " You can also loosen crystal.ewald_epsilon_tot.")
                            sr_timing = @timed begin
                                # Evaluate only missing q nodes, sharing S_ij between f_s, ΔN and Ξ.
                                coefficients = [short_range_coefficients(
                                    sr_data[index], q_sr, saved_indices, conformer_R_tensors[index],
                                    conformer_Delta[index], conformer_Xi[index], l_max)
                                    for index in eachindex(conformer_labels)]
                                # Rotate the new molecular coefficients into the same crystal images.
                                sr_R, sr_Delta, sr_Xi = rotate_crystal_R_tensors(
                                    [item[1] for item in coefficients], [item[2] for item in coefficients],
                                    [item[3] for item in coefficients], images, basis, l_max)
                                compute_crystal_corrections(sr_R, sr_Delta, sr_Xi, basis, cells,
                                    T(KEV_TO_INV_ANGSTROM) .* q_sr, l_max, coupling_gaunt_path;
                                    J_parameters = J_parameters, D_parameters = D_parameters)
                            end
                            crystal_couplings, D_blocks_short_range = sr_timing.value
                            # The refined couplings replace the earlier SR result, so subtract their self term once.
                            subtract_self_term!(crystal_couplings, crystal_long_range.J_self)
                            push!(stage_times, "SR grid and J/D refinement" => sr_timing.time)
                        end
                        # Add the LR D from the original FF table to the final SR D blocks.
                        D_blocks = D_blocks_short_range .+ D_long_range_timing.value
                        push!(stage_times, "Ewald long-range D" => D_long_range_timing.time)
                    end
                    # Add the TFD blocks after assembling the Coulomb terms and setting their cutoffs.
                    if use_D_otimes
                        flat = h5open(io -> read(io, "D_otimes"), system["D_otimes_path"], "r")
                        D_otimes = reshape(T.(flat), size(D_blocks))
                        D_blocks .+= D_otimes
                    end
                    set_D_couplings!(basis, D_blocks)
                end
                no_couplings || push!(crystal_times, "Coupling preparation" => (time_ns() - coupling_started) / 1e9)

                # Build the energy grid by sampling the bands. We don't do all k points or stars as this is
                # too expensive, but instead stride over them, and then buffer a bit. In practice, this is
                # usually exact, or close to. The extra points cost no computation or memory at the end, as they
                # are skipped in calculation, and trimmed.
                crystal_energy_grid = nothing
                if need_structure_factor
                    energy_grid_started = time_ns()
                    range_timing = @timed band_energy_range(
                        basis, lattice, q_grid_invA, stars, crystal_couplings,
                        crystal_long_range; star_stride = band_range_star_stride,
                        q_stride = band_range_q_stride)
                    energy_low, energy_high, energy_margin = range_timing.value
                    crystal_energy_grid = build_energy_grid(
                        energy_low - energy_margin, energy_high + energy_margin, T(energy_step))
                    push!(stage_times, "band energy range" => range_timing.time)
                    push!(crystal_times, "Energy grid" => (time_ns() - energy_grid_started) / 1e9)
                end

                # This streams over q internally, projecting each block onto real spherical
                # spherical harmonics as it goes, so the full |f|^2 grid is never held in memory. Overwritten
                # need grid is specfied.
                println("  Computing Bloch states and crystal form factors...")
                flush(stdout)
                form_factor_started = time_ns()
                coherent_timing = @timed compute_coherent_unit_cell_f_sq_lm(
                    rotated_R, basis, lattice, q_grid_invA, theta_grid, phi_grid, l_max,
                    stars;
                    need_grid = false, couplings = crystal_couplings,
                    long_range = crystal_long_range, energy_grid = crystal_energy_grid)
                crystal_state_f_sq_lm, crystal_band_summary, _, crystal_S_lm,
                    crystal_outside_grid = coherent_timing.value

                # The axis was built wider than the bands need, so trim the empty ends if necessary.
                if crystal_S_lm !== nothing
                    built_points = length(crystal_energy_grid.E)
                    crystal_S_lm, crystal_energy_grid =
                        trim_energy_axis(crystal_S_lm, crystal_energy_grid)
                    trimmed_points = built_points - length(crystal_energy_grid.E)
                end
                push!(stage_times, "coherent f_sq_lm (H(k), diagonalise, project)" => coherent_timing.time)
                push!(crystal_times, "Bloch solve and form factors" => (time_ns() - form_factor_started) / 1e9)

                # The same molecules added up without any mixing, which is what the crystal
                # states must sum back to. Cheap, because contracting in lm space needs no grid.
                crystal_incoherent_f_sq_lm = nothing
                if need_incoherent_reference
                    reference_timing = @timed compute_incoherent_unit_cell_f_sq_lm(
                        rotated_R, basis, q_grid_invA, theta_grid, phi_grid, l_max;
                        need_grid = false)
                    crystal_incoherent_f_sq_lm = reference_timing.value[1]
                    push!(stage_times, "incoherent reference f_sq_lm" => reference_timing.time)
                    push!(crystal_times, "Incoherent reference" => reference_timing.time)
                end

                checks_started = time_ns()

                # Show what the crystal did to the monomer energies, at least at the gamma point.
                gamma_energies = gamma_point_energies(
                    basis, lattice, crystal_couplings, crystal_long_range, T)

                # The energy integral of S_lm, done exactly as the sum over bands.
                band_sum = sum_over_states(crystal_state_f_sq_lm)

                # Check that ∫dE S_lm = Σ_n f²_{n,uc;lm}, with no averaging.
                if crystal_energy_grid !== nothing

                    # Make sure that no point fell outside the energy axis.
                    crystal_outside_grid == 0 ||
                        println("  WARNING: $(crystal_outside_grid) states fell outside the " *
                                "energy axis and were pinned to its ends. Decrease sweep size.")

                    # Check that the sum rule holds.
                    integrated = integrate_energy(crystal_S_lm, crystal_energy_grid)
                    residual = maximum(abs, integrated .- band_sum) / maximum(abs, band_sum)
                    sum_rule_residual = residual
                end

                crystal_results = (
                    order = "coherent",
                    basis = basis,
                    lattice = lattice,
                    dominant_group = dominant_group,
                    dominant_occupancy = dominant_occupancy,
                    band_summary = crystal_band_summary,
                    S_lm_integrated = band_sum,
                    S_lm_integrated_incoherent = crystal_incoherent_f_sq_lm === nothing ?
                        nothing : sum_over_states(crystal_incoherent_f_sq_lm),
                    S_lm = crystal_S_lm,
                    energy_grid = crystal_energy_grid,
                    couplings = crystal_couplings,
                    cells = cells,
                    q_short_range = q_sr,
                    ewald_parameters = J_parameters === nothing ? nothing :
                        (J = J_parameters, D = D_parameters),
                    long_range = crystal_long_range,
                )
            end
            end


            # One file per crystal, either order, holding the structure function. S_lm is already summed over states,
            # so a reader needs to know which order it is (coherent or incoherent).
            if crystal_results !== nothing
                coherent_basis = crystal_results.basis

                coherent_path = joinpath(mol_output_dir, "structure_function.h5")
                write_complete_result(coherent_path, form_factor_signature) do io
                    # Which order (coherent or incoherent) produced this.
                    HDF5.attributes(io)["crystal_order"] = crystal_results.order

                    # The coordinates everything below is given on.
                    grid_group = create_group(io, "grid")
                    write_quantity(grid_group, "q", q_grid, "keV") # keV.
                    if crystal_results.S_lm !== nothing
                        write_quantity(grid_group, "E", crystal_results.energy_grid.E, "eV")
                        # The width of the broadening function, used in place of the delta.
                        write_quantity(grid_group, "sigma_E", crystal_results.energy_grid.sigma, "eV")
                    end
                    # The (ℓ, m) each key stands for, so a reader needs no key convention.
                    write(grid_group, "lm_keys", lm_key_table(l_max))

                    # The structure function itself, summed over states.
                    if crystal_results.S_lm !== nothing
                        write_quantity(io, "S_lm", crystal_results.S_lm, "eV^-1")
                    end

                    # Its energy integral, taken as the exact sum over states rather than
                    # numerically over the axis above.
                    write(io, "S_lm_integrated", crystal_results.S_lm_integrated)

                    # The same molecules with the mixing switched off. The two integrals must
                    # agree, since mixing just moves intensity between states.
                    if crystal_results.S_lm_integrated_incoherent !== nothing
                        write(io, "S_lm_integrated_incoherent",
                              crystal_results.S_lm_integrated_incoherent)
                    end

                    # Where the bands ended up, against the monomer energies they started from.
                    bands_group = create_group(io, "bands")
                    if crystal_results.band_summary !== nothing
                        write_quantity(bands_group, "Delta_E_min", crystal_results.band_summary[:, 1], "eV")
                        write_quantity(bands_group, "Delta_E_max", crystal_results.band_summary[:, 2], "eV")
                        write_quantity(bands_group, "Delta_E_mean", crystal_results.band_summary[:, 3], "eV")
                    end
                    write_quantity(bands_group, "Delta_E_monomer", coherent_basis.Delta_E_monomer, "eV")

                    # The crystal the structure function belongs to, and what went in.
                    crystal_group = create_group(io, "crystal")
                    write_quantity(crystal_group, "lattice", Matrix{T}(crystal_results.lattice.direct), "angstrom")
                    write_quantity(crystal_group, "V_cell", crystal_results.lattice.V_cell, "angstrom^3")
                    write(crystal_group, "Z_mol", length(coherent_basis.images))
                    write(crystal_group, "coupling_method", no_couplings ? "none" : coupling_method)
                    write(crystal_group, "transition_indices", collect(transition_indices))
                    write(crystal_group, "disorder_group", crystal_results.dominant_group)
                    write(crystal_group, "disorder_group_occupancy", crystal_results.dominant_occupancy)
                    if D_otimes !== nothing
                        write_quantity(crystal_group, "D_otimes", D_otimes, "eV")
                    end

                    # The split each coupling's Ewald sum was taken at.
                    if crystal_results.ewald_parameters !== nothing && crystal_results.long_range !== nothing
                        splits = crystal_results.ewald_parameters
                        ewald_group = create_group(crystal_group, "ewald")
                        write_quantity(ewald_group, "kappa_J", splits.J.kappa, "angstrom^-1")
                        write_quantity(ewald_group, "R_max_J", splits.J.R_max, "angstrom")
                        write_quantity(ewald_group, "G_max_J", splits.J.G_max, "angstrom^-1")
                        write_quantity(ewald_group, "kappa_D", splits.D.kappa, "angstrom^-1")
                        write_quantity(ewald_group, "R_max_D", splits.D.R_max, "angstrom")
                        write_quantity(ewald_group, "G_max_D", splits.D.G_max, "angstrom^-1")
                        # The requested error both splits were pinned to. Not the medium
                        # permittivity below.
                        write(ewald_group, "epsilon_tot", splits.J.epsilon_tot)
                        # The permittivity of the medium around the sample, scaling the Q = 0 term.
                        write(ewald_group, "epsilon_b", crystal_results.long_range.epsilon_b)
                    end
                end

                push!(crystal_times, "Checks and save" => (time_ns() - checks_started) / 1e9)
                print_stage_timings("Crystal calculation", crystal_times;
                                    total = (time_ns() - crystal_started) / 1e9)
                if gamma_energies !== nothing
                    print_gamma_point_shifts(gamma_energies...)
                end
                if crystal_results.energy_grid !== nothing
                    energy_grid = crystal_results.energy_grid
                    @printf("  Energy grid: %d points · %.4f–%.4f eV · ΔE = %.1f meV\n",
                            length(energy_grid.E), first(energy_grid.E), last(energy_grid.E),
                            1000 * energy_step)
                end
                checks = [@sprintf("dipole error (%s) %.4f%%", label, 100 * error)
                          for (label, error) in dipole_errors]
                sum_rule_residual === nothing ||
                    push!(checks, @sprintf("sum rule residual %.3g", sum_rule_residual))
                isempty(checks) || println("  Checks: ", join(checks, " · "))
                println("\n  Saved: $(relpath(coherent_path, run_directory))")
            end

        catch error
            @error "Crystal form factor computation failed" molecule=mol_num exception=(error, catch_backtrace())
            push!(failures, string(mol_num))
            continue
        end
        if use_gpu
            GC.gc(true)
            CUDA.synchronize()
            CUDA.reclaim()
        end
    end
    return failures
end
