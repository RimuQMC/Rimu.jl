"""
    PMCSimulation
Holds the state and the results of a projector quantum Monte Carlo (PMC) simulation.
Is returned by [`init(::ProjectorMonteCarloProblem)`](@ref) and solved with
[`solve!(::PMCSimulation)`](@ref).

Obtain the results of a simulation `sm` as a DataFrame with `DataFrame(sm)`.

## Fields
- `problem::ProjectorMonteCarloProblem`: The problem that was solved
- `state::Rimu.ReplicaState`: The current state of the simulation
- `report::Rimu.Report`: The report of the simulation
- `modified::Bool`: Whether the simulation has been modified
- `aborted::Bool`: Whether the simulation has been aborted
- `success::Bool`: Whether the simulation has been completed successfully
- `message::String`: A message about the simulation status
- `elapsed_time::Float64`: The time elapsed during the simulation

See also [`state_vectors`](@ref),
[`ProjectorMonteCarloProblem`](@ref), [`init`](@ref), [`solve!`](@ref).
"""
mutable struct PMCSimulation
    problem::ProjectorMonteCarloProblem
    state::ReplicaState
    report::Report
    modified::Bool
    aborted::Bool
    success::Bool
    message::String
    elapsed_time::Float64
end

# We don't technically require AbstractFockAddress, so the default case assumes start_at is
# an address.
function _set_up_starting_vectors(
    hamiltonian, start_at::Any, n_replicas, n_spectral,
    style, initiator, threading, copy_vectors, minimum_size,
)
    if n_spectral > 1
        basis = build_basis(hamiltonian, start_at; minimum_size)
        trunc = BasisSetRepresentation(
            hamiltonian, basis; filter=Returns(false), sizelim=Inf
        )
        vecs = eigvecs(Matrix(trunc))
        if threading
            eigs = [PDVec(zip(basis, 10*vecs[:,i]); style, initiator) for i in 1:n_spectral]
        else
            if initiator == NonInitiator()
                eigs = [DVec(zip(basis, 10*vecs[:,i]); style) for i in 1:n_spectral]
            else
                eigs = [InitiatorDVec(zip(basis,10*vecs[:,i]);style,initiator) for i in 1:n_spectral]
            end
        end
        mat = stack([eigs for _ in 1:n_replicas], dims=1)
        return SMatrix{n_replicas, n_spectral}(mat)
    else
        return SMatrix{n_replicas, n_spectral}(
            default_starting_vector(start_at; style, initiator, threading)
            for _ in 1:n_replicas
        )
    end
end
function _set_up_starting_vectors(
    hamiltonian, start_at::AbstractDVec, n_replicas, n_spectral,
    style, initiator, threading, copy_vectors, minimum_size,
)
    if n_spectral > 1
        throw(ArgumentError("`n_spectral=$(n_spectral)` but only one starting vector was given. Provide $(n_spectral) vectors or a single address."))
    elseif n_replicas == 1 && !copy_vectors
        return SMatrix{n_replicas, 1}(start_at)
    else
        return SMatrix{n_replicas, 1}(deepcopy(start_at) for _ in 1:n_replicas)
    end
end
function _set_up_starting_vectors(
    hamiltonian, start_at::AbstractVector, n_replicas, n_spectral,
    style, initiator, threading, copy_vectors, minimum_size,
)
    if length(start_at) ≠ n_replicas * n_spectral || n_replicas ≠ 1 && n_spectral ≠ 1
        throw(ArgumentError("$(length(start_at)) addresses given for `(n_replicas, n_spectral) = $((n_replicas, n_spectral))`"))
    else
        return SMatrix{n_replicas, n_spectral}(
            default_starting_vector(sa; style, initiator, threading) for sa in start_at
        )
    end
end
function _set_up_starting_vectors(
    hamiltonian, start_at::AbstractVector{<:AbstractDVec}, n_replicas, n_spectral,
    style, initiator, threading, copy_vectors, minimum_size,
)
    if length(start_at) ≠ n_replicas * n_spectral || n_replicas ≠ 1 && n_spectral ≠ 1
        throw(ArgumentError("$(length(start_at)) vectors given for `(n_replicas, n_spectral) = $((n_replicas, n_spectral))`"))
    else
        if copy_vectors
            return SMatrix{n_replicas, n_spectral}(deepcopy(v) for v in start_at)
        else
            return SMatrix{n_replicas, n_spectral}(v for v in start_at)
        end
    end
end
function _set_up_starting_vectors(
    hamiltonian, start_at::AbstractMatrix, n_replicas, n_spectral,
    style, initiator, threading, copy_vectors, minimum_size,
)
    if size(start_at) ≠ (n_replicas, n_spectral)
        throw(ArgumentError("Array of $(size(start_at)) addresses given for `(n_replicas, n_spectral) = $((n_replicas, n_spectral))`"))
    else
        return SMatrix{n_replicas, n_spectral}(
            default_starting_vector(sa; style, initiator, threading) for sa in start_at
        )
    end
end
function _set_up_starting_vectors(
    hamiltonian, start_at::AbstractMatrix{<:AbstractDVec}, n_replicas, n_spectral,
    style, initiator, threading, copy_vectors, minimum_size,
)
    if size(start_at) ≠ (n_replicas, n_spectral)
        throw(ArgumentError("The size of `start_at` $(size(start_at)) does not match `(n_replicas, n_spectral) = $((n_replicas, n_spectral))`"))
    end
    if copy_vectors
        return SMatrix{n_replicas, n_spectral}(deepcopy(v) for v in start_at)
    else
        return SMatrix{n_replicas, n_spectral}(start_at)
    end
end

function PMCSimulation(problem::ProjectorMonteCarloProblem; copy_vectors=true)
    # @unpack algorithm, hamiltonian, starting_vectors, style, threading, simulation_plan,
    @unpack algorithm, hamiltonian, start_at, style, threading, simulation_plan,
        replica_strategy, initial_shift_parameters,
        reporting_strategy, post_step_strategy,
        max_length, metadata, initiator, random_seed, spectral_strategy, minimum_size = problem

    reporting_strategy = refine_reporting_strategy(reporting_strategy)

    n_replicas = num_replicas(replica_strategy)
    n_spectral = num_spectral_states(spectral_strategy)

    # seed the random number generator
    if !isnothing(random_seed)
        mpi_seed!(random_seed)
    end
    first_rand = isnothing(random_seed) ? nothing : rand(UInt)

    start_at = isnothing(start_at) ? starting_address(hamiltonian) : start_at
    vectors = _set_up_starting_vectors(
        hamiltonian, start_at, n_replicas, n_spectral, style, initiator,
        threading, copy_vectors, minimum_size
    )
    @assert vectors isa SMatrix{n_replicas, n_spectral}

    # set up initial_shift_parameters
    shift, time_step = nothing, nothing

    shift_parameters = if initial_shift_parameters isa Union{NamedTuple, DefaultShiftParameters}
        # we have previously stored shift and time_step
        @unpack shift, time_step = initial_shift_parameters
        set_up_initial_shift_parameters(algorithm, hamiltonian, vectors, shift, time_step)
    else
        SMatrix{n_replicas, n_spectral}(initial_shift_parameters...)
    end
    @assert shift_parameters isa SMatrix{n_replicas, n_spectral}

    # set up the spectral_states
    wm = working_memory(vectors[1, 1])
    spectral_states = ntuple(n_replicas) do i
        replica_id = if n_replicas == 1 && n_spectral == 1
            ""
        else
            "_r$(i)"
        end
        SpectralState(
            ntuple(n_spectral) do j
                v = vectors[i, j]
                sp = shift_parameters[i, j]
                spectral_id = if n_replicas == 1 && n_spectral == 1
                    ""
                else
                    "s$(j)" # j is the spectral state index, i is the replica index
                end
                SingleState(
                    hamiltonian, algorithm, v, zerovector(v),
                    wm isa PDWorkingMemory ? wm : working_memory(v), # reuse for PDVec
                    sp, replica_id * spectral_id
                )
            end, spectral_strategy, replica_id)
    end
    @assert spectral_states isa NTuple{n_replicas, <:SpectralState}

    # set up the initial state
    state = ReplicaState(
        spectral_states,
        Ref(max_length),
        Ref(simulation_plan.starting_step),
        simulation_plan,
        reporting_strategy,
        post_step_strategy,
        replica_strategy
    )
    report = Report()
    report_default_metadata!(report, state)
    metadata!(report, metadata) # add user metadata
    metadata!(report, "random_seed", random_seed) # reproducibility support
    metadata!(report, "first_rand", first_rand)
    metadata!(report, "threading", threading)
    metadata!(report, "hash(1)", hash(1))

    # Sanity checks.
    @assert allequal(i->state[i].algorithm, n_replicas * n_spectral) &&
        first(state).algorithm == algorithm
    @assert allequal(i -> state[i].hamiltonian, n_replicas * n_spectral) &&
        first(state).hamiltonian == hamiltonian
    @assert if eltype(state_vectors(state)) <: PDVec
        any(x -> length(x.segments) > 1, state_vectors(state)) === threading
    else
        threading === false
    end "threading must be true if any starting vector has multiple segments, and false otherwise."

    return PMCSimulation(
        problem, state, report, false, false, false, "", 0.0
    )
end

function Base.show(io::IO, sm::PMCSimulation)
    print(io, "PMCSimulation")
    st = sm.state
    print(io, " with ", num_replicas(st), " replica(s) and ")
    print(io, num_spectral_states(st), " spectral state(s).")
    print(io, "\n  Algorithm:   ", sm.algorithm)
    print(io, "\n  Hamiltonian: ", sm.hamiltonian)
    print(io, "\n  Step:        ", st.step[], " / ", st.simulation_plan.last_step)
    print(io, "\n  modified = $(sm.modified), aborted = $(sm.aborted), success = $(sm.success)")
    sm.message == "" || print(io, "\n  message: ", sm.message)
end

num_spectral_states(sm::PMCSimulation) = num_spectral_states(sm.state)
num_replicas(sm::PMCSimulation) = num_replicas(sm.state)
num_overlaps(sm::PMCSimulation) = num_overlaps(sm.state)

function report_simulation_status_metadata!(report::Report, sm::PMCSimulation)
    @unpack modified, aborted, success, message, elapsed_time = sm

    metadata!(report, "modified", modified)
    metadata!(report, "aborted", aborted)
    metadata!(report, "success", success)
    metadata!(report, "message", message)
    metadata!(report, "elapsed_time", elapsed_time)
    return report
end

# iteration for backward compatibility
# undocumented; may be removed in the future
function Base.iterate(sm::PMCSimulation, state=1)
    if state == 1
        return DataFrame(sm), 2
    elseif state == 2
        return sm.state, 3
    else
        return nothing
    end
end
# getproperty access to :df, :algorithm and :hamiltonian fields
# undocumented; may be removed in the future
function Base.getproperty(sm::PMCSimulation, key::Symbol)
    if key == :df
        return DataFrame(sm)
    elseif key == :algorithm
        return first(sm.state).algorithm
    elseif key == :hamiltonian
        return first(sm.state).hamiltonian
    else
        return getfield(sm, key)
    end
end

# Tables.jl integration: provide access to report.data
# Note that using the `Tables` interface will not include metadata in the output.
# To include metadata, use the `DataFrame` constructor.
Tables.istable(::Type{<:PMCSimulation}) = true
Tables.columnaccess(::Type{<:PMCSimulation}) = true
Tables.columns(sm::PMCSimulation) = Tables.columns(sm.report.data)
Tables.schema(sm::PMCSimulation) = Tables.schema(sm.report.data)

state_vectors(sim::PMCSimulation) = state_vectors(sim.state)

# TODO: interface for reading results

DataFrames.DataFrame(s::PMCSimulation) = DataFrame(s.report)

"""
    init(problem::ProjectorMonteCarloProblem; copy_vectors=true)::PMCSimulation

Initialise a [`Rimu.PMCSimulation`](@ref).

See also [`ProjectorMonteCarloProblem`](@ref), [`solve!`](@ref), [`solve`](@ref),
[`step!`](@ref), [`Rimu.PMCSimulation`](@ref).
"""
function CommonSolve.init(problem::ProjectorMonteCarloProblem; copy_vectors=true)
    return PMCSimulation(problem; copy_vectors)
end

"""
    step!(sm::PMCSimulation)::PMCSimulation

Advance the simulation by one step.

Calling [`solve!`](@ref) will advance the simulation until the last step or the wall time is
exceeded. When completing the simulation without calling [`solve!`](@ref), the simulation
report needs to be finalised by calling [`Rimu.finalize_report!`](@ref).

See also [`ProjectorMonteCarloProblem`](@ref), [`init`](@ref), [`solve!`](@ref), [`solve`](@ref),
[`Rimu.PMCSimulation`](@ref).
"""
function CommonSolve.step!(sm::PMCSimulation)
    @unpack state, report, algorithm = sm
    @unpack spectral_states, simulation_plan, step, reporting_strategy,
        replica_strategy = state

    if sm.aborted || sm.success
        @warn "Simulation is already aborted or finished."
        return sm
    end
    if step[] >= simulation_plan.last_step
        @warn "Simulation has already reached the last step."
        return sm
    end

    step[] += 1

    # report step number
    if step[] % reporting_interval(reporting_strategy) == 0
        report!(reporting_strategy, step[], report, :step, step[])
    end

    proceed = true
    # advance all spectral_states
    for replica in spectral_states
        proceed &= advance!(algorithm, report, state, replica)
    end
    sm.modified = true

    # report replica stats
    if step[] % reporting_interval(reporting_strategy) == 0
        replica_names, replica_values = replica_stats(replica_strategy, spectral_states)
        report!(reporting_strategy, step[], report, replica_names, replica_values)
        report_after_step!(reporting_strategy, step[], report, state)
        ensure_correct_lengths(report)
    end

    if !proceed
        sm.aborted = true
        sm.message = "Aborted in step $(step[])."
        return sm
    end
    if step[] == simulation_plan.last_step
        sm.success = true
    end
    return sm
end

"""
    solve(::ProjectorMonteCarloProblem)::PMCSimulation

Initialize and solve a [`ProjectorMonteCarloProblem`](@ref) until the last step is completed
or the wall time limit is reached.

See also [`init`](@ref), [`solve!`](@ref), [`step!`](@ref), [`Rimu.PMCSimulation`](@ref),
and [`solve(::ExactDiagonalizationProblem)`](@ref).
"""
CommonSolve.solve

"""
    solve!(sm::PMCSimulation; kwargs...)::PMCSimulation

Solve a [`Rimu.PMCSimulation`](@ref) until the last step is completed or the wall time limit
is reached.

To continue a previously completed simulation, set a new `last_step` or `wall_time` using
the keyword arguments. Optionally, changes can be made to the `replica_strategy`, the
`post_step_strategy`, or the `reporting_strategy`.

# Optional keyword arguments:
* `last_step = nothing`: Set the last step to a new value and continue the simulation.
* `wall_time = nothing`: Set the allowed wall time to a new value and continue the
    simulation.
* `reset_time = false`: Reset the `elapsed_time` counter and continue the simulation.
* `empty_report = false`: Empty the report before continuing the simulation.
* `replica_strategy = nothing`: Change the replica strategy. Requires the number of replicas
    to match the number of replicas in the simulation `sm`. Implies `empty_report = true`.
* `post_step_strategy = nothing`: Change the post-step strategy. Implies
    `empty_report = true`.
* `reporting_strategy = nothing`: Change the reporting strategy. Implies
    `empty_report = true`.
* `metadata = nothing`: Add metadata to the report.

See also [`ProjectorMonteCarloProblem`](@ref), [`init`](@ref), [`solve`](@ref),
[`step!`](@ref), [`Rimu.PMCSimulation`](@ref).
"""
function CommonSolve.solve!(sm::PMCSimulation;
    last_step = nothing,
    wall_time = nothing,
    reset_time = false,
    replica_strategy=nothing,
    post_step_strategy=nothing,
    reporting_strategy=nothing,
    empty_report=false,
    metadata=nothing,
    display_name=nothing,
)
    reset_flags = reset_time # reset flags if resetting time
    if !isnothing(last_step)
        state = sm.state
        sm.state = @set state.simulation_plan.last_step = last_step
        metadata!(sm.report, "laststep", last_step)
        reset_flags = true
    end
    if !isnothing(wall_time)
        state = sm.state
        sm.state = @set state.simulation_plan.wall_time = wall_time
        reset_flags = true
    end
    if !isnothing(replica_strategy)
        if num_replicas(sm) ≠ num_replicas(replica_strategy)
            throw(ArgumentError("Number of replicas in the strategy must match the number of replicas in the simulation."))
        end
        state = sm.state
        sm.state = @set state.replica_strategy = replica_strategy
        reset_flags = true
        empty_report = true
    end
    if !isnothing(post_step_strategy)
        # set up post_step_strategy as a tuple
        if post_step_strategy isa PostStepStrategy
            post_step_strategy = (post_step_strategy,)
        end
        state = sm.state
        sm.state = @set state.post_step_strategy = post_step_strategy
        reset_flags = true
        empty_report = true
    end
    if !isnothing(reporting_strategy)
        state = sm.state
        sm.state = @set state.reporting_strategy = reporting_strategy
        reset_flags = true
    end

    @unpack report = sm
    if empty_report
        empty!(report)
        report_default_metadata!(report, sm.state)
    end
    isnothing(metadata) || metadata!(report, metadata) # add user metadata
    isnothing(display_name) || metadata!(report, "display_name", display_name)

    @unpack simulation_plan, step, reporting_strategy = sm.state

    last_step = simulation_plan.last_step
    initial_step = step[]

    if step[] >= last_step
        @warn "Simulation has already reached the last step."
        return sm
    end

    if reset_flags # reset the flags
        sm.aborted = false
        sm.success = false
        sm.message = ""
    end
    if reset_time # reset the elapsed time
        sm.elapsed_time = 0.0
    end

    if sm.aborted || sm.success
        @warn "Simulation is already aborted or finished."
        return sm
    end
    un_finalize!(report)

    starting_time = time() + sm.elapsed_time # simulation time accumulates
    update_steps = max((last_step - initial_step) ÷ 200, 100) # log often but not too often
    name = DataAPI.metadata(sm.report, "display_name")

    @withprogress name = while !sm.aborted && !sm.success
        if time() - starting_time > simulation_plan.wall_time
            sm.aborted = true
            sm.message = "Wall time limit reached."
            @warn "Wall time limit reached. Aborting simulation."
        else
            step!(sm)
        end
        if step[] % update_steps == 0 # for updating progress bars
            @logprogress (step[] - initial_step) / (last_step - initial_step)
        end

    end
    sm.elapsed_time = time() - starting_time
    report_simulation_status_metadata!(report, sm) # potentially overwrite values
    finalize_report!(reporting_strategy, report)
    return sm
end

# Metadata support for DataAPI
DataAPI.metadatasupport(::Type{PMCSimulation}) = DataAPI.metadatasupport(Report)
DataAPI.metadata(sm::PMCSimulation, args...) = DataAPI.metadata(sm.report, args...)
DataAPI.metadatakeys(sm::PMCSimulation) = DataAPI.metadatakeys(sm.report)
function DataAPI.metadata!(sm::PMCSimulation, args...; kwargs...)
    DataAPI.metadata!(sm.report, args...; kwargs...)
    return sm
end
function DataAPI.deletemetadata!(sm::PMCSimulation, key)
    DataAPI.deletemetadata!(sm.report, key)
    return sm
end
function DataAPI.emptymetadata!(sm::PMCSimulation)
    DataAPI.emptymetadata!(sm.report)
    return sm
end
