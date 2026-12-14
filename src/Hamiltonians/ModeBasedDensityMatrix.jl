"""
    ModeBasedDensityMatrix(modes; T=Float64, sparse=false) <: AbstractObservable{AbstractMatrix{T}}

A matrix-valued operator that can be used to calculate the reduced density matrix 
for the selected modes. In two arbitrary orthonormal bases
``\\{|i\\rangle_{A}\\}`` and ``\\{|α\\rangle_{B}\\}``, the matrix elements are defined as:

```math
\\hat{ρ}^{ij}_{A} =  ∑_{α}⟨i,α|\\hat{ρ}_{AB}|j,α⟩
```
where ``\\hat{ρ}_{AB}=|\\psi\\rangle\\langle\\psi|`` is the full density matrix for the
state vector ``|\\psi\\rangle``.

# Keyword Arguments

* `sparse=false`: whether to return a sparse matrix.

# Notes
* Supported addresses are [`BoseFS`](@ref), [`FermiFS`](@ref), [`HardcoreBoseFS`](@ref),
  and [`CompositeFS`](@ref) composed of these types.
* Modes can be specified by one-based flattened indices, or by
  one-based `(component, local_mode)` pairs for addresses with multiple components. To select
  component modes, pass a collection of pairs, for example `[(1, 2), (2, 1)]`; wrap a single
  pair as `[(component, mode)]`. A bare integer tuple such as `(1, 2)` continues to mean two
  flattened mode indices.
* Basis configurations are ordered lexicographically by occupations of the selected modes
  in ascending mode order.
* The result is a square ``d \\times d`` matrix, where ``d`` is the number of allowed
  selected-mode occupation configurations reachable from the input address's particle
  sector. For each component, selected occupations obey its per-mode and particle-number
  bounds, and leave enough particles to occupy the omitted modes. For a composite address,
  these constraints apply independently to each component.
* For example, selecting both modes of a two-boson, two-mode address gives the three
  configurations ``(0,2)``,  ``(1,1)``, and ``(2,0)``, so the result is ``3 \\times 3``.
  Selecting the only mode of a fixed-number, one-mode component gives a ``1 \\times 1``
  result.
* This differs from [`ReducedDensityMatrix`](@ref) which traces out ``N-p`` particles from an
  N-particle state, rather than tracing out specific modes.

`ModeBasedDensityMatrix` can be used with [`dot`](@ref) to calculate the whole matrix in one go.

# Examples

```jldoctest
julia> dvec_b = PDVec(BoseFS(1,1) => 0.5, BoseFS(2,0) => 0.5)
2-element PDVec: style = IsDeterministic{Float64}()
  fs"|2 0⟩" => 0.5
  fs"|1 1⟩" => 0.5

julia> dot(dvec_b, ModeBasedDensityMatrix([1,2]),dvec_b)
3×3 Matrix{Float64}:
 0.0  0.0   0.0
 0.0  0.25  0.25
 0.0  0.25  0.25

julia> dot(dvec_b, ModeBasedDensityMatrix(1), dvec_b)
3×3 Matrix{Float64}:
 0.0  0.0   0.0
 0.0  0.25  0.0
 0.0  0.0   0.25

julia> dvec_f = PDVec(FermiFS(1,1,0,0) => 0.5, FermiFS(0,1,1,0) => 0.5)
2-element PDVec: style = IsDeterministic{Float64}()
  fs"|↑↑⋅⋅⟩" => 0.5
  fs"|⋅↑↑⋅⟩" => 0.5

julia> dot(dvec_f, ModeBasedDensityMatrix([1,2,3,4]), dvec_f)
6×6 Matrix{Float64}:
 0.0  0.0  0.0   0.0  0.0  0.0
 0.0  0.0  0.0   0.0  0.0  0.0
 0.0  0.0  0.25  0.0  0.0  0.25
 0.0  0.0  0.0   0.0  0.0  0.0
 0.0  0.0  0.0   0.0  0.0  0.0
 0.0  0.0  0.25  0.0  0.0  0.25

julia> dot(dvec_f, ModeBasedDensityMatrix([4]), dvec_f)
2×2 Matrix{Float64}:
 0.5  0.0
 0.0  0.0
```
# See Also
* [`ReducedDensityMatrix`](@ref) for the p-particle reduced density matrix.
"""
struct ModeBasedDensityMatrix{T, Modes, M<:AbstractMatrix} <: AbstractObservable{M} end

function _normalize_modes(modes)
    raw_modes = modes isa Integer ? [modes] : collect(modes)
    if all(mode -> mode isa Integer, raw_modes)
        indices = Int.(raw_modes)
        any(mode -> mode < 1, indices) &&
            throw(ArgumentError("mode indices must be positive and one-based"))
        length(unique(indices)) == length(indices) ||
            throw(ArgumentError("mode indices must not contain duplicates"))
        return Tuple(sort(indices))
    end

    all(
        mode -> mode isa Tuple && length(mode) == 2 &&
            all(index -> index isa Integer, mode),
        raw_modes,
    ) || throw(ArgumentError(
        "modes must be integers or (component, local_mode) tuples"
    ))
    component_modes = [(Int(mode[1]), Int(mode[2])) for mode in raw_modes]
    any(mode -> mode[1] < 1 || mode[2] < 1, component_modes) &&
        throw(ArgumentError("component and local mode indices must be positive and one-based"))
    length(unique(component_modes)) == length(component_modes) ||
        throw(ArgumentError("mode selectors must not contain duplicates"))
    return Tuple(sort(component_modes))
end

function ModeBasedDensityMatrix(modes; T=Float64, sparse=false)
    matrix_type = sparse ? SparseMatrixCSC{T, Int} : Matrix{T}
    return ModeBasedDensityMatrix{T, _normalize_modes(modes), matrix_type}()
end

function ModeBasedDensityMatrix{T}(modes; sparse=false) where {T}
    return ModeBasedDensityMatrix(modes; T=T, sparse=sparse)
end

function Base.show(io::IO, ::ModeBasedDensityMatrix{T, Modes, M}) where {T, Modes, M}
    print(io, "ModeBasedDensityMatrix{$T}(", collect(Modes))
    M <: SparseMatrixCSC && print(io, "; sparse=true")
    print(io, ")")
end

LOStructure(::Type{<:ModeBasedDensityMatrix}) = IsHermitian()

function Interfaces.allows_address_type(
    ::ModeBasedDensityMatrix{T, Modes}, ::Type{A}
) where {T, Modes, A}
    component_types = _address_component_types(A)
    component_types === nothing && return false
    all(_is_supported_density_component, component_types) || return false
    if !isempty(Modes) && first(Modes) isa Tuple
        return all(Modes) do selector
            component, mode = selector
            1 <= component <= length(component_types) &&
                1 <= mode <= num_modes(component_types[component])
        end
    end
    total_modes = sum(num_modes, component_types)
    return all(mode -> 1 <= mode <= total_modes, Modes)
end

function _density_matrix_dot_from_local(
    left, ::ModeBasedDensityMatrix{T, Modes, M}, right
) where {T, Modes, M<:AbstractMatrix}
    left_address = _first_address(left)
    right_address = _first_address(right)
    reference = left_address === nothing ? right_address : left_address
    reference === nothing &&
        throw(ArgumentError("cannot determine the Fock space of empty input vectors"))
    left_address === nothing && (left_address = reference)
    right_address === nothing && (right_address = reference)

    _check_compatible_addresses(left_address, right_address)
    components = _components(reference)
    component_modes = map(num_modes, components)
    total_modes = sum(component_modes)
    selected_modes = _flatten_component_modes(Modes, components)
    all(mode -> mode <= total_modes, selected_modes) ||
        throw(ArgumentError("mode indices must be in 1:$total_modes"))

    max_particles, fixed_particles, max_mode_occupations =
        _component_limits(components)
    mode_components = ntuple(total_modes) do mode
        component = 1
        while mode > component_modes[component]
            mode -= component_modes[component]
            component += 1
        end
        component
    end
    mode_capacities = ntuple(
        i -> min(
            max_particles[mode_components[selected_modes[i]]],
            max_mode_occupations[mode_components[selected_modes[i]]],
        ),
        length(selected_modes),
    )
    subsystem_components = ntuple(
        i -> mode_components[selected_modes[i]],
        length(selected_modes),
    )
    selected_mode_counts = ntuple(
        component -> count(==(component), subsystem_components),
        length(components),
    )
    minimum_particles = ntuple(length(components)) do component
        fixed_count = fixed_particles[component]
        isnothing(fixed_count) && return 0
        environment_modes = component_modes[component] -
            selected_mode_counts[component]
        max_per_mode = max_mode_occupations[component]
        environment_capacity =
            max_per_mode == 0 ||
                environment_modes < cld(fixed_count, max_per_mode) ?
            environment_modes * max_per_mode : fixed_count
        fixed_count - environment_capacity
    end
    single_mode_minimum = 0
    if length(selected_modes) == 1
        component = only(subsystem_components)
        single_mode_minimum = minimum_particles[component]
        basis = nothing
        basis_dim = only(mode_capacities) - single_mode_minimum + 1
    else
        # `_subsystem_basis` emits states in lexicographic order, so lookups
        # can use binary search instead of allocating a second index structure.
        basis = _subsystem_basis(
            subsystem_components,
            mode_capacities,
            max_particles,
            minimum_particles,
        )
        basis_dim = length(basis)
    end
    result = _new_density_matrix(M, basis_dim)

    environment_modes = _environment_modes(Val(total_modes), selected_modes)

    value_type = _density_matrix_valtype(left)
    environment_type = NTuple{length(environment_modes), Int}
    entry_type = Tuple{NTuple{length(selected_modes), Int}, value_type, Int, Int}
    left_entries = entry_type[]
    sizehint!(left_entries, length(left))
    left_heads = Dict{environment_type, Int}()
    sizehint!(left_heads, length(left))
    left_group_counts =
        M <: SparseMatrixCSC ? Dict{environment_type, Int}() : nothing
    if !isnothing(left_group_counts)
        sizehint!(left_group_counts, length(left))
    end
    for (addr_left, val_left) in _density_matrix_pairs(left)
        occupations = _flat_occupations(addr_left)
        subsystem = _occupation_projection(occupations, selected_modes)
        environment = _occupation_projection(occupations, environment_modes)
        sign = _fermion_sign(addr_left, selected_modes)
        next = get(left_heads, environment, 0)
        push!(left_entries, (subsystem, val_left, sign, next))
        left_heads[environment] = length(left_entries)
        if !isnothing(left_group_counts) && !iszero(val_left)
            left_group_counts[environment] =
                get(left_group_counts, environment, 0) + 1
        end
    end

    if !isnothing(left_group_counts)
        triplet_count = 0
        for (addr_right, val_right) in _density_matrix_pairs(right)
            iszero(val_right) && continue
            occupations = _flat_occupations(addr_right)
            environment = _occupation_projection(occupations, environment_modes)
            triplet_count += get(left_group_counts, environment, 0)
        end
        sizehint!(result.rows, triplet_count)
        sizehint!(result.columns, triplet_count)
        sizehint!(result.values, triplet_count)
    end

    for (addr_right, val_right) in _density_matrix_pairs(right)
        occupations = _flat_occupations(addr_right)
        environment = _occupation_projection(occupations, environment_modes)
        entry_index = get(left_heads, environment, 0)
        entry_index == 0 && continue

        right_subsystem = _occupation_projection(occupations, selected_modes)
        column = _density_matrix_basis_index(
            basis, right_subsystem, single_mode_minimum
        )
        sign_right = _fermion_sign(addr_right, selected_modes)

        while entry_index != 0
            left_subsystem, val_left, sign_left, entry_index =
                left_entries[entry_index]
            row = _density_matrix_basis_index(
                basis, left_subsystem, single_mode_minimum
            )
            contribution = T(
                val_left * conj(val_right) * sign_left * sign_right
            )
            _add_density_element!(result, row, column, contribution)
        end
    end
    return _finish_density_matrix(result, basis_dim)
end

@inline _density_matrix_basis_index(::Nothing, state, fixed) =
    only(state) - fixed + 1
@inline _density_matrix_basis_index(basis::AbstractVector, state, _) =
    searchsortedfirst(basis, state)

struct _DensityMatrixTriplets{T, Ti<:Integer}
    rows::Vector{Ti}
    columns::Vector{Ti}
    values::Vector{T}
end

_new_density_matrix(::Type{Matrix{T}}, dim) where {T} =
    zeros(T, dim, dim)
_new_density_matrix(::Type{SparseMatrixCSC{T, Ti}}, _) where {T, Ti} =
    _DensityMatrixTriplets{T, Ti}(Ti[], Ti[], T[])

@inline _add_density_element!(result::AbstractMatrix, row, column, value) =
    (result[row, column] += value)

@inline function _add_density_element!(
    result::_DensityMatrixTriplets{T, Ti}, row, column, value
) where {T, Ti}
    iszero(value) && return
    push!(result.rows, Ti(row))
    push!(result.columns, Ti(column))
    push!(result.values, value)
    return nothing
end

_finish_density_matrix(result::AbstractMatrix, _) = result

function _finish_density_matrix(result::_DensityMatrixTriplets, dim)
    matrix = SparseArrays.sparse(
        result.rows, result.columns, result.values, dim, dim
    )
    SparseArrays.dropzeros!(matrix)
    return matrix
end

_first_address(dvec) = begin
    item = iterate(_density_matrix_pairs(dvec))
    item === nothing ? nothing : first(item[1])
end

_density_matrix_pairs(vector::AbstractDVec) = pairs(vector)
_density_matrix_pairs(pairs_vector::AbstractVector{<:Pair}) = pairs_vector

_density_matrix_valtype(vector::AbstractDVec) = valtype(vector)
_density_matrix_valtype(::AbstractVector{Pair{K, V}}) where {K, V} = V

_flatten_component_modes(modes::Tuple{Vararg{Int}}, _) = modes
function _flatten_component_modes(modes, components)
    return ntuple(length(modes)) do i
        component, mode = modes[i]
        1 <= component <= length(components) ||
            throw(ArgumentError("component index $component is out of bounds"))
        1 <= mode <= num_modes(components[component]) ||
            throw(ArgumentError(
                "local mode $mode is out of bounds for component $component"
            ))
        offset = 0
        for i in 1:(component - 1)
            offset += num_modes(components[i])
        end
        offset + mode
    end
end

_components(address::SingleComponentFockAddress) = (address,)
_components(address::CompositeFS) = address.components
_components(::AbstractFockAddress) =
    throw(ArgumentError("DensityMatrix does not support this Fock-address type"))

_address_component_types(::Type{A}) where {A<:SingleComponentFockAddress} = (A,)
function _address_component_types(::Type{A}) where {A<:CompositeFS}
    isconcretetype(A) || return nothing
    return fieldtypes(A.parameters[3])
end
_address_component_types(::Type) = nothing

_is_supported_density_component(::Type{A}) where {A} =
    A <: BoseFS || A <: FermiFS || A <: HardcoreBoseFS

_family(::BoseFS) = BoseFS
_family(::FermiFS) = FermiFS
_family(::HardcoreBoseFS) = HardcoreBoseFS
_family(::SingleComponentFockAddress) =
    throw(ArgumentError("DensityMatrix supports BoseFS, FermiFS, and HardcoreBoseFS components"))
_address_families(address) = map(_family, _components(address))

function _check_compatible_addresses(left, right)
    left_components = _components(left)
    right_components = _components(right)
    length(left_components) == length(right_components) &&
        num_modes.(left_components) == num_modes.(right_components) &&
        _address_families(left) == _address_families(right) ||
        throw(ArgumentError(
            "left and right addresses must have matching Fock-space structures"
        ))
    same_component_constraints = all(
        i -> isequal(
            _component_constraints(left_components[i]),
            _component_constraints(right_components[i]),
        ),
        eachindex(left_components),
    )
    if !isequal(num_particles(typeof(left)), num_particles(typeof(right))) ||
       !same_component_constraints
        throw(ArgumentError(
            "left and right addresses must have matching particle-number and occupation constraints"
        ))
    end
    return nothing
end

_component_constraints(component) = (
    num_particles(typeof(component)),
    Int(maximum_mode_occupation(typeof(component))),
)

function _flat_occupations(address::SingleComponentFockAddress)
    occupations = onr(address)
    return ntuple(i -> Int(occupations[i]), length(occupations))
end

function _flat_occupations(address::CompositeFS)
    return reduce(
        (flat, component) -> (flat..., _flat_occupations(component)...),
        address.components;
        init=(),
    )
end

@inline _occupation_projection(occupations, modes) =
    ntuple(i -> occupations[modes[i]], length(modes))

function _environment_modes(::Val{N}, selected_modes) where {N}
    return ntuple(i -> begin
        environment_index = 0
        for mode in 1:N
            if !(mode in selected_modes)
                environment_index += 1
                environment_index == i && return mode
            end
        end
        throw(BoundsError(selected_modes, i))
    end, N - length(selected_modes))
end

function _component_limits(components)
    limits = map(components) do component
        fixed_count = num_particles(typeof(component))
        max_per_mode = Int(maximum_mode_occupation(typeof(component)))
        if ismissing(fixed_count)
            (
                Base.checked_mul(max_per_mode, num_modes(component)),
                nothing,
                max_per_mode,
            )
        else
            fixed_count = Int(fixed_count)
            (fixed_count, fixed_count, max_per_mode)
        end
    end
    return map(first, limits), map(limit -> limit[2], limits), map(last, limits)
end

function _subsystem_basis(
    component_indices,
    mode_capacities,
    max_particles,
    minimum_particles,
)
    basis = NTuple{length(component_indices), Int}[]
    occupations = zeros(MVector{length(component_indices), Int})
    component_totals = zeros(MVector{length(max_particles), Int})

    function visit(mode_index)
        if mode_index > length(component_indices)
            for component in eachindex(minimum_particles)
                if component_totals[component] < minimum_particles[component]
                    return
                end
            end
            push!(basis, ntuple(i -> occupations[i], length(occupations)))
            return
        end
        component = component_indices[mode_index]
        maximum_occupation = min(
            mode_capacities[mode_index],
            max_particles[component] - component_totals[component],
        )
        for occupation in 0:maximum_occupation
            occupations[mode_index] = occupation
            component_totals[component] += occupation
            visit(mode_index + 1)
            component_totals[component] -= occupation
        end
    end
    visit(1)
    return basis
end

function _fermion_sign(address, selected_modes)
    inversions = 0
    offset = 0
    for component in _components(address)
        n_modes = num_modes(component)
        if component isa FermiFS
            occupations = onr(component)
            for a in 1:n_modes, b in 1:(a - 1)
                offset + a in selected_modes && !(offset + b in selected_modes) &&
                    (inversions += Int(occupations[a]) * Int(occupations[b]))
            end
        end
        offset += n_modes
    end
    return isodd(inversions) ? -1 : 1
end