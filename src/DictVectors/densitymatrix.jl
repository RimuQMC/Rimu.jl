using ..Hamiltonians: ModeBasedDensityMatrix, _density_matrix_dot_from_local

function _density_matrix_allgather(vector::PDVec{K, V}) where {K, V}
    local_vector = localpart(vector)
    local_pairs = Pair{K, V}[]
    sizehint!(local_pairs, length(local_vector))
    for (address, value) in pairs(local_vector)
        push!(local_pairs, address => convert(V, value))
    end

    send_buffer = NestedSegmentedBuffer{Pair{K, V}}(1)
    append_collections!(send_buffer, (local_pairs,))
    recv_buffer = NestedSegmentedBuffer{Pair{K, V}}(1)
    mpi_exchange_allgather!(
        send_buffer, recv_buffer, mpi_comm(vector.communicator)
    )
    return recv_buffer.buffer
end

function _density_matrix_local_data(vector::PDVec)
    return is_distributed(vector) ? _density_matrix_allgather(vector) : localpart(vector)
end
_density_matrix_local_data(vector::AbstractDVec) = localpart(vector)

function Interfaces.dot_from_right(
    left::AbstractDVec, op::ModeBasedDensityMatrix, right::AbstractDVec
)
    local_left = _density_matrix_local_data(left)
    local_right = _density_matrix_local_data(right)
    return _density_matrix_dot_from_local(local_left, op, local_right)
end

function _density_matrix_dot_in_order(left, op, right)
    return dot_from_right(left, op, right)
end

# The generic Hermitian shortcut conjugates a swapped result, but matrix results
# also require transposing their axes. Keep the input order to avoid that copy.
function LinearAlgebra.dot(
    ::Interfaces.IsHermitian,
    left::AbstractDVec,
    op::ModeBasedDensityMatrix,
    right::AbstractDVec,
)
    return _density_matrix_dot_in_order(left, op, right)
end

function LinearAlgebra.dot(
    ::Interfaces.IsHermitian,
    left::PDVec,
    op::ModeBasedDensityMatrix,
    right::PDVec,
    _w=nothing,
)
    return _density_matrix_dot_in_order(left, op, right)
end
