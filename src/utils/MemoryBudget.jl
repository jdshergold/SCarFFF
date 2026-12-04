# Check the RAM left for new arrays before starting a large calculation.

module MemoryBudget

using Printf

function available_workspace()
    """
    Return the RAM available for new arrays after leaving room for the system, in bytes.
    """
    total = Int128(Sys.total_memory())
    reserve = min(total ÷ 4, max(512 * 2^20, total ÷ 10))
    return max(0, Int128(Sys.free_memory()) - reserve)
end

function memory_blocks(stage, fixed_bytes, block_bytes, n_blocks, suggestion; available=available_workspace)
    """
    Fit as many independent blocks as possible in the available RAM.

    # Arguments:
    - stage::String: The calculation about to allocate memory.
    - fixed_bytes::Integer: The new arrays required regardless of the number of blocks.
    - block_bytes::Integer: The additional memory for each block.
    - n_blocks::Int: The preferred number of blocks.
    - suggestion::String: The job settings that can reduce the memory requirement.
    - available::Function: Return the workspace available in bytes.

    # Returns:
    - Int: The number of blocks that fit. At least one block must fit.
    """
    required = fixed_bytes + block_bytes * n_blocks
    bytes = available()
    if required > bytes
        # Previous stages may have left large arrays that are no longer used.
        GC.gc(true)
        bytes = available()
    end
    required <= bytes && return n_blocks

    if fixed_bytes + block_bytes > bytes
        minimum_gib = (fixed_bytes + block_bytes) / 2^30
        available_gib = bytes / 2^30
        error(@sprintf("Memory limit before %s. The arrays need at least %.2f GiB, with %.2f GiB available for this job. %s",
                       stage, minimum_gib, available_gib, suggestion))
    end
    return Int((bytes - fixed_bytes) ÷ block_bytes)
end

function check_memory(stage, bytes, suggestion)
    """
    Require enough RAM for a set of arrays that cannot be divided into smaller blocks.

    # Arguments:
    - stage::String: The calculation about to allocate memory.
    - bytes::Integer: The memory required by the new arrays.
    - suggestion::String: The job settings that can reduce the memory requirement.
    """
    memory_blocks(stage, bytes, 0, 1, suggestion)
    return nothing
end

end
