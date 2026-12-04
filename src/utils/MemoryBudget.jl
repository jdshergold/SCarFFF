# Check the RAM left for new arrays before starting a large calculation.

module MemoryBudget

using Printf

function cgroup_memory()
    """
    Read the tightest cgroup v2 memory limit that applies to this process, and what it has used.

    A batch scheduler or container gives the job a slice of the machine, which the system totals
    know nothing about. Returns no limit where cgroup v2 is unavailable, as on macOS and Windows.

    # Returns:
    - tuple: The limit and the current usage in bytes, the limit being typemax(Int128) if unset.
    """
    limit, used = typemax(Int128), Int128(0)
    isfile("/proc/self/cgroup") || return limit, used
    try
        for line in eachline("/proc/self/cgroup")
            startswith(line, "0::") || continue
            group = joinpath("/sys/fs/cgroup", lstrip(line[4:end], '/'))
            # A limit on any ancestor binds this process, so take the tightest of them.
            while startswith(group, "/sys/fs/cgroup")
                text = tryread(joinpath(group, "memory.max"))
                value = text === nothing ? nothing : tryparse(Int128, text)
                if value !== nothing && value < limit
                    limit = value
                    current = tryread(joinpath(group, "memory.current"))
                    parsed = current === nothing ? nothing : tryparse(Int128, current)
                    used = parsed === nothing ? Int128(0) : parsed
                end
                parent = dirname(group)
                parent == group && break
                group = parent
            end
        end
    catch
        # An unreadable cgroup tree just means falling back to the system totals.
        return typemax(Int128), Int128(0)
    end
    return limit, used
end

function tryread(path)
    """
    Return the stripped contents of a file, or nothing if it cannot be read.
    """
    try
        return isfile(path) ? strip(read(path, String)) : nothing
    catch
        return nothing
    end
end

function available_workspace()
    """
    Return the RAM available for new arrays after leaving room for the system, in bytes.

    Any cgroup limit is honoured as well, so a batch job sizes its buffers against its own slice
    of the machine rather than the whole of it.
    """
    total = Int128(Sys.total_memory())
    free = Int128(Sys.free_memory())
    limit, used = cgroup_memory()
    if limit < total
        total = limit
        free = min(free, max(Int128(0), limit - used))
    end
    reserve = min(total ÷ 4, max(512 * 2^20, total ÷ 10))
    return max(0, free - reserve)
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
