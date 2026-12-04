"""Stop the Julia worker if the machine is running out of RAM."""

import os
from pathlib import Path
import signal
import subprocess

import psutil


def memory_limits():
    """
    Find any finite Linux cgroup v2 memory limits that apply to this job.

    If no cgroup limits are available, the RAM check uses the system memory reported by psutil.

    # Returns:
    - list: The cgroup directories and their limits in bytes.
    """
    root = Path('/sys/fs/cgroup')
    try:
        entries = Path('/proc/self/cgroup').read_text().splitlines()
    except OSError:
        return []
    limits = []
    for entry in entries:
        if not entry.startswith('0::'):
            continue
        group = root / entry[3:].lstrip('/')
        for directory in (group, *group.parents):
            if directory != root and root not in directory.parents:
                break
            try:
                limit = int((directory / 'memory.max').read_text())
            except (OSError, ValueError):
                continue
            limits.append((directory, limit))
    return limits


def available_memory(limits):
    """
    Read the available RAM, allowing for any stricter cgroup limit.

    # Arguments:
    - limits::list: The cgroup directories and their limits in bytes.

    # Returns:
    - tuple: The available and total memory, in bytes.
    """
    memory = psutil.virtual_memory()
    available, total = memory.available, memory.total
    for directory, limit in limits:
        try:
            used = int((directory / 'memory.current').read_text())
            # Inactive file pages can be reclaimed under the cgroup limit as well.
            for line in (directory / 'memory.stat').read_text().splitlines():
                if line.startswith('inactive_file '):
                    used -= int(line.split()[1])
                    break
        except (OSError, ValueError):
            continue
        available = min(available, max(0, limit - max(0, used)))
        total = min(total, limit)
    return available, total


def stop_worker(worker):
    """
    Stop the Julia worker. On POSIX systems, stop its process group as well.

    # Arguments:
    - worker::Popen: The Julia process for this job.
    """
    try:
        if os.name == 'posix':
            os.killpg(worker.pid, signal.SIGTERM)
        else:
            worker.terminate()
    except ProcessLookupError:
        pass
    try:
        worker.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        if os.name == 'posix':
            try:
                os.killpg(worker.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            worker.kill()
        worker.wait()


def run_julia(command, settings):
    """
    Run one Julia worker while keeping a reserve of RAM for the system.

    # Arguments:
    - command::list[str]: The Julia command to run.
    - settings::str: The resolved job and system list in JSON.

    # Returns:
    - tuple: The exit status and the memory error message if the worker had to stop.
    """
    limits = memory_limits()
    with subprocess.Popen(command, stdin=subprocess.PIPE, text=True,
                          start_new_session=os.name == 'posix') as worker:
        try:
            # A retried communicate() never resumes an unfinished write, so finish it here.
            try:
                worker.stdin.write(settings)
                worker.stdin.close()
            except BrokenPipeError:
                pass
            while True:
                try:
                    return worker.wait(timeout=0.2), None
                except subprocess.TimeoutExpired:
                    pass
                free, total = available_memory(limits)
                # The larger working reserve is applied before allocations in Julia.
                if free < min(512 * 2**20, total // 8) and worker.poll() is None:
                    stop_worker(worker)
                    return worker.returncode, (
                        f'Stopped the Julia worker with only {free / 2**20:.0f} MiB of RAM available. '
                        'Use fewer threads, lower the grid resolution, or select fewer transitions.')
        except BaseException:
            if worker.poll() is None:
                stop_worker(worker)
            raise
