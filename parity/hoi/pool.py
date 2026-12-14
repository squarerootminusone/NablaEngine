"""Several scenes of a stage at once. A scene's wall time is one single-threaded compile of its engine program (about
two minutes) followed by seconds of GPU work, so scenes are run side by side, one core each."""
import os
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def default_jobs():
    env = os.environ.get("HOI_JOBS")
    if env:
        return max(1, int(env))
    return 1


def atomic_write(path, text):
    """Write a result so that a reader in another process never sees half of it."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _owner():
    return f"{socket.gethostname()} {os.getpid()} {os.environ.get('SLURM_JOB_ID', '')}"


def _alive(owner):
    """Whether the worker that wrote a lock may still be running. A lock from another SLURM job counts as dead once
    that job has left the queue; one from this host as dead once its process is gone. Unknown: alive."""
    parts = owner.split()
    if len(parts) < 2:
        return None   # an old lock without an owner: only its age can tell
    host, pid, job = parts[0], parts[1], parts[2] if len(parts) > 2 else ""
    if job and job != os.environ.get("SLURM_JOB_ID", ""):
        try:
            r = subprocess.run(["squeue", "-h", "-j", job], capture_output=True, text=True, timeout=30)
            return bool(r.stdout.strip()) if r.returncode == 0 else False
        except (OSError, subprocess.TimeoutExpired):
            return True
    if host == socket.gethostname():
        try:
            os.kill(int(pid), 0)
            return True
        except ProcessLookupError:
            return False
        except (PermissionError, ValueError):
            return True
    return True


def claim(path, stale_after=3600.0):
    """Atomically claim a scene for this worker (another worker on the same stage skips it). Returns whether it is
    ours. The lock records its owner (host, pid, SLURM job); a lock whose owner is gone (a job killed at its time
    limit) or that is older than stale_after seconds is taken over."""
    path = Path(path)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, _owner().encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:
            alive = _alive(path.read_text())
            if alive is None:
                alive = time.time() - path.stat().st_mtime < stale_after
            if alive:
                return False
            path.write_text(_owner())
        except FileNotFoundError:
            return claim(path, stale_after)
        return True


def run_all(names, work, jobs):
    """work(name) for every name, jobs at a time; yields (name, result) as they finish."""
    if jobs <= 1:
        for n in names:
            yield n, work(n)
        return
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = {ex.submit(work, n): n for n in names}
        for f in as_completed(futs):
            yield futs[f], f.result()
