"""Prepare and launch an external processor with its declared dependencies."""
import errno
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import contextmanager


@contextmanager
def _environment_lock(path):
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EDEADLK):
                        raise
                    time.sleep(0.25)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _event(**value):
    print(json.dumps(value), flush=True)


def _install_dependencies(script, requirements, base_python, cache_root):
    identity = "\0".join((str(script), str(requirements), base_python))
    cache_key = hashlib.sha256(identity.encode("utf-8") + b"\0" + requirements.read_bytes()).hexdigest()
    cache = cache_root / cache_key
    cache.mkdir(parents=True, exist_ok=True)
    environment = cache / "venv"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    root = Path(__file__).resolve().parents[1]
    uv = root / ".tools" / "uv" / ("uv.exe" if os.name == "nt" else "uv")
    install = ([str(uv), "--no-config", "pip", "install", "--python", str(python)]
               if uv.is_file() else [str(python), "-m", "pip", "install"])

    _event(event="status", state="setup", message=f"Installing processor dependencies from {requirements.name}…")
    with _environment_lock(cache / "setup.lock"):
        ready = cache / "venv-ready"
        if not ready.is_file() or not python.is_file():
            create = [base_python, "-m", "venv", str(environment)]
            if uv.is_file():
                create.append("--without-pip")
            subprocess.run(create, cwd=script.parent, stdin=subprocess.DEVNULL, check=True)
            ready.touch()
        subprocess.run([*install, "--requirement", str(requirements)], cwd=script.parent,
                       stdin=subprocess.DEVNULL, check=True,
                       env={**os.environ, "UV_CACHE_DIR": str(root / ".cache" / "uv")})
    return python


def main(script, requirements, base_python, cache_root):
    script, requirements, cache_root = map(Path, (script, requirements, cache_root))
    try:
        python = _install_dependencies(script, requirements, base_python, cache_root)
        print(f"Processor interpreter: {python}", flush=True)
        _event(event="processor_launch")
        return subprocess.call([str(python), str(script), "--stdio"], cwd=script.parent)
    except (OSError, subprocess.SubprocessError) as exc:
        _event(event="error", message=f"Could not prepare or start {script.parent.name}.",
               details=str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
