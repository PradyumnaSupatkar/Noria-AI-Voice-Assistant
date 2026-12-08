"""The fixed, killable UI Automation worker process (window reads and single control actions)."""

import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread

WORKER_TIMEOUT = 5.0
MAX_INPUT_BYTES = 8192      # Must match noria.desktop.worker.
MAX_OUTPUT_BYTES = 131072


def _bounded_exchange(process, encoded):
    output = bytearray()

    def read():
        with process.stdout as stream:
            while len(output) <= MAX_OUTPUT_BYTES:
                chunk = stream.read(min(8192, MAX_OUTPUT_BYTES + 1 - len(output)))
                if not chunk:
                    return
                output.extend(chunk)
            try:
                process.kill()
            except OSError:
                pass

    def write():
        try:
            with process.stdin as stream:
                stream.write(encoded)
        except OSError:
            pass

    reader = Thread(target=read, daemon=True)
    writer = Thread(target=write, daemon=True)
    reader.start()
    writer.start()
    process.wait(timeout=WORKER_TIMEOUT)
    reader.join(timeout=.5)
    return bytes(output) if not reader.is_alive() else b""


def run_worker(request):
    """Only this fixed Python worker can be started; no shell or arbitrary argv."""
    process = None
    frozen = getattr(sys, "frozen", False)
    try:
        encoded = json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > MAX_INPUT_BYTES:
            return {"status": "error"}
        command = ([str(Path(sys.executable).resolve().with_name("NoriaUIA.exe"))] if frozen
                   else [sys.executable, "-B", "-m", "noria.desktop.worker"])
        options = ({"env": {**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"},
                    "cwd": str(Path(command[0]).parent)} if frozen else {})
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), shell=False, **options,
        )
        output = (_bounded_exchange(process, encoded) if frozen
                  else process.communicate(encoded, timeout=WORKER_TIMEOUT)[0])
        if process.returncode != 0 or len(output) > MAX_OUTPUT_BYTES:
            return {"status": "error"}
        result = json.loads(output.decode("utf-8"))
        return result if type(result) is dict else {"status": "error"}
    except subprocess.TimeoutExpired:
        if process is not None:
            try:
                process.kill()
            except OSError:
                pass
            try:
                process.wait(timeout=.5) if frozen else process.communicate(timeout=.5)
            except (subprocess.TimeoutExpired, OSError):
                pass
        return {"status": "timeout"}
    except KeyboardInterrupt:
        if process is not None:
            if process.poll() is None:
                try:
                    process.kill()
                except OSError:
                    pass
            try:
                process.wait(timeout=.5) if frozen else process.communicate(timeout=.5)
            except (subprocess.TimeoutExpired, OSError, ValueError):
                pass
        raise
    except OSError:
        return {"status": "unavailable"}
    except (ValueError, TypeError):
        return {"status": "error"}
    finally:
        if process is not None and not frozen:
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    stream.close()
