import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
PYTHON = sys.executable

processes = []


def _start(name, args):
    print(f"[run] starting {name} ...")
    proc = subprocess.Popen([PYTHON] + args, cwd=str(BASE))
    processes.append((name, proc))
    return proc


def main():
    print("[run] Bengaluru Traffic AI orchestrator")
    _start("stream_producer", ["stream_producer.py"])
    time.sleep(2)
    _start("stream_analytics", ["stream_analytics.py"])
    time.sleep(2)
    api = _start("uvicorn (api:app)", ["-m", "uvicorn", "api:app",
                                       "--host", "0.0.0.0", "--port", "8000"])
    print("[run] all processes started. Press Ctrl+C to stop.")
    try:
        api.wait()
    except KeyboardInterrupt:
        print("\n[run] shutting down ...")
    finally:
        for name, proc in processes:
            if proc.poll() is None:
                print(f"[run] terminating {name}")
                proc.terminate()
        for name, proc in processes:
            try:
                proc.wait(timeout=5)
            except Exception:
                print(f"[run] killing {name}")
                proc.kill()
        print("[run] stopped.")


if __name__ == "__main__":
    main()
