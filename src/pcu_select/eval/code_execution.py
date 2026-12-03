"""Disposable-container execution records for HumanEval completions."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from uuid import uuid4

LOG_BYTES = 64 * 1024


def inspect_code_image(image: str) -> dict:
    """Resolve a locally installed image through the running Docker daemon."""
    if shutil.which("docker") is None:
        raise RuntimeError("HumanEval requires Docker for isolated code evaluation")
    try:
        result = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image],
                                capture_output=True, text=True, timeout=15, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("HumanEval Docker daemon did not respond") from exc
    if result.returncode:
        detail = result.stderr.strip()
        raise RuntimeError(f"HumanEval image is unavailable; start Docker and run docker pull {image}: {detail}")
    image_id = result.stdout.strip()
    if not image_id:
        raise RuntimeError("Docker did not report the HumanEval image identity")
    return {"runtime": "docker", "requested_image": image, "image_id": image_id}


def humaneval_program(prompt: str, completion: str, test: str, entry_point: str) -> str:
    if not re.fullmatch(r"[A-Za-z_]\w*", entry_point):
        raise ValueError("invalid HumanEval entry point")
    return prompt + completion + "\n" + test + f"\ncheck({entry_point})\n"


def _read_log(path: Path) -> tuple[str, bool]:
    with path.open("rb") as stream:
        payload = stream.read(LOG_BYTES + 1)
    return payload[:LOG_BYTES].decode("utf-8", errors="replace"), len(payload) > LOG_BYTES


def _execution_program(code: str, marker: bytes) -> str:
    # The harness records success only after exec returns. SystemExit is a failed
    # solution, and os._exit cannot emit this completion record.
    return (
        "import os\n"
        "def run(write=os.write, fd=os.dup(2)):\n"
        "    try:\n"
        f"        exec({code!r}, {{}})\n"
        "    except BaseException:\n"
        "        import traceback\n"
        "        traceback.print_exc()\n"
        "        raise SystemExit(1)\n"
        f"    write(fd, {marker!r})\n"
        "run()\n"
    )


def execute_humaneval_result(code: str, *, image: str, timeout: float) -> dict:
    """Execute code without host mounts or network and retain its actual outcome.

    Runtime errors are distinct from failed solutions. Logs are spooled to files
    while the process runs, so generated output does not accumulate in RAM.
    """
    if timeout <= 0:
        raise ValueError("code timeout must be positive")
    name = "pcu-eval-" + uuid4().hex
    marker = ("\nPCU_TEST_COMPLETED_" + uuid4().hex + "\n").encode()
    command = ["docker", "run", "--rm", "--pull=never", "--name", name, "--network=none",
               "--read-only", "--memory=512m", "--cpus=1", "--pids-limit=32",
               "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=65534:65534",
               "--tmpfs=/tmp:rw,noexec,nosuid,size=32m", "-i", image, "python", "-I", "-S", "-"]
    started = time.perf_counter()
    record = {"status": "runtime_error", "passed": False, "returncode": None,
              "started_at": datetime.now(timezone.utc).isoformat(), "image": image,
              "runtime": "docker", "command": command, "timeout_sec": timeout,
              "program": code, "test_completed": False}
    with tempfile.TemporaryDirectory(prefix="pcu-code-output-") as directory:
        stdout, stderr = Path(directory) / "stdout", Path(directory) / "stderr"
        with stdout.open("w") as out, stderr.open("w") as err:
            try:
                result = subprocess.run(command, input=_execution_program(code, marker), text=True,
                                        stdout=out, stderr=err,
                                        timeout=timeout, check=False)
                record["returncode"] = result.returncode
                if result.returncode not in (125, 126, 127):
                    record["status"] = "failed"
            except subprocess.TimeoutExpired:
                record["status"] = "timeout"
            except OSError as exc:
                err.write(str(exc))
            finally:
                try:
                    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=10, check=False)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    record["cleanup_error"] = str(exc)
        # Read the trailer independently of the bounded diagnostic log.
        with stderr.open("r+b") as stream:
            size = stream.seek(0, 2)
            if size >= len(marker):
                stream.seek(-len(marker), 2)
                record["test_completed"] = stream.read() == marker
                if record["test_completed"]:
                    stream.truncate(size - len(marker))
        record["passed"] = record["returncode"] == 0 and record["test_completed"]
        if record["passed"]:
            record["status"] = "passed"
        record["stdout"], record["stdout_truncated"] = _read_log(stdout)
        record["stderr"], record["stderr_truncated"] = _read_log(stderr)
    record.update(elapsed_sec=time.perf_counter() - started,
                  finished_at=datetime.now(timezone.utc).isoformat())
    return record


def execute_humaneval(code: str, *, image: str, timeout: float) -> bool:
    """Compatibility wrapper for callers that only need a solution's pass flag."""
    result = execute_humaneval_result(code, image=image, timeout=timeout)
    if result["status"] == "runtime_error":
        raise RuntimeError("HumanEval Docker runtime failed: " + result["stderr"])
    return bool(result["passed"])
