"""Ephemeral Linux Docker executor. No host execution fallback."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import uuid

LANGUAGES = {
    "python": ("main.py", "python3 -I /work/main.py < /input/stdin.txt"),
    "cpp": ("main.cpp", "g++ -std=c++17 -O0 -Wall -Wextra /work/main.cpp -o /work/main && /work/main < /input/stdin.txt"),
    "java": ("Main.java", "javac -J-Xmx256m /work/Main.java && java -Xmx256m -XX:ActiveProcessorCount=1 -cp /work Main < /input/stdin.txt"),
    "javascript": ("main.js", "node --max-old-space-size=256 /work/main.js < /input/stdin.txt"),
}


def validate_call(call):
    if not isinstance(call, dict) or set(call) - {"language", "code", "stdin"}:
        raise ValueError("execute_code fields: language, code, optional stdin")
    if call.get("language") not in LANGUAGES:
        raise ValueError("Supported languages: python, cpp, java, javascript")
    for key in ("code", "stdin"):
        value = call.get(key, "")
        if not isinstance(value, str) or len(value.encode()) > 100_000:
            raise ValueError("Code/stdin must be strings under 100 KB")
    if not call.get("code", "").strip():
        raise ValueError("Code is empty")


def bounded_process(args, timeout, limit):
    """Drain both pipes, retain at most limit bytes total, stop output floods."""
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    buffers = [bytearray(), bytearray()]
    lock, overflow = threading.Lock(), threading.Event()
    def read(pipe, index):
        while True:
            raw = pipe.read(4096)
            if not raw:
                break
            with lock:
                free = max(0, limit - sum(map(len, buffers)))
                buffers[index].extend(raw[:free])
                if len(raw) > free:
                    overflow.set()
        pipe.close()
    threads = [threading.Thread(target=read, args=(pipe, i), daemon=True)
               for i, pipe in enumerate((proc.stdout, proc.stderr))]
    for thread in threads:
        thread.start()
    start = time.monotonic()
    status = "completed"
    while proc.poll() is None:
        if overflow.is_set() or time.monotonic() - start >= timeout:
            status = "output_limit" if overflow.is_set() else "timeout"
            proc.kill()
            break
        time.sleep(0.02)
    proc.wait()
    for thread in threads:
        thread.join(timeout=2)
    if overflow.is_set() and status == "completed":
        status = "output_limit"
    return {"status": status, "exit_code": proc.returncode,
            "stdout": buffers[0].decode("utf-8", errors="replace"),
            "stderr": buffers[1].decode("utf-8", errors="replace"),
            "truncated": overflow.is_set()}


class DockerExecutor:
    def __init__(self, config):
        self.config = config
        self.docker = shutil.which("docker")
        if not self.docker:
            raise RuntimeError("Docker is required for live code execution; no host fallback")
        self.image = config.get("image", "exam-code-runtime:0.1")
        result = subprocess.run([self.docker, "image", "inspect", self.image],
                                capture_output=True, text=True, timeout=20)
        if result.returncode:
            raise RuntimeError("Build the runtime image first; see README_ZH.md")
        # Execute the inspected immutable local ID, not a mutable image tag.
        metadata = json.loads(result.stdout)[0]
        self.image_id = metadata["Id"]
        if not self.image_id.startswith("sha256:"):
            raise RuntimeError("Docker did not return an immutable image ID")
        labels = metadata.get("Config", {}).get("Labels") or {}
        packages = labels.get("org.exam-harness.python-packages", "")
        self.python_packages = tuple(name for name in packages.split(",") if name.isidentifier())

    def command(self, folder, name, language):
        return [self.docker, "run", "--rm", "--pull=never", "--name", name,
                "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                "--user=65534:65534", "--pids-limit=128", "--cpus=1",
                "--memory=768m", "--memory-swap=768m", "--log-driver=none",
                "--ulimit", "fsize=16777216:16777216", "--ulimit", "nofile=128:128",
                "--tmpfs", "/work:rw,exec,nosuid,size=64m,mode=1777",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=32m,mode=1777",
                "--mount", "type=bind,src=" + str(folder) + ",dst=/input,readonly",
                "--workdir=/work", self.image_id, "sh", "-c",
                "cp /input/* /work/ && " + LANGUAGES[language][1]]

    def execute(self, call, timeout=None):
        validate_call(call)
        seconds = min(float(timeout or self.config.get("timeout_seconds", 15)),
                      float(self.config.get("timeout_seconds", 15)))
        if seconds <= 0:
            raise TimeoutError("No time left for code execution")
        name = "exam-harness-" + uuid.uuid4().hex
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="exam_harness_") as temporary:
            folder = Path(temporary).resolve()
            if "," in str(folder):
                raise ValueError("Docker bind mount path cannot contain a comma")
            filename = LANGUAGES[call["language"]][0]
            (folder / filename).write_text(call["code"], encoding="utf-8")
            (folder / "stdin.txt").write_text(call.get("stdin", ""), encoding="utf-8")
            folder.chmod(0o755)
            for file in folder.iterdir():
                file.chmod(0o644)
            try:
                result = bounded_process(self.command(folder, name, call["language"]), seconds,
                                         self.config.get("max_output_bytes", 16000))
            finally:
                # Killing docker's client alone does not stop the container.
                subprocess.run([self.docker, "rm", "-f", name], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=10)
        if result["status"] == "completed" and result["exit_code"] != 0:
            result["status"] = "execution_error"
        result.update(language=call["language"], elapsed_seconds=round(time.monotonic() - start, 3),
                      image_id=self.image_id)
        return result


TOOL = {"type": "function", "function": {"name": "execute_code",
        "description": "Compile/run one complete program in a fresh isolated container. No state persists. Java public class must be Main. C++17. No network or exam files. stdout/stderr and exit code are returned.",
        "parameters": {"type": "object", "properties": {
            "language": {"type": "string", "enum": list(LANGUAGES)},
            "code": {"type": "string"}, "stdin": {"type": "string"}},
            "required": ["language", "code"], "additionalProperties": False}}}
