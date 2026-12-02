"""A task container: the only place that talks to the container runtime (Docker, or Apptainer with RB_BACKEND)."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import uuid

BACKEND = os.environ.get("RB_BACKEND", "docker")              # docker | apptainer
SIF_DIR = os.environ.get("RB_SIF_DIR", "sif")                 # apptainer: <image with / and : as _>.sif
OVERLAY_DIR = os.environ.get("RB_OVERLAY_DIR", tempfile.gettempdir())


def sif_path(image: str) -> str:
    return os.path.join(SIF_DIR, image.replace("/", "_").replace(":", "_") + ".sif")


class Container:
    """A throwaway container of `image`, removed on exit. network: "none" or the backend's default network."""

    def __init__(self, image: str, workdir: str = "/", network: str = "none", mem: str = "8g", cpus: float = 4.0):
        self.image, self.workdir, self.name = image, workdir, f"rb-{uuid.uuid4().hex[:12]}"
        if BACKEND == "apptainer":   # an instance with a writable overlay; no per-container memory or CPU limits
            self.overlay = tempfile.mkdtemp(prefix=self.name, dir=OVERLAY_DIR)
            net = ["--net", "--network", "none"] if network == "none" else []
            subprocess.run(["apptainer", "instance", "start", "--overlay", self.overlay, "--containall",
                            "--no-mount", "tmp,home", *net, sif_path(image), self.name], check=True, capture_output=True)
        else:
            subprocess.run(["docker", "run", "-d", "--rm", "--name", self.name, f"--memory={mem}", f"--cpus={cpus}",
                            f"--network={'none' if network == 'none' else 'bridge'}", "--entrypoint", "", image,
                            "sleep", "infinity"], check=True, capture_output=True)

    def _exec(self, cwd: str, stdin: bool = False) -> list[str]:
        if BACKEND == "apptainer":
            return ["apptainer", "exec", "--cleanenv", "--pwd", cwd, f"instance://{self.name}", "env", "HOME=/root"]
        return ["docker", "exec", *(["-i"] if stdin else []), "-w", cwd, self.name]

    def sh(self, cmd: str, timeout: int = 600, cwd: str | None = None) -> tuple[int, str]:
        """Run a bash command. Returns (exit code, stdout and stderr merged); exit 124 means it timed out."""
        if "\0" in cmd:   # argv cannot carry a NUL byte: tell the agent instead of failing the episode
            return 2, "error: the command contains a NUL byte; write it with printf escapes instead"
        argv = self._exec(cwd or self.workdir) + ["timeout", "-k", "5", str(timeout), "bash", "-lc", cmd]
        try:
            p = subprocess.run(argv, capture_output=True, timeout=timeout + 60)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"container exec hung: {cmd[:80]}")   # the host is wedged: an infrastructure error
        return p.returncode, (p.stdout + p.stderr).decode("utf-8", "replace")

    def write(self, path: str, content: str) -> None:
        subprocess.run(self._exec(self.workdir, stdin=True) + ["bash", "-c", f"cat > '{path}'"],
                       input=content.encode(), check=True, capture_output=True)

    def close(self) -> None:
        if BACKEND == "apptainer":
            subprocess.run(["apptainer", "instance", "stop", "-F", self.name], capture_output=True)
            subprocess.run(["chmod", "-R", "u+rwX", self.overlay], capture_output=True)
            shutil.rmtree(self.overlay, ignore_errors=True)
        else:
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
