"""One GPU per host. Invoked by the controller with a fixed reviewed plan."""
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata as packages
import json
import os
from pathlib import Path
import platform
import re
import shlex
import signal
import socket
import subprocess
import sys
import time

from . import ops_sft
from .domains import digest, require
from .pack import file_hash, persist_once, read, tree_hash

# The worker protocol is intentionally small. A future veRL adapter must provide
# its own reviewed recipe and evidence, not silently fall back to a TRL run.
WORKERS = {"sft": "coforge_evolve.spark_sft", "grpo": "coforge_evolve.spark_grpo"}


def code_digest():
    return digest({p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")})


def checkpoint_digest(path):
    files = {}
    require(path.is_dir() and not path.is_symlink(), "invalid checkpoint")
    for item in path.rglob("*"):
        require(not item.is_symlink(), "unexpected link in checkpoint")
        if item.is_file():
            with item.open("rb") as handle:
                files[str(item.relative_to(path))] = hashlib.file_digest(handle, "sha256").hexdigest()
    return digest(files)


def topology(hosts, port, python, timeout):
    nodes = hosts.split(",") if hosts else []
    require(0 <= len(nodes) <= 4 and len(set(n.lower() for n in nodes)) == len(nodes)
            and all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}", n) for n in nodes),
            "use 1-4 unique hostnames or omit --hosts to run locally")
    require(1024 <= port <= 65535 and 60 <= timeout <= 604800, "invalid port or wall time")
    require(Path(python).is_absolute(), "worker interpreter must be absolute")
    return dict(hosts=nodes, world_size=len(nodes) or 1, port=port, timeout=timeout,
                python=python, cwd=str(Path(__file__).resolve().parents[1]))


def commands(binding, approval):
    cluster = binding["cluster"]
    commands = []
    for rank, host in enumerate(cluster["hosts"] or [None]):
        argv = [cluster["python"], "-m", "coforge_evolve.spark_node", binding["output"],
                str(rank), approval]
        if host:
            remote = "cd " + shlex.quote(cluster["cwd"]) + " && exec " + shlex.join(argv)
            argv = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                    "-o", "StrictHostKeyChecking=yes", host, remote]
        commands.append(argv)
    return commands


def launch(binding, approval):
    output = Path(binding["output"])
    jobs = []
    deadline = time.monotonic() + binding["cluster"]["timeout"]
    try:
        for i, cmd in enumerate(commands(binding, approval)):
            with (output / f"rank-{i}.log").open("xb") as log:
                jobs.append(subprocess.Popen(cmd, cwd=binding["cluster"]["cwd"],
                                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT))
        while True:
            status = [p.poll() for p in jobs]
            require(all(x in (0, None) for x in status), "worker failed, reconcile private rank logs")
            if all(x == 0 for x in status):
                break
            require(time.monotonic() < deadline, "controller timeout, reconcile all nodes before resuming")
            time.sleep(0.5)
    except BaseException:
        # Shared cancellation also reaches remote ranks whose SSH session
        # has already disappeared. Each host enforces its own deadline.
        persist_once(output / "cancel.json", {"plan_digest": approval})
        raise
    finally:
        for p in jobs:
            if p.poll() is None:
                p.terminate()
        for p in jobs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def worker_argv(binding, rank):
    cluster = binding["cluster"]
    cmd = [cluster["python"], "-m"]
    if cluster["world_size"] > 1:
        cmd += ["torch.distributed.run", "--nnodes", str(cluster["world_size"]), "--nproc-per-node", "1",
                "--node-rank", str(rank), "--master-addr", cluster["hosts"][0],
                "--master-port", str(cluster["port"]), "--max-restarts", "0", "--module"]
    return cmd + [WORKERS[binding["backend"]], binding["output"]]


def runtime():
    import torch

    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "need one visible BF16 GPU")
    require(torch.distributed.is_nccl_available(), "NCCL not available")
    device = torch.cuda.get_device_name()
    versions = {p: packages.version(p) for p in ("torch", "transformers", "trl", "peft", "accelerate", "datasets")}
    require(versions["trl"] == "1.21.0", "install trl==1.21.0")
    # Test a real CUDA kernel as a wheel may import without supporting GB10.
    tensor = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16)
    require((tensor @ tensor)[0, 0].item() == 16, "BF16 kernel test failed")
    return dict(host=socket.gethostname(), device=device, architecture=platform.machine(),
                cuda=torch.version.cuda, python=platform.python_version(), versions=versions,
                capability=list(torch.cuda.get_device_capability()))


@contextmanager
def reserve():
    # One host-wide Spark GPU for this Unix account. OS releases the advisory
    # lock on exit. A detached child keeps the lock until its own exit.
    import tempfile
    lock_dir = Path(tempfile.gettempdir()) / f"coforge-spark-{os.getuid()}"
    lock_dir.mkdir(mode=0o700, exist_ok=True)
    require(not lock_dir.is_symlink() and lock_dir.stat().st_uid == os.getuid()
            and not lock_dir.stat().st_mode & 0o077, "use a private host-local lock directory")
    with (lock_dir / "gpu.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield f.fileno()


def _validate(output, rank, approval):
    intent = read(output / "intent.json")
    binding = intent["binding"]
    recipe = binding["recipe"]
    require(digest(binding) == approval == intent["plan_digest"] and str(output) == binding["output"]
            and 0 <= rank < binding["cluster"]["world_size"]
            and binding["code_digest"] == code_digest() and recipe == read(output / "recipe.json")
            and not (output / "receipt.json").exists(), "worker plan changed or already completed")
    model, snapshot = ops_sft._model(recipe["model_name_or_path"], None)
    require(model == recipe["model_name_or_path"] and snapshot == binding["model_snapshot"],
            "training weights changed")
    if binding["backend"] == "sft":
        require(file_hash(output / "sft.jsonl") == binding["sft_sha256"], "changed worker dataset")
    else:
        require(tree_hash(Path(binding["split"])) == binding["split_digest"], "changed rollout tasks")
    if binding["parent"]:
        parent = binding["parent"]
        require(ops_sft._verify(Path(parent["path"]) / "adapter", recipe) == parent["hashes"],
                "changed parent adapter")
    if binding["resume"]:
        require(checkpoint_digest(Path(recipe["resume_from_checkpoint"])) == binding["resume"]["sha256"],
                "changed recovery checkpoint")
    return binding


def runtimes(output, n):
    records = [read(output / f"runtime-{i}.json") for i in range(n)]
    require(len({r["host"] for r in records}) == n and
            len({digest({k: v for k, v in r.items() if k != "host"}) for r in records}) == 1,
            "need distinct hosts and matching runtimes")
    return records


def _supervise(argv, lock, cancel, deadline):
    def stop(*_):
        raise InterruptedError("worker interrupted")

    handlers = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGHUP)}
    proc = None
    try:
        proc = subprocess.Popen(argv, start_new_session=True, pass_fds=(lock,))
        while proc.poll() is None:
            require(not cancel.exists() and time.monotonic() < deadline, "training cancelled or timed out")
            time.sleep(0.5)
        require(proc.returncode == 0, "trainer failed")
    finally:
        for s, handler in handlers.items():
            signal.signal(s, handler)
        if proc and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def run(output, rank, approval):
    with reserve() as lock:
        binding = _validate(output, rank, approval)
        cluster = binding["cluster"]
        os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_DISABLED="true",
                          HF_DATASETS_CACHE=str(output / f"datasets-{rank}"))
        info = runtime()
        if binding["recipe"].get("quantization") == "nf4":
            info["versions"]["bitsandbytes"] = packages.version("bitsandbytes")
        if binding["backend"] == "grpo":
            # vLLM runs on a separate host. The client only needs HTTP.
            for package in ("openenv", "kernels", "aiohttp", "triton"):
                info["versions"][package] = packages.version(package)
        require(persist_once(output / f"runtime-{rank}.json", info), "already attempted this rank")
        n = cluster["world_size"]
        deadline = time.monotonic() + cluster["timeout"]
        cancel = output / "cancel.json"
        while not all((output / f"runtime-{i}.json").is_file() for i in range(n)):
            require(not cancel.exists() and time.monotonic() < deadline, "worker rendezvous aborted")
            time.sleep(0.5)
        runtimes(output, n)
        require(not cancel.exists(), "cancelled before launch")
        _supervise(worker_argv(binding, rank), lock, cancel, deadline)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:] == ["--doctor"]:
        with reserve():
            print(json.dumps(runtime(), indent=2))
    else:
        run(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
