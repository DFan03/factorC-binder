"""Pool of persistent Chai-1 worker processes. Every worker takes a shared GPU lock (flock -s) for its whole lifetime."""
import fcntl
import multiprocessing as mp
import os
from pathlib import Path
import queue
import shutil
import traceback

GPU_LOCK = os.environ.get("CHAI_GPU_LOCK", "<DATA_ROOT>/tmp/gpu.lock")


def _worker_main(wid, target_seq, cfg, spec, tasks, results):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    Path(GPU_LOCK).parent.mkdir(parents=True, exist_ok=True)
    lock = open(GPU_LOCK, "a")
    fcntl.flock(lock, fcntl.LOCK_SH)  # same as `flock -s`; released when the process exits
    import torch

    torch.set_num_threads(cfg["threads_per_worker"])
    from .predictor import ChaiPredictor

    pred = ChaiPredictor(target_seq, cfg)
    results.put({"ready": wid})
    while True:
        task = tasks.get()
        if task is None:
            break
        try:
            if task.get("states_cfg"):
                out = pred.score_multistate(
                    task["states_cfg"],
                    task.get("seq_vars") or task["seq"],
                    task["n_samples"],
                    task["seed"],
                    task["out_dir"],
                    step=task.get("step", 0),
                    total_steps=task.get("total_steps", 1),
                    core_ref_map=task.get("core_ref_map"),
                    core_positions_0based=task.get("core_positions_0based"),
                )
            else:
                out = pred.score(task["seq"], task["n_samples"], task["seed"], task["out_dir"], spec)
            out.update(task_id=task["task_id"], worker=wid, peak_gpu_mb=torch.cuda.max_memory_allocated() / 2**20)
            results.put(out)
        except Exception:  # report, never hang the driver
            results.put({"task_id": task["task_id"], "error": traceback.format_exc(), "sequence": task.get("seq", "")})


class WorkerPool:
    def __init__(self, n_workers, target_seq, cfg, spec):
        ctx = mp.get_context("spawn")
        self.tasks, self.results, self.n = ctx.Queue(), ctx.Queue(), n_workers
        self.procs = [ctx.Process(target=_worker_main, args=(i, target_seq, cfg, spec, self.tasks, self.results), daemon=True) for i in range(n_workers)]
        for p in self.procs:
            p.start()
        ready = 0
        while ready < n_workers:
            r = self._get(1800)
            ready += "ready" in r
        self._next = 0

    def _get(self, timeout):
        while True:
            try:
                return self.results.get(timeout=min(timeout, 30))
            except queue.Empty:
                if not all(p.is_alive() for p in self.procs):
                    raise RuntimeError("a Chai worker process died")
                timeout -= 30
                if timeout <= 0:
                    raise TimeoutError("no result from workers")

    def run(self, jobs, timeout=3600):
        """jobs: list of dict(seq, n_samples, seed, out_dir, ...). Returns results in the same order."""
        ids = {}
        for j in jobs:
            self._next += 1
            ids[self._next] = len(ids)
            self.tasks.put(dict(j, task_id=self._next))
        out = [None] * len(jobs)
        for _ in jobs:
            r = self._get(timeout)
            out[ids[r["task_id"]]] = r
        return out

    def close(self):
        for _ in self.procs:
            self.tasks.put(None)
        for p in self.procs:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()


def rmtree(path):
    shutil.rmtree(path, ignore_errors=True)
