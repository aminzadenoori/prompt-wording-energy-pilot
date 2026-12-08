#!/usr/bin/env python
"""Pilot execution: smoke tests, reference workload, paired D1 runs, evaluation.

  python run_experiment.py run [--models qwen,llama,...]   # gated: smoke -> start ref -> main -> end ref
  python run_experiment.py smoke [--models ...]            # technical checks only
  python run_experiment.py status                          # progress from raw logs
  python run_experiment.py evaluate                        # after ALL inference (Apptainer harnesses)

Design (protocol §6-7):
  * Ollama 0.40.21 in Apptainer (--nv), OLLAMA_NUM_PARALLEL=1, OLLAMA_MAX_LOADED_MODELS=1, verified from the
    server process environment. One request in flight; one model loaded.
  * Cross-request cache: Ollama has no switch to disable prompt/KV-cache reuse, so the model is unloaded and
    reloaded before EVERY measured individual call (outside the measurement window). Verified in smoke tests:
    without reload a repeated prompt is partly served from cache (lower prompt_eval_count); with reload it is
    evaluated in full. Inside a reference BLOCK (5 identical consecutive calls, one window) no reload is
    possible; prompt_eval_count per call is recorded.
  * Energy: CodeCarbon OfflineEmissionsTracker, tracking_mode=machine, measure_power_secs=1, one task per
    measured unit (start_task immediately before the HTTP request, stop_task immediately after the response).
    NVML cumulative GPU energy counter read before/after as complementary evidence.
  * Resumable: append-only JSONL; a call is done when it has a record with status 'ok'. The manifest order is
    frozen in data/manifest and is never regenerated. SIGUSR1/SIGTERM (Slurm --signal) -> finish the current
    call, measure the end boundary of the current session, exit cleanly.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import requests

from pilot.common import DATA, RESULTS, ROOT, load_config, sha256, write_json

RAW = RESULTS / "raw"
MAX_ATTEMPTS = 3  # per main call (identical settings); all attempts kept
KWH_TO_J = 3_600_000
STOP_REQUESTED = False


def _request_stop(signum, frame):  # noqa: ARG001
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(f"[signal {signum}] stop requested: finishing current call, then end boundary", flush=True)


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # torn last line after a kill: ignore, it will be redone
                pass
    return out


# ============================================================================ Ollama server
class OllamaServer:
    def __init__(self, cfg: dict, session_dir: Path):
        self.cfg = cfg
        self.port = self._free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.log = open(session_dir / "ollama_server.log", "w")
        env = {"OLLAMA_HOST": f"127.0.0.1:{self.port}",
               "OLLAMA_MODELS": str(ROOT / "external" / "ollama_models"),
               "OLLAMA_NUM_PARALLEL": str(cfg["runtime"]["ollama_num_parallel"]),
               "OLLAMA_MAX_LOADED_MODELS": str(cfg["runtime"]["ollama_max_loaded_models"]),
               "OLLAMA_KEEP_ALIVE": "-1", "OLLAMA_NOPRUNE": "1", "OLLAMA_NO_CLOUD": "1"}
        self.env = env
        cmd = ["apptainer", "exec", "--nv", "--cleanenv", "--env", ",".join(f"{k}={v}" for k, v in env.items()),
               str(ROOT / "containers" / "ollama.sif"), "ollama", "serve"]
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(120):
            try:
                requests.get(self.url + "/api/version", timeout=2)
                break
            except requests.RequestException:
                time.sleep(1)
        else:
            raise RuntimeError("ollama server did not start")

    @staticmethod
    def _free_port() -> int:
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        p = s.getsockname()[1]
        s.close()
        return p

    def verify_env(self) -> dict:
        """Read the environment of the actual `ollama serve` process (child of apptainer)."""
        found = {}
        for pid in [p for p in os.listdir("/proc") if p.isdigit()]:
            try:
                cmdline = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
                if len(cmdline) >= 2 and cmdline[0].endswith(b"ollama") and cmdline[1] == b"serve":
                    envs = dict(kv.split(b"=", 1) for kv in open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
                                if b"=" in kv)
                    if envs.get(b"OLLAMA_HOST", b"").decode() == f"127.0.0.1:{self.port}":
                        found = {k.decode(): v.decode() for k, v in envs.items() if k.startswith(b"OLLAMA_")}
            except (OSError, ValueError):
                continue
        ok = found.get("OLLAMA_NUM_PARALLEL") == "1" and found.get("OLLAMA_MAX_LOADED_MODELS") == "1"
        return {"ok": ok, "server_env": found}

    def post(self, path: str, body: dict, timeout: float = 1800) -> dict:
        r = requests.post(self.url + path, json=body, timeout=timeout)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
        return r.json()

    def loaded(self) -> list[str]:
        return [m["name"] for m in requests.get(self.url + "/api/ps", timeout=10).json().get("models", [])]

    def unload_all(self) -> None:
        for name in self.loaded():
            self.post("/api/generate", {"model": name, "keep_alive": 0}, timeout=300)
        for _ in range(300):
            if not self.loaded():
                return
            time.sleep(0.2)
        raise RuntimeError("model did not unload")

    def load(self, tag: str, num_ctx: int) -> float:
        t0 = time.perf_counter()
        self.post("/api/generate", {"model": tag, "keep_alive": -1, "options": {"num_ctx": num_ctx}}, timeout=900)
        assert self.loaded() == [tag] or self.loaded() == [tag + ":latest"], self.loaded()
        return time.perf_counter() - t0

    def stop(self) -> None:
        try:
            self.unload_all()
        except Exception:  # noqa: BLE001
            pass
        self.proc.terminate()
        try:
            self.proc.wait(30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


# ============================================================================ energy
class Meter:
    """CodeCarbon task per measured unit + NVML cumulative energy counter."""

    def __init__(self, cfg: dict, session_dir: Path):
        import pynvml
        from codecarbon import OfflineEmissionsTracker
        from codecarbon.emissions_tracker import BaseEmissionsTracker
        self.samples: list[float] = []
        if not getattr(BaseEmissionsTracker, "_rr437_wrapped", False):  # record each 1 s monitor tick
            orig = BaseEmissionsTracker._monitor_power

            def wrapped(tr, *a, **k):
                getattr(tr, "_rr437_ticks", []).append(time.perf_counter())
                return orig(tr, *a, **k)
            BaseEmissionsTracker._monitor_power = wrapped
            BaseEmissionsTracker._rr437_wrapped = True
        mc = cfg["measurement"]["codecarbon"]
        self.tracker = OfflineEmissionsTracker(
            project_name="saner-rr437-pilot", tracking_mode=mc["tracking_mode"],
            measure_power_secs=mc["measure_power_secs"], country_iso_code=mc["country_iso_code"],
            output_dir=str(session_dir), save_to_file=False, log_level="warning", allow_multiple_runs=True)
        self.tracker._rr437_ticks = self.samples
        pynvml.nvmlInit()
        self.nvml = pynvml
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]

    def describe(self) -> dict:
        hw = []
        for h in getattr(self.tracker, "_hardware", []):
            d = {"type": type(h).__name__, "repr": repr(h)[:300]}
            for attr in ("_mode", "_tracking_mode", "gpu_ids", "_model", "_tdp"):
                if hasattr(h, attr):
                    d[attr.strip("_")] = str(getattr(h, attr))[:200]
            hw.append(d)
        return {"codecarbon_hardware": hw, "nvml_device_count": len(self.handles),
                "nvml_devices": [self.nvml.nvmlDeviceGetName(h) for h in self.handles],
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "")}

    def _nvml_mj(self) -> list[int | None]:
        out = []
        for h in self.handles:
            try:
                out.append(self.nvml.nvmlDeviceGetTotalEnergyConsumption(h))
            except self.nvml.NVMLError:
                out.append(None)
        return out

    def start(self, name: str) -> None:
        self.samples.clear()
        self._nv0 = self._nvml_mj()
        self._t0 = time.perf_counter()
        self.tracker.start_task(name)

    def stop(self) -> dict:
        ed = self.tracker.stop_task()
        t1 = time.perf_counter()
        nv1 = self._nvml_mj()
        ticks = list(self.samples)
        gaps = [b - a for a, b in zip(ticks, ticks[1:])]
        g = lambda k: float(getattr(ed, k)) if ed is not None and getattr(ed, k, None) is not None else float("nan")  # noqa: E731
        rec = {
            "cpu_energy_kwh": g("cpu_energy"), "gpu_energy_kwh": g("gpu_energy"), "ram_energy_kwh": g("ram_energy"),
            "total_energy_kwh": g("energy_consumed"), "co2e_kg": g("emissions"),
            "cc_duration_s": g("duration"), "measurement_window_s": t1 - self._t0,
            "cc_monitor_ticks": len(ticks), "cc_max_tick_gap_s": max(gaps) if gaps else None,
            "nvml_energy_j": [((b - a) / 1000 if a is not None and b is not None else None)
                              for a, b in zip(self._nv0, nv1)],
        }
        for k in ("cpu", "gpu", "ram", "total"):
            rec[f"{k}_energy_j"] = rec[f"{k}_energy_kwh"] * KWH_TO_J
        return rec


def energy_valid(e: dict) -> tuple[bool, str]:
    bad = [k for k in ("cpu_energy_j", "gpu_energy_j", "ram_energy_j", "total_energy_j")
           if not (isinstance(e.get(k), float) and math.isfinite(e[k]) and e[k] > 0)]
    return (not bad), ("non-positive/nonfinite: " + ",".join(bad) if bad else "")


# ============================================================================ outputs
CODE_BLOCK = re.compile(r"```[ \t]*(?:python|py|python3)?[ \t]*\n(.*?)```", re.S | re.I)


def check_output(dataset: str, content: str, thinking: str) -> dict:
    reasoning = bool(thinking and thinking.strip()) or bool(re.search(r"<think>|</think>", content or ""))
    if dataset == "promise":
        label = (content or "").strip()
        valid = label in ("F", "NF")
        return {"valid_output": valid, "parsed": label if valid else None, "n_code_blocks": None,
                "reasoning_trace": reasoning}
    blocks = CODE_BLOCK.findall(content or "")
    return {"valid_output": len(blocks) == 1, "parsed": blocks[0] if len(blocks) == 1 else None,
            "n_code_blocks": len(blocks), "reasoning_trace": reasoning}


# ============================================================================ calls
class Runner:
    def __init__(self, cfg: dict, model: dict, server: OllamaServer, meter: Meter, session_id: str):
        self.cfg, self.m, self.srv, self.meter, self.session_id = cfg, model, server, meter, session_id
        g = cfg["generation"]
        self.options = {"temperature": g["temperature"], "seed": g["seed"], "num_ctx": g["num_ctx"],
                        "num_predict": g["num_predict"]}
        self.think_supported = "thinking" in model.get("_capabilities", [])

    def body(self, prompt: str) -> dict:
        b = {"model": self.m["ollama_tag"], "messages": [{"role": "user", "content": prompt}], "stream": False,
             "options": self.options, "keep_alive": -1}
        if self.think_supported:
            b["think"] = False
        return b

    def reload(self) -> float:
        """Unload, load, then (if configured) one unmeasured warm-up request.

        The probe of 2026-12-07 (data/provenance/gpu_probe_20261207.txt) showed ~2 s of lazy GPU initialisation in
        the first request after a load. The warm-up request absorbs it outside the measured window. Its text shares
        no content with any task prompt, so it cannot pre-fill the prompt cache for the measured call (only the
        chat-template header tokens are common, identically for every call)."""
        t0 = time.perf_counter()
        self.srv.unload_all()
        self.srv.load(self.m["ollama_tag"], self.options["num_ctx"])
        wu = self.cfg["generation"].get("warmup_after_reload")
        if wu and wu.get("enabled"):
            body = self.body(wu["prompt"])
            body["options"] = {**body["options"], "num_predict": int(wu["num_predict"])}
            self.srv.post("/api/chat", body)
        return time.perf_counter() - t0

    def measured_call(self, prompt: str, name: str, reload: bool = True) -> dict:
        reload_s = self.reload() if reload else None
        body = self.body(prompt)
        t_start = now()
        self.meter.start(name)
        t0 = time.perf_counter()
        try:
            resp, err = self.srv.post("/api/chat", body), None
        except Exception as e:  # noqa: BLE001
            resp, err = None, f"{type(e).__name__}: {e}"[:1000]
        latency = time.perf_counter() - t0
        energy = self.meter.stop()
        t_end = now()
        rec = {"session_id": self.session_id, "checkpoint": self.m["ollama_tag"], "timestamp_start": t_start,
               "timestamp_end": t_end, "latency_s": latency, "reload_s": reload_s, "request_body": body,
               "error": err, **energy}
        if resp is not None:
            msg = resp.get("message", {})
            rec.update({"response": msg.get("content", ""), "thinking": msg.get("thinking", ""),
                        "input_tokens": resp.get("prompt_eval_count"), "output_tokens": resp.get("eval_count"),
                        "done_reason": resp.get("done_reason"), "truncated": resp.get("done_reason") == "length",
                        "ollama_total_duration_ns": resp.get("total_duration"),
                        "ollama_load_duration_ns": resp.get("load_duration"),
                        "ollama_prompt_eval_duration_ns": resp.get("prompt_eval_duration"),
                        "ollama_eval_duration_ns": resp.get("eval_duration")})
        return rec


def classify(rec: dict, dataset: str, expected_input_tokens: int | None) -> dict:
    """status: ok | technical_failure. Invalid model outputs are 'ok' (retained, counted as failures later)."""
    reasons = []
    if rec.get("error"):
        reasons.append("request error")
    else:
        ok_e, why = energy_valid(rec)
        if not ok_e:
            reasons.append("energy reading " + why)
        load_ns = rec.get("ollama_load_duration_ns") or 0
        if load_ns > 2e9:
            reasons.append(f"model (re)load inside measurement window ({load_ns / 1e9:.1f}s)")
    out = {"status": "technical_failure" if reasons else "ok", "technical_failure_reason": "; ".join(reasons)}
    if not rec.get("error"):
        out.update(check_output(dataset, rec.get("response", ""), rec.get("thinking", "")))
        out["cache_full_prompt_eval"] = (rec.get("input_tokens") == expected_input_tokens
                                         if expected_input_tokens else None)
    return out


# ============================================================================ session pieces
def model_metadata(srv: OllamaServer, m: dict) -> dict:
    show = srv.post("/api/show", {"model": m["ollama_tag"], "verbose": False}, timeout=120)
    tags = requests.get(srv.url + "/api/tags", timeout=30).json().get("models", [])
    tag = next((t for t in tags if t["name"] in (m["ollama_tag"], m["ollama_tag"] + ":latest")), {})
    info = show.get("model_info", {}) or {}
    ctx = next((v for k, v in info.items() if k.endswith(".context_length")), None)
    return {
        "tag": m["ollama_tag"], "digest": tag.get("digest"), "size_bytes": tag.get("size"),
        "modified_at": tag.get("modified_at"), "details": show.get("details"),
        "parameter_count": info.get("general.parameter_count"), "context_length": ctx,
        "capabilities": show.get("capabilities", []), "template": show.get("template"),
        "system": show.get("system", ""), "parameters": show.get("parameters"),
        "modelfile": show.get("modelfile"), "license_head": (show.get("license") or "")[:200],
        "tokenizer": info.get("tokenizer.ggml.model"), "tokenizer_pre": info.get("tokenizer.ggml.pre"),
        "release_date": "missing (not in Ollama metadata)",
        "training_cutoff": "missing (not in Ollama metadata)",
        "supported_output_length": "missing (not in Ollama metadata; bounded by context_length)",
        "actual_generation_limit": None,
    }


def environment_snapshot(cfg: dict, srv: OllamaServer, meter: Meter) -> dict:
    import importlib.metadata as md

    def sh(cmd):
        try:
            return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.STDOUT, timeout=30).strip()
        except Exception as e:  # noqa: BLE001
            return f"unavailable ({type(e).__name__})"
    return {
        "ollama_version": requests.get(srv.url + "/api/version", timeout=10).json().get("version"),
        "ollama_image": cfg["runtime"]["ollama_image"], "codecarbon": md.version("codecarbon"),
        "nvidia_ml_py": md.version("nvidia-ml-py"),
        "gpu": sh("nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv,noheader"),
        "cuda_driver_api": sh("nvidia-smi | grep -o 'CUDA Version: [0-9.]*'"),
        "cpu": sh("lscpu | grep -E 'Model name|^CPU\\(s\\)|Socket'"),
        "ram": sh("free -g | head -2"), "rapl_readable": os.access("/sys/class/powercap/intel-rapl:0/energy_uj", os.R_OK),
        "slurm_job": os.environ.get("SLURM_JOB_ID", ""), "node_shared": "yes (accepted by authors 2026-12-07)",
        "server_env": srv.verify_env(), "meter": meter.describe(), "python": sys.version.split()[0],
        "cpu_warmup": "not run (deviation D1, authors' decision 2026-12-07)",
    }


def expected_tokens_table() -> dict:
    """User-message token counts per prompt and model (for prompt_eval_count cross-check)."""
    f = RAW / "expected_prompt_tokens.json"
    if f.exists():
        return json.loads(f.read_text())
    from pilot.eligibility import ntok
    out = {}
    for r in csv.DictReader(open(DATA / "manifest" / "prompts.csv")):
        out[r["prompt_id"]] = ntok((ROOT / r["path"]).read_text(encoding="utf-8"))
    write_json(f, out)
    return out


def prompt_text(pid: str) -> str:
    ds = {"PROMISE": "promise", "BCB": "bigcodebench", "BugsInPy": "bugsinpy"}[pid.split("-")[0]]
    return (DATA / "manifest" / "prompts" / ds / f"{pid}.txt").read_text(encoding="utf-8")


def dataset_of(pid: str) -> str:
    return {"PROMISE": "promise", "BCB": "bigcodebench", "BugsInPy": "bugsinpy"}[pid.split("-")[0]]


def smoke(runner: Runner, meter: Meter, overhead_store: dict) -> dict:
    """Technical checks for one checkpoint. Returns a dict with 'passed'."""
    m = runner.m
    exp = expected_tokens_table()
    checks, calls = {}, []
    # 1) 1-s sampling interval: idle 5 s task
    meter.start("smoke-sampling")
    time.sleep(5)
    e = meter.stop()
    checks["sampling"] = {"ticks_in_5s": e["cc_monitor_ticks"], "max_gap_s": e["cc_max_tick_gap_s"],
                          "passed": 4 <= e["cc_monitor_ticks"] <= 7 and (e["cc_max_tick_gap_s"] or 9) < 1.6}
    # 2) one call per dataset (P1-A of the first item in the frozen prompt list), full reload each
    plan = json.loads((DATA / "manifest" / "reference_plan.json").read_text())
    pids = [plan["prompt_ids"]["promise"], plan["prompt_ids"]["bigcodebench"]]
    bug = next(r["prompt_id"] for r in csv.DictReader(open(DATA / "manifest" / "prompts.csv"))
               if r["dataset"] == "bugsinpy" and r["prompt_id"].endswith("P1-A"))
    pids.append(bug)
    overheads = []
    for pid in pids:
        rec = runner.measured_call(prompt_text(pid), f"smoke-{pid}")
        c = classify(rec, dataset_of(pid), None)
        user_tok = exp[pid][m["key"]]
        ov = (rec.get("input_tokens") or 0) - user_tok
        overheads.append(ov)
        calls.append({"prompt_id": pid, **rec, **c, "user_message_tokens": user_tok, "template_overhead_tokens": ov})
    margin = runner.cfg["input_limits"]["chat_template_margin_tokens"]
    checks["no_reasoning_trace"] = {"passed": not any(c.get("reasoning_trace") for c in calls)}
    checks["energy_valid"] = {"passed": all(energy_valid(c)[0] for c in calls),
                              "detail": [energy_valid(c)[1] for c in calls]}
    checks["no_request_errors"] = {"passed": not any(c.get("error") for c in calls),
                                   "detail": [c.get("error") for c in calls]}
    g = runner.cfg["generation"]
    longest = max(v[m["key"]] for v in exp.values())
    fits = longest + max(overheads) + g["num_predict"] <= g["num_ctx"]
    checks["tokenizer_crosscheck"] = {
        "overheads": overheads, "assumed_margin": margin, "overhead_within_assumed_margin": max(overheads) <= margin,
        "longest_user_message_tokens": longest, "all_prompts_fit_context": fits,
        "passed": max(overheads) - min(overheads) <= 2 and 0 <= min(overheads) and fits,
        "note": "prompt_eval_count - tokenizer(user message) = chat-template overhead; must be ~constant (range <= 2), and "
                "longest prompt + measured overhead + num_predict <= num_ctx (the eligibility rule with the measured "
                "overhead instead of the assumed 128-token margin; e.g. Ministral's template adds ~545 tokens)"}
    checks["load_outside_window"] = {"passed": all((c.get("ollama_load_duration_ns") or 0) < 2e9 for c in calls),
                                     "load_ns": [c.get("ollama_load_duration_ns") for c in calls]}
    # 3) cache: same prompt twice WITHOUT reload, then once WITH reload
    p = prompt_text(pids[0])
    a = runner.measured_call(p, "smoke-cache-1", reload=True)
    b = runner.measured_call(p, "smoke-cache-2-noreload", reload=False)
    c3 = runner.measured_call(p, "smoke-cache-3-reload", reload=True)
    calls += [{"prompt_id": pids[0], "cache_probe": n, **r} for n, r in (("first", a), ("no_reload", b), ("reload", c3))]
    # Ollama reports the full prompt_eval_count even on a cache hit; the cache shows in prompt_eval_duration
    pe = lambda r: r.get("ollama_prompt_eval_duration_ns") or 0  # noqa: E731
    checks["cache"] = {"prompt_eval_ns_first": pe(a), "prompt_eval_ns_no_reload": pe(b), "prompt_eval_ns_after_reload": pe(c3),
                       "input_tokens": [a.get("input_tokens"), b.get("input_tokens"), c3.get("input_tokens")],
                       "cache_reuse_without_reload": pe(b) < 0.5 * pe(a),
                       "passed": pe(b) > 0 and pe(c3) > 2 * pe(b) and c3.get("input_tokens") == a.get("input_tokens"),
                       "note": "after reload the prompt must be evaluated in full: prompt_eval time > 2x the cached repeat"}
    # 4) one GPU visible to NVML and CodeCarbon (shared node: other users' GPUs must not be counted)
    gpu_hw = [h for h in meter.describe()["codecarbon_hardware"] if h["type"] == "GPU"]
    checks["single_gpu"] = {"nvml_device_count": len(meter.handles), "codecarbon_gpu": gpu_hw,
                            "passed": len(meter.handles) == 1}
    passed = all(v["passed"] for v in checks.values())
    overhead_store[m["key"]] = overheads[0] if len(set(overheads)) == 1 else None  # exact cache diagnostic only if constant
    return {"model": m["key"], "checkpoint": m["ollama_tag"], "passed": passed, "checks": checks,
            "calls": calls, "timestamp": now(), "session_id": runner.session_id}


def reference_boundary(runner: Runner, boundary: str, session_id: str, expected: dict, overhead: int | None,
                       n_individual: int | None = None) -> None:
    plan = json.loads((DATA / "manifest" / "reference_plan.json").read_text())
    key = runner.m["key"]
    order = plan["segment_order"][f"{key}:{boundary}"]
    for seg in order:
        if seg in ("promise_individual", "bcb_individual"):
            ds = "promise" if seg == "promise_individual" else "bigcodebench"
            pid = plan["prompt_ids"][ds]
            exp = expected[pid][key] + overhead if overhead is not None else None
            for i in range(1, (n_individual or plan["individual_calls_per_item"]) + 1):
                for attempt in range(1, 4):
                    rec = runner.measured_call(prompt_text(pid), f"ref-{boundary}-{ds}-{i}")
                    cls = classify(rec, ds, exp)
                    append_jsonl(RAW / "reference_individual.jsonl", {
                        "model_key": key, "boundary": boundary, "segment": seg, "prompt_id": pid, "dataset": ds,
                        "call_index": i, "attempt": attempt, **rec, **cls})
                    if cls["status"] == "ok":
                        break
        else:  # one block of 5 consecutive identical PROMISE calls = ONE measurement
            pid = plan["prompt_ids"]["promise"]
            for attempt in range(1, 4):
                runner.reload()
                body = runner.body(prompt_text(pid))
                t_start = now()
                runner.meter.start(f"ref-{boundary}-block")
                t0 = time.perf_counter()
                inner, err = [], None
                for j in range(plan["block_size"]):
                    s = time.perf_counter()
                    try:
                        r = runner.srv.post("/api/chat", body)
                        inner.append({"j": j + 1, "latency_s": time.perf_counter() - s,
                                      "response": r.get("message", {}).get("content", ""),
                                      "thinking": r.get("message", {}).get("thinking", ""),
                                      "input_tokens": r.get("prompt_eval_count"),
                                      "output_tokens": r.get("eval_count"), "done_reason": r.get("done_reason"),
                                      "ollama_load_duration_ns": r.get("load_duration")})
                    except Exception as e:  # noqa: BLE001
                        err = f"{type(e).__name__}: {e}"[:500]
                        break
                lat = time.perf_counter() - t0
                energy = runner.meter.stop()
                ok_e, why = energy_valid(energy)
                status = "ok" if (err is None and ok_e) else "technical_failure"
                append_jsonl(RAW / "reference_blocks.jsonl", {
                    "model_key": key, "boundary": boundary, "segment": seg, "prompt_id": pid,
                    "block_size": plan["block_size"], "attempt": attempt, "session_id": session_id,
                    "checkpoint": runner.m["ollama_tag"], "timestamp_start": t_start, "timestamp_end": now(),
                    "block_latency_s": lat, "calls": inner, "error": err, "status": status,
                    "technical_failure_reason": "" if status == "ok" else (err or why), **energy,
                    "total_energy_j_per_call": energy["total_energy_j"] / plan["block_size"],
                    "gpu_energy_j_per_call": energy["gpu_energy_j"] / plan["block_size"],
                    "note": "block measured as ONE unit; *_per_call = block total / 5; never stored as individual rows"})
                if status == "ok":
                    break


def check_gates(cfg: dict) -> dict:
    meta = json.loads((DATA / "manifest" / "manifest_meta.json").read_text())
    assert sha256(DATA / "manifest" / "manifest_main.csv") == meta["sha256_manifest_main"], "manifest changed"
    rows = list(csv.DictReader(open(DATA / "manifest" / "manifest_main.csv")))
    assert len(rows) == 2880, len(rows)
    log = {r["pair"]: r for r in csv.DictReader(open(DATA / "validation" / "validation_log.csv"))}
    used = {(r["dataset"], r["pair"]) for r in rows}
    bad = [p for p in used if log.get(f"{p[0]} {p[1]}", {}).get("decision") != "accepted"]
    if bad:
        sys.exit(f"REFUSING: instruction pairs not accepted in validation_log.csv: {bad}")
    for r in csv.DictReader(open(DATA / "manifest" / "prompts.csv")):  # prompts unchanged since freezing
        import hashlib
        assert hashlib.sha256((ROOT / r["path"]).read_bytes()).hexdigest() == r["sha256"], r["prompt_id"]
    return {"manifest_sha256": meta["sha256_manifest_main"], "rows": rows}


def done_calls() -> set[str]:
    return {r["call_id"] for r in read_jsonl(RAW / "main_calls.jsonl") if r.get("status") == "ok"}


def attempts_so_far(call_id: str) -> int:
    return sum(1 for r in read_jsonl(RAW / "main_calls.jsonl") if r.get("call_id") == call_id)


# ============================================================================ commands
def cmd_run(args, smoke_only=False) -> None:
    cfg = load_config()
    dry = getattr(args, "dry_run", 0) or 0
    if dry and RESULTS.resolve() == (ROOT / "results").resolve():
        sys.exit("--dry-run must write elsewhere: set RR437_RESULTS to a scratch directory")
    gates = check_gates(cfg)
    rows = gates["rows"]
    models = [m for m in cfg["models"] if not args.models or m["key"] in args.models.split(",")]
    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    expected = expected_tokens_table()
    overheads = json.loads((RAW / "template_overhead.json").read_text()) if (RAW / "template_overhead.json").exists() else {}

    for m in models:
        done = done_calls()
        n_att = {}
        for x in read_jsonl(RAW / "main_calls.jsonl"):
            n_att[x["call_id"]] = n_att.get(x["call_id"], 0) + 1
        exhausted = [r["call_id"] for r in rows if r["model_key"] == m["key"] and r["call_id"] not in done
                     and n_att.get(r["call_id"], 0) >= MAX_ATTEMPTS]
        if exhausted:
            print(f"[{m['key']}] {len(exhausted)} call(s) failed all {MAX_ATTEMPTS} attempts; reported as technical "
                  f"failures, not retried: {exhausted[:5]}", flush=True)
        todo = [r for r in rows if r["model_key"] == m["key"] and r["call_id"] not in done
                and n_att.get(r["call_id"], 0) < MAX_ATTEMPTS]
        if dry:
            todo = [r for ds in ("promise", "bigcodebench", "bugsinpy") for r in [x for x in todo if x["dataset"] == ds][:dry]]
        if not smoke_only and not todo:
            print(f"[{m['key']}] all main calls done")
            continue
        if STOP_REQUESTED:
            break
        session_id = f"{m['key']}-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
        sdir = RESULTS / "sessions" / session_id
        sdir.mkdir(parents=True, exist_ok=True)
        srv = OllamaServer(cfg, sdir)
        try:
            meter = Meter(cfg, sdir)
            envs = environment_snapshot(cfg, srv, meter)
            if not envs["server_env"]["ok"]:
                sys.exit(f"REFUSING: Ollama server env not sequential: {envs['server_env']}")
            meta = model_metadata(srv, m)
            meta["actual_generation_limit"] = cfg["generation"]["num_predict"]
            m["_capabilities"] = meta["capabilities"]
            write_json(sdir / "session.json", {"session_id": session_id, "model": m["key"], "started": now(),
                                               "environment": envs, "model_metadata": meta,
                                               "generation": cfg["generation"], "manifest_sha256": gates["manifest_sha256"]})
            runner = Runner(cfg, m, srv, meter, session_id)
            runner.reload()  # preload (warm-up of the CPU deliberately skipped: deviation D1)

            sm = smoke(runner, meter, overheads)
            append_jsonl(RAW / "smoke.jsonl", sm)
            write_json(RAW / "template_overhead.json", overheads)
            print(f"[{m['key']}] smoke {'PASSED' if sm['passed'] else 'FAILED'}: "
                  + json.dumps({k: v['passed'] for k, v in sm['checks'].items()}), flush=True)
            if not sm["passed"]:
                sys.exit(f"STOP: technical checks failed for {m['key']}; no paired data collected. See results/raw/smoke.jsonl")
            if smoke_only:
                continue

            reference_boundary(runner, "start", session_id, expected, overheads.get(m["key"]), 1 if dry else None)
            n = 0
            for r in todo:
                if STOP_REQUESTED:
                    break
                ds = r["dataset"]
                exp = expected[r["prompt_id"]][m["key"]] + overheads[m["key"]] if overheads.get(m["key"]) is not None else None
                for attempt in range(attempts_so_far(r["call_id"]) + 1, MAX_ATTEMPTS + 1):
                    rec = runner.measured_call(prompt_text(r["prompt_id"]), r["call_id"])
                    cls = classify(rec, ds, exp)
                    full = {**{k: r[k] for k in ("seq", "call_id", "dataset", "item_id", "checkpoint", "model_key",
                                                 "pair", "formulation", "workflow", "repetition", "prompt_id",
                                                 "prompt_sha256")},
                            "attempt": attempt, "intermediate_context_tokens": 0, **rec, **cls}
                    append_jsonl(RAW / "main_calls.jsonl", full)
                    rdir = RAW / "responses" / m["key"]
                    rdir.mkdir(parents=True, exist_ok=True)
                    (rdir / f"{r['call_id']}.a{attempt}.txt").write_text(rec.get("response") or "", encoding="utf-8")
                    if cls["status"] == "ok":
                        break
                    print(f"  technical failure {r['call_id']} attempt {attempt}: {cls['technical_failure_reason']}", flush=True)
                n += 1
                if n % 50 == 0:
                    print(f"[{m['key']}] {n}/{len(todo)} calls this session ({now()})", flush=True)
            reference_boundary(runner, "end", session_id, expected, overheads.get(m["key"]), 1 if dry else None)
            write_json(sdir / "session_end.json", {"ended": now(), "main_calls_this_session": n,
                                                   "stopped_early": STOP_REQUESTED})
        finally:
            srv.stop()
    if not smoke_only:
        cmd_status(args)


def cmd_status(args) -> None:  # noqa: ARG001
    rows = list(csv.DictReader(open(DATA / "manifest" / "manifest_main.csv")))
    recs = read_jsonl(RAW / "main_calls.jsonl")
    ok = {r["call_id"] for r in recs if r.get("status") == "ok"}
    from collections import Counter
    per = Counter(r["model_key"] for r in rows if r["call_id"] in ok)
    print(json.dumps({"planned_main": len(rows), "completed_main": len(ok), "per_model": per,
                      "attempt_records": len(recs), "technical_failures": sum(r.get("status") != "ok" for r in recs),
                      "reference_individual_records": len(read_jsonl(RAW / "reference_individual.jsonl")),
                      "reference_block_records": len(read_jsonl(RAW / "reference_blocks.jsonl"))}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "smoke", "status", "evaluate"):
        sp = sub.add_parser(name)
        sp.add_argument("--models", default="")
        sp.add_argument("--dry-run", type=int, default=0, metavar="N",
                        help="test only: N main calls per dataset per model, 1 reference call per item (needs RR437_RESULTS)")
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "smoke":
        cmd_run(args, smoke_only=True)
    elif args.cmd == "status":
        cmd_status(args)
    elif args.cmd == "evaluate":
        from pilot.evaluate import evaluate_all
        evaluate_all()


if __name__ == "__main__":
    main()
