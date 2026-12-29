"""Local-only Cohere Transcribe 2 / Nano evaluation through a pinned CrispASR server.

Evaluation only: the application never imports this file. It reads the pinned
`tools/crispasr_cohere_eval_manifest.json`, verifies the setup receipt and model
hash, starts one resident `crispasr --server --backend cohere_v2` process on
127.0.0.1 with a bearer secret, and scores a frozen corpus with the same
strict/lenient metrics as `bench_asr_compare.py`. It downloads nothing, never
pastes, and writes only under tools/bench_outputs.

Transcript mode and hotwords are applied by cohere_v2 at model load (the server
does not forward them per request), so each setting is a separate run.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EVAL_MANIFEST = ROOT / "tools/crispasr_cohere_eval_manifest.json"
DEFAULT_HOTWORDS = "Codex,GitHub,CPU,GPU,API,HTTP,JSON,Python,Kubernetes"


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def resolve(manifest: dict, root: Path, device: str, model: str) -> tuple[Path, Path, dict]:
    runtime, profile = manifest["runtimes"][device], manifest["models"][model]
    directory = root / device
    executable = directory / runtime["asset"].removesuffix(".zip") / "crispasr.exe"
    receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
    if receipt.get("archive_sha256") != runtime["sha256"] or receipt.get("commit") != manifest["commit"]:
        raise ValueError("setup receipt does not match the pinned evaluation release")
    for name, spec in receipt["files"].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or path.stat().st_size != spec["size"] or sha256(path) != spec["sha256"]:
            raise ValueError(f"runtime file changed: {name}")
    model_path = root / "models" / profile["file"]
    if model_path.stat().st_size != profile["size"] or sha256(model_path) != profile["sha256"]:
        raise ValueError("model hash mismatch")
    return executable, model_path, receipt


def gpu_rows() -> list[dict]:
    raw = subprocess.check_output([shutil.which("nvidia-smi"), "--query-gpu=index,name,uuid,memory.free,memory.used,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True)
    keys = ("index", "name", "uuid", "free_mib", "used_mib", "utilization")
    return [dict(zip(keys, (v.strip() for v in line.split(",")))) for line in raw.splitlines()]


class Server:
    def __init__(self, executable: Path, model: Path, profile: dict, args, gpu: dict | None):
        from src.asr.crispasr import _ProcessJob

        self.token = secrets.token_urlsafe(32)
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            self.port = reservation.getsockname()[1]
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("CRISPASR_", "GGML_", "CUDA_"))}
        env.update({
            "CRISPASR_API_KEYS": self.token, "CUDA_VISIBLE_DEVICES": gpu["uuid"] if gpu else "-1",
            "OMP_NUM_THREADS": str(args.threads), "OPENBLAS_NUM_THREADS": str(args.threads),
            "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
            "PATH": os.pathsep.join([str(executable.parent), str(Path(os.environ["SystemRoot"]) / "System32")]),
        })
        argv = [str(executable), "--server", "--host", "127.0.0.1", "--port", str(self.port),
                "--server-workers", "1", "--no-warmup", "--backend", profile["backend"],
                "--model", "./" + model.name, "--language", "ja", "--threads", str(args.threads),
                "--gpu-backend", args.device, "--lid-backend", "off", "--no-auto-aligner",
                "--transcript-mode", args.mode]
        if args.device == "cpu":
            argv.append("--no-gpu")
        if args.hotwords:
            argv += ["--hotwords", args.hotwords]  # v0.8.59 CLI has no boost option; default boost
        self.argv = [a if a != self.token else "<redacted>" for a in argv]
        self.logs: list[str] = []
        self.job = _ProcessJob()
        self.process = subprocess.Popen(argv, cwd=model.parent, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                        creationflags=subprocess.CREATE_NO_WINDOW)
        self.job.assign(self.process.pid)
        self.process.stdin.close()  # EOF pipe: refuse interactive model download prompts.
        self.reader = threading.Thread(target=lambda: [self.logs.append(line.rstrip()[:2000]) for line in self.process.stdout], daemon=True)
        self.reader.start()

    def request(self, path: str, timeout: float, body: bytes | None = None, content_type: str = "") -> dict:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            headers = {"Authorization": "Bearer " + self.token} | ({"Content-Type": content_type} if content_type else {})
            connection.request("POST" if body is not None else "GET", path, body, headers)
            response = connection.getresponse()
            data = response.read()
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {data[:300]!r}")
            return json.loads(data)
        finally:
            connection.close()

    def wait_ready(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"server exited during load (code={self.process.returncode})")
            try:
                self.request("/v1/models", timeout=0.5)
                return
            except (OSError, http.client.HTTPException):
                time.sleep(0.05)
        raise TimeoutError("server load timed out")

    def transcribe(self, audio, timeout: float) -> str:
        from src.asr.crispasr import multipart_audio

        fields = {"language": "ja", "response_format": "json", "temperature": "0", "seed": "1", "beam_size": "1",
                  "vad": "false", "detect_language": "false", "lid_backend": "off", "no_auto_aligner": "true",
                  "stream": "false", "strict_pipeline": "true"}
        body, content_type = multipart_audio(audio, fields)
        result = self.request("/v1/audio/transcriptions", timeout, body, content_type)
        if "error" in result or not isinstance(result.get("text"), str):
            raise RuntimeError(f"invalid result: {str(result)[:300]}")
        return result["text"].strip()

    def close(self) -> None:
        self.job.close()
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=10)
        self.reader.join(timeout=2)


def run(args) -> int:
    import numpy as np
    import soundfile as sf
    from tools.bench_asr_compare import (build_rows, default_lenient_terms_path, digest, lenient_terms_evidence,
                                         load_lenient_terms, local_output, summarize, write_json)
    from tools.bench_crispasr import GPUProbe, process_snapshot
    from tools.bench_reazon_production import _windows_process_memory

    output = local_output(args.output)
    if (output / "summary.json").exists():
        raise ValueError("Choose a new output directory")
    manifest = json.loads(args.eval_manifest.read_text(encoding="utf-8"))
    profile = manifest["models"][args.model]
    plan = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected = set(plan["selections"][args.selection]) if args.selection != "full" else None
    items = [row for row in plan["items"] if row["corpus"] in args.corpora and (selected is None or row["id"] in selected)]
    for item in items:
        if digest(ROOT / item["audio"]) != item["sha256"]:
            raise ValueError("Frozen audio checksum changed")
    terms_path = args.lenient_terms or default_lenient_terms_path()
    terms = load_lenient_terms(terms_path)
    root = (ROOT / f"tools/bin/crispasr/v{manifest['version']}").resolve()
    started = time.perf_counter()
    executable, model_path, receipt = resolve(manifest, root, args.device, args.model)
    hash_sec = time.perf_counter() - started

    gpu = None
    if args.device == "cuda":
        gpu = next((row for row in gpu_rows() if int(row["index"]) == args.gpu_device), None)
        if gpu is None:
            raise ValueError(f"GPU index {args.gpu_device} not found")
        from src.gpu import CRISPASR_VRAM_MIB
        required = CRISPASR_VRAM_MIB.get(args.model, 2500)
        if int(gpu["free_mib"]) < required or int(gpu["utilization"]) > 35:
            print(json.dumps({"status": "deferred-resource-busy", "gpu": gpu, "required_free_mib": required}), flush=True)
            return 2
    result: dict = {
        "created_at": datetime.now(timezone.utc).isoformat(), "status": "running", "model": args.model,
        "profile": profile, "runtime": {"version": manifest["version"], "commit": manifest["commit"], "device": args.device,
                                        "archive_sha256": manifest["runtimes"][args.device]["sha256"]},
        "settings": {"mode": args.mode, "hotwords": args.hotwords or None, "timestamps": False, "beam_size": 1, "threads": args.threads, "vad": False},
        "gpu_before": gpu, "hash_verify_sec": hash_sec, "selection": args.selection, "corpora": args.corpora,
        "repeats": args.repeats,
    }
    outputs: list[dict] = []
    server = probe = None
    load_samples = decode_start = 0
    try:
        started = time.perf_counter()
        server = Server(executable, model_path, profile, args, gpu)
        if gpu:
            probe = GPUProbe(server.process.pid)
        server.wait_ready(args.load_timeout)
        result["cold_load_sec"] = time.perf_counter() - started  # process start + model load, hash excluded
        result["argv"] = server.argv
        load_samples = len(probe.samples) if probe else 0
        result["after_load"] = {"memory": _windows_process_memory(server.process.pid),
                                "modules": process_snapshot(server.process.pid)["nvidia_modules"]}
        first, _ = sf.read(ROOT / items[0]["audio"], dtype="float32")
        started = time.perf_counter()
        server.transcribe(first, args.timeout)
        result["first_recognition_sec"] = time.perf_counter() - started
        decode_start = len(probe.samples) if probe else 0
        for repeat in range(args.repeats):
            for job in items:
                audio, rate = sf.read(ROOT / job["audio"], dtype="float32")
                assert rate == 16000 and audio.ndim == 1
                started = time.perf_counter()
                try:
                    text, status = server.transcribe(audio, args.timeout), "ok"
                except Exception as exc:  # keep failures in quality accounting
                    text, status = "", f"error: {exc}"[:300]
                elapsed = time.perf_counter() - started
                outputs.append({"id": job["id"], "repeat": repeat, "text": text,
                                "status": status if (status != "ok" or text) else "empty", "elapsed_sec": elapsed})
                if server.process.poll() is not None:
                    raise RuntimeError("server exited during decoding")
        result["silence_text"] = server.transcribe(np.zeros(16000, dtype=np.float32), args.timeout)
        result["after_decode"] = {"memory": _windows_process_memory(server.process.pid),
                                  "snapshot": process_snapshot(server.process.pid)}
        result["status"] = "passed"
    except Exception as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc)[:1000])
    finally:
        if probe:
            samples = list(probe.samples)
            result["gpu_counters"] = probe.close() | {
                "load_phase_samples": load_samples,
                "peak_decode_dedicated_bytes": max((s.get("dedicated_bytes") or 0 for s in samples[decode_start:]), default=None),
            }
        if server:
            server.close()
            logs = server.logs
            (output).mkdir(parents=True, exist_ok=True)
            (output / "server.local.log").write_text("\n".join(logs), encoding="utf-8")
            result["build_line"] = next((line for line in logs if f"crispasr {manifest['version']}" in line), None)
            result["cuda_selected"] = any("using preferred GPU backend: CUDA" in line for line in logs)
            result["device_line"] = next((line for line in logs if "compute capability" in line), None)
            result["oom"] = any("out of memory" in line.casefold() for line in logs)
            result["unexpected_cpu_fallback"] = args.device == "cuda" and not result["cuda_selected"]
            result["exit_code"] = server.process.returncode
    hotword_list = [w.strip() for w in (args.hotwords or DEFAULT_HOTWORDS).split(",") if w.strip()]
    by_id = {row["id"]: row for row in items}
    inserted = 0
    for row in outputs:  # count hotword surfaces in hypotheses beyond the reference (false insertion proxy)
        reference = by_id[row["id"]]["reference"].casefold()
        for word in hotword_list:
            inserted += max(0, row["text"].casefold().count(word.casefold()) - reference.count(word.casefold()))
    result["hotword_surface_insertions"] = inserted
    rows, missing = build_rows(items, outputs, args.repeats, terms)
    if missing or any(row["status"] != "ok" for row in rows):
        result["non_ok_rows"] = sum(row["status"] != "ok" for row in rows)
    result.update(rows=rows, manifest_sha256=digest(args.manifest), runner_sha256=digest(Path(__file__)),
                  eval_manifest_sha256=digest(args.eval_manifest), lenient_terms=lenient_terms_evidence(terms_path, terms),
                  receipt_build_info=receipt.get("build_info", "")[:500],
                  environment={"python": sys.version, "platform": platform.platform(), "cpu": platform.processor()},
                  aggregates={c: summarize([r for r in rows if r["corpus"] == c]) for c in sorted({r["corpus"] for r in rows})})
    result["silence_returned_empty"] = None if "silence_text" not in result else not result.pop("silence_text").strip()
    write_json(output / "summary.json", result)
    if args.retain_transcripts:
        write_json(output / "inference.local.json", {"outputs": outputs})
    print(json.dumps({"model": args.model, "status": result["status"], "cold_load_sec": result.get("cold_load_sec"),
                      "aggregates": result["aggregates"]}, ensure_ascii=False), flush=True)
    return 0 if result["status"] == "passed" else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-manifest", type=Path, default=EVAL_MANIFEST,
                        help="pinned CrispASR release and models (default: the tracked evaluation manifest)")
    known, _ = parser.parse_known_args([a for a in sys.argv[1:] if a not in ("-h", "--help")])
    manifest = json.loads(known.eval_manifest.read_text(encoding="utf-8"))
    parser.add_argument("--manifest", type=Path, required=True, help="frozen corpus from bench_asr_compare.py freeze")
    parser.add_argument("--model", choices=manifest["models"], required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--gpu-device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--mode", choices=("verbatim", "clean"), default="verbatim")
    parser.add_argument("--hotwords", default="", help=f"comma list; e.g. {DEFAULT_HOTWORDS}")
    parser.add_argument("--selection", choices=("smoke", "representative", "full"), default="full")
    parser.add_argument("--corpora", nargs="+", choices=("public", "private", "boundary"), default=["public", "private"])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--load-timeout", type=float, default=300)
    parser.add_argument("--retain-transcripts", action="store_true")
    parser.add_argument("--lenient-terms", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
