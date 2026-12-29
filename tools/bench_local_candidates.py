"""Local-only evaluation of ASR candidates that the application does not ship yet.

Engines
  kanaria     Kanaria v1.0 ONNX (INT8 encoder) through the project's sherpa-onnx.
  haas-onnx   Haas-ja-v1.5 ONNX INT8 through the official Haas-ASR ``ondevice`` runner.
  haas-gguf   Haas-ja-v1.5 GGUF through a locally built official ``haas-gguf`` binary.
  speechcpp   A speech.cpp GGUF through ``speech worker`` (JSON Lines).

Scoring, frozen corpora and summaries are those of ``bench_asr_compare.py``, so runs
are comparable with its profiles and with ``bench_cohere.py``. Nothing is downloaded,
no application file imports this module, and all output stays in tools/bench_outputs.
Every run records the SHA-256 of the model files and binaries it used.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from tools.bench_asr_compare import (  # noqa: E402
    build_rows, default_lenient_terms_path, digest, lenient_terms_evidence, load_lenient_terms,
    local_output, summarize, write_json,
)

RATE = 16000


def quiet_chunks(audio: np.ndarray, seconds: float) -> list[np.ndarray]:
    from src.asr.haas import split_at_quiet_points

    return [audio[a:b] for a, b in split_at_quiet_points(audio, chunk_seconds=seconds, search_seconds=2.0,
                                                         window_seconds=0.1)]


class Kanaria:
    """``--prep official`` applies the published example's padding, fades and peak gain."""

    def __init__(self, args):
        import sherpa_onnx

        directory = args.model
        self.args = args
        self.files = [directory / name for name in ("encoder.q8.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")]
        extra = {"max_active_paths": 4} if args.search == "modified_beam_search" else {}
        self.model = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(self.files[0]), decoder=str(self.files[1]), joiner=str(self.files[2]), tokens=str(self.files[3]),
            num_threads=args.threads, sample_rate=RATE, feature_dim=80, decoding_method=args.search, provider="cpu", **extra)
        self.evidence = {"runtime": "sherpa-onnx", "version": sherpa_onnx.__version__, "search": args.search, "prep": args.prep}
        self.pid = os.getpid()

    def prepare(self, audio: np.ndarray) -> np.ndarray:
        if self.args.prep == "reazon":  # what the application's Reazon backend feeds: 0.5 s tail only
            return np.concatenate([audio, np.zeros(RATE // 2, dtype=np.float32)])
        audio = audio.copy()
        ramp = np.arange(160, dtype=np.float32) / 160
        audio[:160] *= ramp[:len(audio)]
        audio[-160:] *= (1 - ramp)[-len(audio):]
        peak = float(np.abs(audio).max())
        if peak > np.finfo(np.float32).eps:
            audio *= np.float32(0.95 / peak)
        return np.pad(audio, 5120)

    def transcribe(self, audio: np.ndarray) -> str:
        if not audio.size or not np.any(audio):
            return ""
        parts = []
        for chunk in quiet_chunks(audio, self.args.chunk_sec):
            if len(chunk) < 1600:
                continue
            stream = self.model.create_stream()
            stream.accept_waveform(RATE, self.prepare(chunk))
            self.model.decode_stream(stream)
            parts.append(stream.result.text.strip())
        return "".join(parts)

    def close(self):
        pass


class HaasOnnx:
    def __init__(self, args):
        sys.path.insert(0, str(args.haas_source))
        import onnxruntime
        from ondevice.onnx.boosting import Vocabulary
        from ondevice.onnx.run import OnnxTranscriber

        self.args = args
        self.files = sorted(p for p in args.model.iterdir() if p.is_file())
        self.model = OnnxTranscriber(args.model, provider="cpu", threads=args.threads)
        self.model._get_encoder()  # the official runner loads the encoder lazily
        self.vocabulary = Vocabulary.parse(args.words, alpha=None) if args.words else None
        self.evidence = {"runtime": "onnxruntime", "version": onnxruntime.__version__, "providers": self.model.providers,
                         "mode": args.mode, "words": len(args.words)}
        self.pid = os.getpid()

    def transcribe(self, audio: np.ndarray) -> str:
        if not audio.size or not np.any(audio):
            return ""
        return self.model.transcribe(audio, mode=self.args.mode, vocabulary=self.vocabulary).strip()

    def close(self):
        pass


class SpeechWorker:
    def __init__(self, args):
        from src.asr.crispasr import _ProcessJob

        self.args = args
        self.files = [args.model, args.binary]
        command = [str(args.binary), "worker", str(args.model), "--device", args.device_name, "--threads", str(args.threads)]
        self.log = open(args.output / "worker.stderr.local.txt", "w", encoding="utf-8")
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                        env=dict(os.environ, SPEECH_NO_UPDATE_CHECK="1"), creationflags=subprocess.CREATE_NO_WINDOW)
        self.job = _ProcessJob()
        self.job.assign(self.process.pid)
        self.pid = self.process.pid
        ready = json.loads(self.process.stdout.readline() or "{}")
        if ready.get("type") != "ready":
            raise RuntimeError(f"speech worker failed: {ready}")
        self.evidence = {"runtime": "speech.cpp", "version": ready.get("version"), "device": args.device_name, "mode": args.mode,
                         "words": len(args.words), "search": args.search}
        self.count = 0

    def request(self, audio: np.ndarray) -> str:
        self.count += 1
        name = f"r{self.count}"
        pcm = np.round(np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
        message = {"type": "transcribe", "id": name, "sample_rate": RATE}
        if self.args.mode:
            message["transcript_mode"] = self.args.mode
        if self.args.words:
            message["keywords"] = "\n".join(self.args.words)
        for line in ({"type": "chunk", "id": name, "seq": 0, "pcm": base64.b64encode(pcm).decode("ascii")}, message):
            self.process.stdin.write((json.dumps(line, ensure_ascii=False) + "\n").encode("utf-8"))
        self.process.stdin.flush()
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("speech worker closed stdout")
            reply = json.loads(line)
            if reply.get("id") == name:
                if reply["type"] == "end":
                    return reply["text"]
                if reply["type"] in ("error", "cancelled"):
                    raise RuntimeError(json.dumps(reply, ensure_ascii=False))

    def transcribe(self, audio: np.ndarray) -> str:
        if not audio.size or not np.any(audio):
            return ""
        return "".join(self.request(chunk) for chunk in quiet_chunks(audio, self.args.chunk_sec)).strip()

    def close(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=20)
        finally:
            self.job.close()
            self.log.close()


TIMING = re.compile(r"^(.*): audio ([\d.]+) s \| mel ([\d.]+) ms \| encoder ([\d.]+) ms \| decoder ([\d.]+) ms", re.M)


def run_haas_gguf(args, items: list[dict], result: dict) -> list[dict]:
    """The official binary has no resident offline protocol: one process reads every file.

    Per-file times are its own compute times (median of --repeats), without IPC.
    """
    from src.asr.crispasr import _ProcessJob
    from tools.bench_crispasr import GPUProbe
    from tools.bench_reazon_production import _windows_process_memory

    probes = args.output / "probes"
    probes.mkdir(parents=True, exist_ok=True)
    probe_audio = probe_signals(items)
    for name, audio in probe_audio.items():
        sf.write(probes / f"{name}.wav", audio, RATE, subtype="FLOAT")
    base = [str(args.binary), "-m", str(args.model), "--backend", args.backend, "--threads", str(args.threads),
            "--chunk-seconds", str(args.chunk_sec)]
    if args.mode:
        base += ["--mode", args.mode]
    for word in args.words:
        base += ["--word", word]
    env = dict(os.environ)

    def launch(extra: list[str], probe: bool) -> tuple[str, str, float, dict]:
        started = time.perf_counter()
        process = subprocess.Popen(base + extra, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=ROOT,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        job = _ProcessJob()
        job.assign(process.pid)
        peak: dict = {}
        stop = threading.Event()

        def poll():
            while not stop.is_set():
                value = _windows_process_memory(process.pid)
                if value:
                    peak["private_bytes"] = max(peak.get("private_bytes", 0), value["private_bytes"])
                stop.wait(0.03)

        watcher = threading.Thread(target=poll, daemon=True)
        watcher.start()
        gpu = GPUProbe(process.pid) if probe else None
        try:
            out, err = process.communicate(timeout=args.timeout)
            elapsed = time.perf_counter() - started
        finally:
            stop.set()
            watcher.join(2)
            if gpu:
                peak["gpu"] = gpu.close()
            job.close()
        out, err = out.decode("utf-8", "replace"), err.decode("utf-8", "replace")
        if process.returncode:
            raise RuntimeError(f"haas-gguf exit {process.returncode}: {err[-500:]}")
        return out, err, elapsed, peak

    out, err, elapsed, _ = launch(["-f", items[0]["audio"]], False)
    first = TIMING.search(err)
    compute = sum(float(first.group(i)) for i in (3, 4, 5)) / 1000
    result["cold_load_sec"] = elapsed - compute
    result["first_recognition_sec"] = compute
    files = [row["audio"] for row in items]
    out, err, _, peak = launch(["--warmup", "2", "--repeat", str(args.repeats)] + [v for f in files for v in ("-f", f)],
                               args.backend != "cpu")
    result["memory"], result["gpu_counters"] = {"peak_private_bytes": peak.get("private_bytes")}, peak.get("gpu")
    result["evidence"]["banner"] = err.strip().splitlines()[-1]
    texts = dict(line.split("\t", 1) for line in out.splitlines() if "\t" in line)
    times = {m.group(1): sum(float(m.group(i)) for i in (3, 4, 5)) / 1000 for m in TIMING.finditer(err)}
    out, _, _, _ = launch([v for name in probe_audio for v in ("-f", str(probes / f"{name}.wav"))], False)
    result["probes"] = {Path(line.split("\t", 1)[0]).stem: line.split("\t", 1)[1] for line in out.splitlines() if "\t" in line}
    (args.output / "haas-gguf.stderr.local.txt").write_text(err, encoding="utf-8")
    return [{"id": row["id"], "repeat": 0, "text": texts.get(row["audio"], ""), "elapsed_sec": times.get(row["audio"]),
             "status": "ok" if texts.get(row["audio"], "").strip() else "empty"} for row in items]


def probe_signals(items: list[dict]) -> dict[str, np.ndarray]:
    """Non-speech and very short inputs: any text returned for the first five is a hallucination."""
    rng = np.random.default_rng(0)
    speech, _ = sf.read(ROOT / items[0]["audio"], dtype="float32")
    clicks = np.zeros(RATE * 5, dtype=np.float32)
    for start in range(4000, len(clicks) - 400, 5600):
        clicks[start:start + 400] += (rng.standard_normal(400) * np.linspace(0.2, 0, 400)).astype(np.float32)
    hum = (0.01 * np.sin(2 * np.pi * 60 * np.arange(RATE * 5) / RATE)).astype(np.float32)
    return {
        "zeros-1s": np.zeros(RATE, dtype=np.float32),
        "noise-1s": (rng.standard_normal(RATE) * 0.003).astype(np.float32),
        "noise-10s": (rng.standard_normal(RATE * 10) * 0.003).astype(np.float32),
        "clicks-5s": clicks, "hum-5s": hum, "speech-0.5s": speech[:RATE // 2],
    }


def run_resident(args, items: list[dict], result: dict) -> list[dict]:
    from tools.bench_crispasr import GPUProbe
    from tools.bench_reazon_production import _windows_process_memory

    engine = {"kanaria": Kanaria, "haas-onnx": HaasOnnx, "speechcpp": SpeechWorker}[args.engine]
    started = time.perf_counter()
    backend = engine(args)
    result["cold_load_sec"] = time.perf_counter() - started
    result["evidence"].update(backend.evidence)
    peak, stop = [0], threading.Event()

    def poll():
        while not stop.is_set():
            peak[0] = max(peak[0], (_windows_process_memory(backend.pid) or {}).get("private_bytes", 0))
            stop.wait(0.05)

    threading.Thread(target=poll, daemon=True).start()
    gpu = GPUProbe(backend.pid) if args.engine == "speechcpp" and args.device_name != "cpu" else None
    outputs = []
    try:
        audios = {row["id"]: sf.read(ROOT / row["audio"], dtype="float32")[0] for row in items}
        started = time.perf_counter()
        backend.transcribe(audios[items[0]["id"]])
        result["first_recognition_sec"] = time.perf_counter() - started
        backend.transcribe(audios[items[0]["id"]])
        for repeat in range(args.repeats):
            for row in items:
                started = time.perf_counter()
                try:
                    text, status = backend.transcribe(audios[row["id"]]), None
                except Exception as exc:  # failures stay in the quality accounting
                    text, status = "", f"error: {type(exc).__name__}: {exc}"[:300]
                outputs.append({"id": row["id"], "repeat": repeat, "text": text, "elapsed_sec": time.perf_counter() - started,
                                "status": status or ("ok" if text else "empty")})
        result["probes"] = {name: backend.transcribe(audio) for name, audio in probe_signals(items).items()}
    finally:
        stop.set()
        if gpu:
            result["gpu_counters"] = gpu.close()
        result["memory"] = {"peak_private_bytes": peak[0]}
        result["files"] = {path.name: digest(path) for path in backend.files}
        backend.close()
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", choices=("kanaria", "haas-onnx", "haas-gguf", "speechcpp"), required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="frozen corpus from bench_asr_compare.py freeze")
    parser.add_argument("--model", type=Path, required=True, help="model directory (ONNX) or GGUF file")
    parser.add_argument("--binary", type=Path, help="haas-gguf or speech.exe")
    parser.add_argument("--haas-source", type=Path, help="Haas-ASR checkout (haas-onnx)")
    parser.add_argument("--backend", choices=("cpu", "cuda", "vulkan"), default="cpu", help="haas-gguf backend")
    parser.add_argument("--device-name", default="cpu", help="speech.cpp device from `speech devices`")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--search", choices=("greedy_search", "modified_beam_search"), default="greedy_search")
    parser.add_argument("--prep", choices=("official", "reazon"), default="official")
    parser.add_argument("--mode", choices=("verbatim", "intended"))
    parser.add_argument("--words-file", type=Path, help='custom vocabulary, one "written=reading,reading" per line')
    parser.add_argument("--chunk-sec", type=float, default=28.0)
    parser.add_argument("--selection", choices=("smoke", "representative", "full"), default="full")
    parser.add_argument("--corpora", nargs="+", choices=("public", "private", "boundary"), default=["public", "private", "boundary"])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--retain-transcripts", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = local_output(args.output)
    if (args.output / "summary.json").exists():
        parser.error("choose a new output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    args.words = [w.strip() for w in args.words_file.read_text(encoding="utf-8").splitlines() if w.strip()] if args.words_file else []
    os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads))

    plan = json.loads(args.manifest.read_text(encoding="utf-8"))
    chosen = set(plan["selections"][args.selection]) if args.selection != "full" else None
    items = [r for r in plan["items"] if r["corpus"] in args.corpora and (chosen is None or r["id"] in chosen)]
    for row in items:
        if digest(ROOT / row["audio"]) != row["sha256"]:
            parser.error("frozen audio checksum changed")
    terms_path = default_lenient_terms_path()
    terms = load_lenient_terms(terms_path)
    result: dict = {"status": "running", "profile": args.output.name, "evidence": {},
                    "arguments": {k: str(v) for k, v in vars(args).items() if k != "words"}}
    outputs: list[dict] = []
    try:
        if args.engine == "haas-gguf":
            result["files"] = {path.name: digest(path) for path in (args.model, args.binary)}
            outputs = run_haas_gguf(args, items, result)
            repeats = 1
        else:
            outputs = run_resident(args, items, result)
            repeats = args.repeats
        result["status"] = "passed"
    except Exception as exc:
        repeats = args.repeats
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:1000])
    rows, missing = build_rows(items, outputs, repeats, terms)
    if missing:
        result["status"] = "failed"
    probes = result.pop("probes", {})
    result["probe_chars"] = {name: len(text.strip()) for name, text in probes.items()}
    result.update(rows=rows, manifest_sha256=digest(args.manifest), runner_sha256=digest(Path(__file__)),
                  lenient_terms=lenient_terms_evidence(terms_path, terms), repeats=args.repeats,
                  environment={"python": sys.version, "platform": platform.platform(), "cpu": platform.processor()},
                  aggregates={c: summarize([r for r in rows if r["corpus"] == c]) for c in sorted({r["corpus"] for r in rows})})
    write_json(args.output / "summary.json", result)
    if args.retain_transcripts:
        write_json(args.output / "inference.local.json", {"outputs": outputs, "probes": probes})
    brief = {c: {k: a.get(k) for k in ("corpus_cer", "lenient_corpus_cer", "median_sec", "p95_sec", "median_rtf")}
             for c, a in result["aggregates"].items()}
    print(json.dumps({"run": args.output.name, "status": result["status"], "error": result.get("error"),
                      "cold": result.get("cold_load_sec"), "probes": result["probe_chars"], **brief}, ensure_ascii=False), flush=True)
    raise SystemExit(result["status"] != "passed")


if __name__ == "__main__":
    main()
