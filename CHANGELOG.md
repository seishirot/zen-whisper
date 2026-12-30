# Changelog

All notable changes to ZenWhisper are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
The version is `[project].version` in `pyproject.toml`; releases are tagged
`vX.Y.Z`. The macOS backend package (`macos/backend`) is versioned separately.

## [Unreleased]

### Added

- Cohere Transcribe 2 Nano through the optional Windows CrispASR runtime
  (Q8 on CUDA, Q4_K on CPU).

### Changed

- The Windows tray lists engines by model name: Cohere Nano, Cohere 2B, Whisper
  and Haas-ja. Reazon K2, Qwen3-ASR and Parakeet are selected in the settings
  window or `config.toml`.

### Security

- Update Transformers to 5.25.1 in the Qwen extras and the macOS backend lock
  for GHSA-p9cj-vqc4-6qf6, which requires huggingface-hub 2.x.
- Accept Pillow advisory GHSA-rr9w-vmjp-9cg9 until a fixed release exists;
  ZenWhisper does not use the affected ImageMath functions.

## [1.2.1] - 2026-12-06

### Security

- Update filelock to 4.3.2 in the application and macOS backend locks
  (minimum 4.3.0) for advisories published against 4.2.6, including
  GHSA-fmp2-7mgr-gp5h and GHSA-22wc-j8c9-7gxg.

## [1.2.0] - 2026-12-06

### Added

- Live input level meter in the Windows/Python recording overlay. While
  recording it scrolls a waveform of the last second: grey for silence, green
  for voice, red for clipping.
- Optional quiet-speech boost (`[recording] normalize_audio`, off by default):
  raises the recording toward a -3 dBFS peak before recognition, by at most
  `normalize_max_gain_db` (20 dB).
- A tray notice, at most once per launch, when a recording's peak stays below
  `[recording] low_level_warning_dbfs` (-26 dBFS), suggesting more input gain.
  It can be turned off with `low_level_warning`. All three settings are in the
  settings window's recording tab.
- Haas-ja CPU engine in the macOS native app.

### Changed

- The Windows/Python overlay is a compact 110×32 widget without a title bar.
  Click it to start or stop recording, drag it to move it, and right-click it
  to hide it. The microphone icon and the state text are shown while idle or
  processing, with animated dots while transcribing or proofreading.

### Fixed

- Audio captured before a recording stream error is kept and transcribed, and
  a recording whose transcription fails, or whose model is not ready yet, is
  saved under `recovery/` instead of being dropped. When pasting fails, the
  transcript stays on the clipboard.
- The overlay moves back on screen when it is shown after a monitor change.
- macOS: recording no longer switches a Bluetooth headset into call mode, and
  enabling Launch at Login works on macOS 26.

## [1.1.0] - 2026-11-08

### Added

- Experimental Windows CPU engine **Haas-ja (CPU)** using the Haas-ja-v1.0
  ONNX conversion with ONNX Runtime (`engine = "haas-ja"`, `int8` or
  `int4-onecomp`). The model is pinned to a full commit and every file is
  verified by SHA-256 on first load. It is not the default.
- Optional Windows CrispASR engine with explicit runtime/model setup, and a
  named NVIDIA GPU selector shared by the CUDA engines.
- Windows-native, non-streaming Qwen3-ASR through Transformers (`-hf` models).
- ReazonSpeech K2 fast CPU engine (optional `reazon` extra).
- Apple Silicon macOS menu bar app with native settings and postprocessing.
- Structured settings window, domain profiles with dictionary replacement and
  optional CLI postprocessors (Codex, Claude Code, Kiro CLI, Ollama).
- Submit-after-paste hotkey, recording elapsed-time overlay and RDP-safe
  external controls on Windows.
- Benchmark tooling that reports strict and lenient CER side by side, with a
  `rescore` command for retained runs.
- Pre-push privacy gate (`tools/check_publish_safety.py`) with gitleaks, and a
  Secret scan CI workflow.

### Changed

- Voice activity detection uses the bundled Silero ONNX model through
  sherpa-onnx instead of PyTorch; plain Windows installs no longer pull Torch.
- Python dependencies, build tooling and model sources are pinned and
  hash-verified (supply-chain hardening).
- Windows global hotkey lifecycle hardened; microphones are refreshed and
  recording onsets preserved.
- Distribution metadata declares `MIT AND Apache-2.0` and ships
  `LICENSES/` and `THIRD_PARTY_NOTICES.md`.

### Security

- Update locked dependencies to versions that fix published advisories:
  Pillow 13.0.0, certifi 2026.10.23, urllib3 2.8.0, anyio 4.14.2,
  filelock 4.2.6, fsspec 2026.9.0, msgpack 1.2.4, setuptools 84.2.1 and the
  benchmark-only pyarrow 23.0.1 (root and macOS backend locks). The minimum
  versions are enforced through `constraint-dependencies`.
- The optional Qwen3-ASR extras (`qwen3`, `qwen3-cuda`) now use PyTorch 2.13
  instead of 2.10, which removes the remaining PyTorch advisory exceptions.
  The Transformers path was re-checked on CPU and on CUDA (Turing GPU). The
  `qwen3-cuda` build is CUDA 12.6, which does not include kernels for
  RTX 50-series (sm_120) GPUs, as before.

### Fixed

- Model load failures are reported instead of failing silently.
- Windows launcher startup and macOS paste reliability.
- CrispASR startup issues found in review.

## [1.0.0] - 2026-06-15

- Initial public release.

[Unreleased]: https://github.com/seishirot/zen-whisper/compare/v1.2.1...HEAD
[1.2.1]: https://github.com/seishirot/zen-whisper/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/seishirot/zen-whisper/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/seishirot/zen-whisper/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/seishirot/zen-whisper/releases/tag/v1.0.0
