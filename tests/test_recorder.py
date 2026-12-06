"""src.recorder の録音後処理テスト。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from threading import Event

import numpy as np
import pytest

import src.recorder as recorder_module
from src.audio_devices import ResolvedInputDevice
from src.config import RecordingConfig
from src.recorder import (
    _VAD_MODEL_PATH,
    _audio_level_stats,
    _finalize_recording_audio,
    _get_vad_model,
    _is_audio_too_quiet,
    _mono_from_stream_data,
    _resample_chunk,
    _stream_block_samples,
    _update_vad_state,
)


def test_finalize_recording_trims_long_trailing_silence() -> None:
    sr = 16000
    audio = np.arange(sr * 12, dtype=np.float32)

    result = _finalize_recording_audio(
        audio,
        sample_rate=sr,
        min_recording_sec=0.5,
        last_speech_sample=sr * 2,
    )

    assert result is not None
    expected_len = int(sr * 2.5)
    assert len(result) == expected_len
    np.testing.assert_array_equal(result, audio[:expected_len])


def test_finalize_recording_keeps_short_trailing_silence() -> None:
    sr = 16000
    audio = np.arange(int(sr * 2.3), dtype=np.float32)

    result = _finalize_recording_audio(
        audio,
        sample_rate=sr,
        min_recording_sec=0.5,
        last_speech_sample=sr * 2,
    )

    assert result is not None
    assert len(result) == len(audio)
    np.testing.assert_array_equal(result, audio)


def test_finalize_recording_preserves_onset_and_trims_only_trailing_silence() -> None:
    sr = 16000
    audio = np.arange(sr * 10, dtype=np.float32)

    result = _finalize_recording_audio(
        audio,
        sample_rate=sr,
        min_recording_sec=0.5,
        last_speech_sample=sr * 5,
    )

    assert result is not None
    expected_end = sr * 5 + int(round(sr * 0.5))
    np.testing.assert_array_equal(result, audio[:expected_end])


def test_finalize_recording_keeps_recording_start() -> None:
    sr = 16000
    audio = np.arange(sr * 2, dtype=np.float32)

    result = _finalize_recording_audio(
        audio,
        sample_rate=sr,
        min_recording_sec=0.5,
        last_speech_sample=sr,
    )

    assert result is not None
    expected_end = int(sr * 1.5)
    assert len(result) == expected_end
    np.testing.assert_array_equal(result, audio[:expected_end])


def test_finalize_recording_returns_none_without_detected_speech() -> None:
    sr = 16000
    audio = np.zeros(sr * 2, dtype=np.float32)

    result = _finalize_recording_audio(
        audio,
        sample_rate=sr,
        min_recording_sec=0.5,
        last_speech_sample=None,
    )

    assert result is None


def test_finalize_recording_returns_none_when_trimmed_audio_is_too_short() -> None:
    sr = 16000
    audio = np.arange(sr * 2, dtype=np.float32)

    result = _finalize_recording_audio(
        audio,
        sample_rate=sr,
        min_recording_sec=1.0,
        last_speech_sample=int(sr * 0.1),
    )

    assert result is None


def test_finalize_recording_preserves_quiet_prefix_for_short_detected_speech() -> None:
    sr = 16000
    audio = np.arange(sr * 2, dtype=np.float32)

    result = _finalize_recording_audio(
        audio,
        sample_rate=sr,
        min_recording_sec=1.0,
        last_speech_sample=int(sr * 1.1),
    )

    assert result is not None
    np.testing.assert_array_equal(result, audio[:int(sr * 1.6)])


def test_stream_block_samples_matches_vad_chunk_duration() -> None:
    assert _stream_block_samples(48000, 16000) == 1536


def test_stream_block_samples_uses_runtime_vad_window() -> None:
    assert _stream_block_samples(48000, 16000, 576) == 1728


def test_resample_chunk_converts_to_target_rate() -> None:
    source_rate = 48000
    target_rate = 16000
    chunk = np.ones(source_rate // 10, dtype=np.float32)

    result = _resample_chunk(chunk, source_rate, target_rate)

    assert result.dtype == np.float32
    assert len(result) == target_rate // 10


def test_audio_level_gate_rejects_near_silence() -> None:
    audio = np.zeros(16000, dtype=np.float32)

    rms, peak = _audio_level_stats(audio)

    assert rms == 0.0
    assert peak == 0.0
    assert _is_audio_too_quiet(audio, min_rms=0.001, min_peak=0.01)


def test_audio_level_gate_keeps_audible_audio() -> None:
    audio = np.full(16000, 0.02, dtype=np.float32)

    rms, peak = _audio_level_stats(audio)

    assert rms > 0.001
    assert peak > 0.01
    assert not _is_audio_too_quiet(audio, min_rms=0.001, min_peak=0.01)


def test_mono_from_stream_data_downmixes_channels() -> None:
    left = np.zeros(512, dtype=np.float32)
    right = np.full(512, 0.25, dtype=np.float32)
    data = np.column_stack([left, right])

    result = _mono_from_stream_data(data)

    np.testing.assert_array_equal(result, np.full(512, 0.125, dtype=np.float32))


def test_import_recorder_does_not_import_torch() -> None:
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import src.recorder; print('torch' in sys.modules)",
        ],
        cwd=root,
        text=True,
        capture_output=True,
        check=True,
    )

    assert result.stdout.strip() == "False"


def test_sherpa_onnx_vad_model_loads_from_bundled_asset() -> None:
    assert _VAD_MODEL_PATH.exists()

    vad = _get_vad_model(16000)
    samples = np.zeros(vad.window_size(), dtype=np.float32)

    assert vad.window_size() > 0
    assert vad.is_speech(samples) is False
    vad.reset()


def test_vad_state_tracks_speech_transitions() -> None:
    window = 576
    state = _update_vad_state(
        is_speech=False,
        in_speech=False,
        first_speech_sample=None,
        last_speech_sample=None,
        processed_samples=window,
        window_size=window,
    )
    assert not state.started
    assert state.first_speech_sample is None
    assert state.last_speech_sample is None

    state = _update_vad_state(
        is_speech=True,
        in_speech=state.in_speech,
        first_speech_sample=state.first_speech_sample,
        last_speech_sample=state.last_speech_sample,
        processed_samples=window * 2,
        window_size=window,
    )
    assert state.started
    assert state.in_speech
    assert state.first_speech_sample == window
    assert state.last_speech_sample == window * 2

    state = _update_vad_state(
        is_speech=True,
        in_speech=state.in_speech,
        first_speech_sample=state.first_speech_sample,
        last_speech_sample=state.last_speech_sample,
        processed_samples=window * 3,
        window_size=window,
    )
    assert not state.started
    assert state.in_speech
    assert state.first_speech_sample == window
    assert state.last_speech_sample == window * 3

    state = _update_vad_state(
        is_speech=False,
        in_speech=state.in_speech,
        first_speech_sample=state.first_speech_sample,
        last_speech_sample=state.last_speech_sample,
        processed_samples=window * 4,
        window_size=window,
    )
    assert state.ended
    assert not state.in_speech
    assert state.first_speech_sample == window
    assert state.last_speech_sample == window * 4


def test_record_keeps_quiet_onset_before_delayed_vad_detection(monkeypatch) -> None:
    class FakeVad:
        def __init__(self) -> None:
            self.decisions = [False, True, False]
            self.windows: list[np.ndarray] = []
            self.reset_called = False

        def window_size(self) -> int:
            return 8000

        def is_speech(self, samples: np.ndarray) -> bool:
            self.windows.append(samples.copy())
            if not self.decisions:
                raise AssertionError("Unexpected extra VAD window")
            return self.decisions.pop(0)

        def reset(self) -> None:
            self.reset_called = True

    stop_event = Event()
    chunks = [
        np.full((8000, 1), 0.002, dtype=np.float32),
        np.full((8000, 1), 0.02, dtype=np.float32),
        np.full((8000, 1), 0.02, dtype=np.float32),
    ]
    expected_audio = np.concatenate(chunks)[:, 0]
    fake_vad = FakeVad()

    class FakeInputStream:
        def __init__(self, **kwargs) -> None:
            assert kwargs["samplerate"] == 16000
            assert kwargs["channels"] == 1
            assert kwargs["dtype"] == "float32"
            assert kwargs["blocksize"] == fake_vad.window_size()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

        def read(self, frames: int):
            assert frames == fake_vad.window_size()
            chunk = chunks.pop(0)
            if not chunks:
                stop_event.set()
            return chunk, False

    monkeypatch.setattr(recorder_module, "_get_vad_model", lambda sample_rate: fake_vad)
    monkeypatch.setattr(
        recorder_module,
        "resolve_input_device",
        lambda mic, sample_rate: ResolvedInputDevice(
            configured=mic,
            stream_device=None,
            actual_index=None,
            name="Fake microphone",
            hostapi="Fake API",
            stream_sample_rate=sample_rate,
            stream_channels=1,
        ),
    )
    monkeypatch.setattr(recorder_module.sd, "InputStream", FakeInputStream)

    events: list[bool] = []
    audio = recorder_module.record(
        RecordingConfig(
            sample_rate=16000,
            vad_silence_threshold_sec=999.0,
            min_recording_sec=0.0,
            min_audio_rms=0.0,
            min_audio_peak=0.0,
            max_recording_sec=999.0,
        ),
        stop_event,
        on_speech_change=events.append,
    )

    assert events == [True, False]
    assert fake_vad.reset_called
    assert len(fake_vad.windows) == 3
    assert audio is not None
    np.testing.assert_array_equal(audio, expected_audio)


def _patch_fake_stream(monkeypatch, fake_vad, reads):
    """reads の各要素を順に返し、例外インスタンスなら送出する入力ストリームを差し込む。"""

    class FakeInputStream:
        def __init__(self, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

        def read(self, frames: int):
            item = reads.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item, False

    monkeypatch.setattr(recorder_module, "_get_vad_model", lambda sample_rate: fake_vad)
    monkeypatch.setattr(
        recorder_module,
        "resolve_input_device",
        lambda mic, sample_rate: ResolvedInputDevice(
            configured=mic,
            stream_device=None,
            actual_index=None,
            name="Fake microphone",
            hostapi="Fake API",
            stream_sample_rate=sample_rate,
            stream_channels=1,
        ),
    )
    monkeypatch.setattr(recorder_module.sd, "InputStream", FakeInputStream)


class _AlwaysSpeechVad:
    def __init__(self) -> None:
        self.reset_called = False

    def window_size(self) -> int:
        return 8000

    def is_speech(self, samples: np.ndarray) -> bool:
        return True

    def reset(self) -> None:
        self.reset_called = True


def _lenient_recording_config() -> RecordingConfig:
    return RecordingConfig(
        sample_rate=16000,
        vad_silence_threshold_sec=999.0,
        min_recording_sec=0.0,
        min_audio_rms=0.0,
        min_audio_peak=0.0,
        max_recording_sec=999.0,
    )


def test_record_keeps_captured_speech_when_stream_fails_mid_recording(monkeypatch) -> None:
    """マイクが抜けるなどで読み取りが失敗しても、それまでの音声を返し失敗を伝える。"""
    chunks = [
        np.full((8000, 1), 0.02, dtype=np.float32),
        np.full((8000, 1), 0.03, dtype=np.float32),
    ]
    expected_audio = np.concatenate(chunks)[:, 0]
    fake_vad = _AlwaysSpeechVad()
    _patch_fake_stream(
        monkeypatch,
        fake_vad,
        [chunks[0], chunks[1], OSError("device unplugged")],
    )
    errors: list[str] = []

    audio = recorder_module.record(
        _lenient_recording_config(),
        Event(),
        on_error=errors.append,
    )

    assert fake_vad.reset_called
    assert audio is not None
    np.testing.assert_array_equal(audio, expected_audio)
    assert len(errors) == 1
    assert "録音中にエラー" in errors[0]


def test_record_reports_failure_when_stream_fails_before_any_audio(monkeypatch) -> None:
    """何も録れないまま失敗した場合も、黙って捨てずに失敗を伝える。"""
    fake_vad = _AlwaysSpeechVad()
    _patch_fake_stream(monkeypatch, fake_vad, [OSError("device unplugged")])
    errors: list[str] = []

    audio = recorder_module.record(
        _lenient_recording_config(),
        Event(),
        on_error=errors.append,
    )

    assert audio is None
    assert len(errors) == 1
    assert "録音中にエラー" in errors[0]


def _run_fake_recording(monkeypatch, chunks, cfg, **callbacks):
    class FakeVad:
        def window_size(self) -> int:
            return len(chunks[0])

        def is_speech(self, samples: np.ndarray) -> bool:
            return True

        def reset(self) -> None:
            pass

    stop_event = Event()
    pending = list(chunks)

    class FakeInputStream:
        def __init__(self, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

        def read(self, frames: int):
            chunk = pending.pop(0)
            if not pending:
                stop_event.set()
            return chunk, False

    monkeypatch.setattr(recorder_module, "_get_vad_model", lambda sample_rate: FakeVad())
    monkeypatch.setattr(
        recorder_module,
        "resolve_input_device",
        lambda mic, sample_rate: ResolvedInputDevice(
            configured=mic,
            stream_device=None,
            actual_index=None,
            name="Fake microphone",
            hostapi="Fake API",
            stream_sample_rate=sample_rate,
            stream_channels=1,
        ),
    )
    monkeypatch.setattr(recorder_module.sd, "InputStream", FakeInputStream)
    return recorder_module.record(cfg, stop_event, **callbacks)


def _level_test_config(**overrides) -> RecordingConfig:
    values = dict(
        sample_rate=16000,
        vad_silence_threshold_sec=999.0,
        min_recording_sec=0.0,
        min_audio_rms=0.0,
        min_audio_peak=0.0,
        max_recording_sec=999.0,
    )
    values.update(overrides)
    return RecordingConfig(**values)


def test_record_reports_level_per_block(monkeypatch) -> None:
    chunks = [
        np.full((512, 1), 0.01, dtype=np.float32),
        np.full((512, 1), 0.2, dtype=np.float32),
    ]
    levels: list[tuple[float, float]] = []

    _run_fake_recording(
        monkeypatch,
        chunks,
        _level_test_config(),
        on_level=lambda rms, peak: levels.append((rms, peak)),
    )

    assert len(levels) == 2
    assert levels[0] == pytest.approx((0.01, 0.01), rel=1e-5)
    assert levels[1] == pytest.approx((0.2, 0.2), rel=1e-5)


def test_record_survives_failing_level_callback(monkeypatch) -> None:
    def broken(rms: float, peak: float) -> None:
        raise RuntimeError("overlay gone")

    audio = _run_fake_recording(
        monkeypatch,
        [np.full((512, 1), 0.2, dtype=np.float32)],
        _level_test_config(),
        on_level=broken,
    )

    assert audio is not None


def test_record_reports_low_input_level(monkeypatch) -> None:
    reported: list[float] = []

    _run_fake_recording(
        monkeypatch,
        [np.full((512, 1), 0.03, dtype=np.float32)],  # 約 -30 dBFS
        _level_test_config(),
        on_low_level=reported.append,
    )

    assert reported == [pytest.approx(-30.46, abs=0.01)]


def test_record_does_not_report_level_above_default_threshold(monkeypatch) -> None:
    reported: list[float] = []

    _run_fake_recording(
        monkeypatch,
        [np.full((512, 1), 0.08, dtype=np.float32)],  # 約 -22 dBFS（距離や短い発話の揺れ）
        _level_test_config(),
        on_low_level=reported.append,
    )

    assert reported == []


def test_record_uses_configured_low_level_threshold(monkeypatch) -> None:
    reported: list[float] = []

    _run_fake_recording(
        monkeypatch,
        [np.full((512, 1), 0.08, dtype=np.float32)],
        _level_test_config(low_level_warning_dbfs=-20.0),
        on_low_level=reported.append,
    )

    assert reported == [pytest.approx(-21.94, abs=0.01)]


@pytest.mark.parametrize("value", ["-20", float("nan"), 5.0, True])
def test_invalid_low_level_threshold_falls_back_to_default(value) -> None:
    cfg = _level_test_config(low_level_warning_dbfs=value)
    assert recorder_module._low_level_threshold(cfg) == recorder_module.LOW_LEVEL_PEAK_DBFS


def test_record_does_not_report_adequate_level(monkeypatch) -> None:
    reported: list[float] = []

    _run_fake_recording(
        monkeypatch,
        [np.full((512, 1), 0.3, dtype=np.float32)],
        _level_test_config(),
        on_low_level=reported.append,
    )

    assert reported == []


def test_record_normalizes_quiet_audio_when_enabled(monkeypatch) -> None:
    audio = _run_fake_recording(
        monkeypatch,
        [np.full((512, 1), 0.05, dtype=np.float32)],
        _level_test_config(normalize_audio=True, normalize_max_gain_db=40.0),
    )

    assert audio is not None
    target = 10 ** (-3.0 / 20)
    assert float(np.max(np.abs(audio))) == pytest.approx(target, rel=1e-4)


def test_record_leaves_audio_untouched_when_normalize_disabled(monkeypatch) -> None:
    audio = _run_fake_recording(
        monkeypatch,
        [np.full((512, 1), 0.05, dtype=np.float32)],
        _level_test_config(),
    )

    assert audio is not None
    assert float(np.max(np.abs(audio))) == pytest.approx(0.05, rel=1e-6)


@pytest.mark.parametrize(
    ("peak", "max_gain_db", "expected"),
    [
        (0.05, 40.0, -3.0 - 20 * np.log10(0.05)),  # 必要量だけ持ち上げる
        (0.001, 20.0, 20.0),  # 上限で頭打ち
        (0.9, 20.0, 0.0),  # すでに目標以上なら減衰しない
        (0.0, 20.0, 0.0),  # 無音
        (0.05, 0.0, 0.0),  # 補正無効
    ],
)
def test_normalization_gain_db(peak, max_gain_db, expected) -> None:
    assert recorder_module._normalization_gain_db(peak, max_gain_db) == pytest.approx(expected)


def test_normalize_for_asr_skips_loud_audio() -> None:
    audio = np.array([0.01, -0.01, 0.8], dtype=np.float32)
    # ピーク 0.8 (約 -2 dBFS) は目標以上なので補正しない
    out, gain = recorder_module._normalize_for_asr(audio, 20.0)
    assert gain == 0.0
    np.testing.assert_array_equal(out, audio)
