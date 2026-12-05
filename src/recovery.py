"""失敗時に話した内容を失わないための退避保存。

文字起こしできなかった録音を WAV として残し、ユーザーが後から聞き直したり
別の手段で文字起こししたりできるようにする。
"""

from __future__ import annotations

import os
import wave
from datetime import datetime
from pathlib import Path

import numpy as np


def save_recovery_audio(audio: np.ndarray, sample_rate: int, directory: Path) -> Path:
    """float32 mono 音声を 16bit PCM WAV として directory に保存し、そのパスを返す。

    録音は発話内容そのものなので、ログと同様に所有者のみ読み書きできる権限で作る。
    """
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = directory / f"recording-{stamp}.wav"

    pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as file, wave.open(file, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return path
