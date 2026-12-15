"""システムトレイモジュール。pystray + Pillow で動的アイコンとメニューを提供する。"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from enum import Enum
from PIL import Image, ImageDraw
from pystray import Icon, Menu, MenuItem

from src.audio_devices import (
    default_input_name,
    list_microphone_names,
    microphone_available,
    refresh_input_devices,
)
from src.asr.crispasr_assets import (
    installation_root,
    manifest as crispasr_manifest,
    profile_devices as crispasr_profile_devices,
    profile_label as crispasr_profile_label,
    profile_spec as crispasr_profile_spec,
    resolve_installation,
)
from src.config import (
    ENGINE_CRISPASR,
    ENGINE_QWEN3_ASR,
    ENGINE_HAAS,
    ENGINE_REAZON_K2,
    ENGINE_WHISPER,
    POSTPROCESSOR_DICTIONARY,
    POSTPROCESSOR_OFF,
    QWEN3_MODEL_LARGE,
    QWEN3_MODEL_SMALL,
    AppConfig,
    FeedbackConfig,
    qwen3_model_label,
)
from src.postprocessing import (
    DATA_DESTINATION_LOCAL,
    DATA_DESTINATION_REMOTE,
    PostprocessorPreset,
)
from src.platform import is_mac, is_windows
from src.profiles import Profile
from src.startup import is_registered, toggle as toggle_startup
from src.transcriber import (
    is_haas_available,
    is_qwen3_cuda_available,
    is_reazon_k2_available,
    is_whisper_cuda_available,
)

logger = logging.getLogger(__name__)

_ICON_SIZE = 64


class TrayState(Enum):
    IDLE = "idle"
    LOADING = "loading"
    RECORDING = "recording"
    SPEECH_DETECTED = "speech_detected"
    TRANSCRIBING = "transcribing"
    POSTPROCESSING = "postprocessing"


_STATE_COLORS: dict[TrayState, str] = {
    TrayState.IDLE: "#808080",       # グレー
    TrayState.LOADING: "#FF8C00",    # オレンジ（モデルロード中）
    TrayState.RECORDING: "#FF0000",  # 赤
    TrayState.SPEECH_DETECTED: "#00CC00",  # 緑（音声検知中）
    TrayState.TRANSCRIBING: "#FFD700",  # 黄
    TrayState.POSTPROCESSING: "#8A2BE2",  # 紫（後処理中）
}


def _create_icon_image(color: str) -> Image.Image:
    """指定色の背景にマイクシルエットを描いたアイコンを生成する。"""
    size = _ICON_SIZE
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # 背景円
    margin = 2
    draw.ellipse(
        [margin, margin, size - margin, size - margin],
        fill=color,
    )

    # マイクシルエット（白）
    mic_color = "#FFFFFF"
    cx = size // 2  # 中心X

    # マイク本体（角丸長方形）
    mic_w = size // 5       # マイク幅
    mic_h = size * 5 // 16  # マイク高さ
    mic_top = size // 5
    mic_left = cx - mic_w // 2
    mic_right = cx + mic_w // 2
    mic_bottom = mic_top + mic_h
    r = mic_w // 2  # 角丸の半径
    draw.rounded_rectangle(
        [mic_left, mic_top, mic_right, mic_bottom],
        radius=r,
        fill=mic_color,
    )

    # マイクの弧（U字型のキャリア）
    arc_w = size * 2 // 5
    arc_top = size // 4
    arc_bottom = size * 5 // 8
    arc_left = cx - arc_w // 2
    arc_right = cx + arc_w // 2
    line_w = max(2, size // 16)
    draw.arc(
        [arc_left, arc_top, arc_right, arc_bottom],
        start=0, end=180,
        fill=mic_color, width=line_w,
    )

    # スタンド（縦線）
    stand_top = arc_bottom - line_w // 2
    stand_bottom = size * 3 // 4
    draw.line(
        [(cx, stand_top), (cx, stand_bottom)],
        fill=mic_color, width=line_w,
    )

    # ベース（横線）
    base_w = size // 4
    draw.line(
        [(cx - base_w // 2, stand_bottom), (cx + base_w // 2, stand_bottom)],
        fill=mic_color, width=line_w,
    )

    return img


class TrayApp:
    """システムトレイアプリケーション。"""

    def __init__(
        self,
        on_set_language: Callable[[str], bool | None],
        on_set_engine: Callable[
            [str, str | None, str | None],
            bool | None,
        ],
        on_quit: Callable[[], None],
        on_set_microphone: Callable[[str], bool | None] | None = None,
        initial_language: str = "ja",
        initial_engine: str = ENGINE_WHISPER,
        initial_device: str | None = None,
        initial_microphone: str = "",
        sample_rate: int = 16000,
        initial_qwen3_model: str = QWEN3_MODEL_LARGE,
        feedback_config: FeedbackConfig | None = None,
        on_save_config: Callable[[], bool] | None = None,
        on_set_sound_enabled: Callable[[bool], bool] | None = None,
        profiles: dict[str, Profile] | None = None,
        postprocessors: dict[str, PostprocessorPreset] | None = None,
        initial_profile: str = "",
        initial_postprocessor: str = POSTPROCESSOR_OFF,
        on_set_profile: Callable[[str], bool | None] | None = None,
        on_set_postprocessor: Callable[[str], bool | None] | None = None,
        on_open_settings: Callable[[], None] | None = None,
        initial_crispasr_model: str = "parakeet-ja-0.6b-q8",
        initial_crispasr_root: str = "",
        initial_gpu_uuid: str = "",
        initial_gpu_legacy_index: int = 0,
        on_set_gpu: Callable[[str], bool] | None = None,
        on_reload_model: Callable[[], bool] | None = None,
    ) -> None:
        self._on_set_language = on_set_language
        self._on_set_engine = on_set_engine
        self._on_set_microphone = on_set_microphone
        self._on_quit = on_quit
        self._language = initial_language
        self._engine = initial_engine
        self._device = initial_device or ("mlx" if is_mac() else "cuda")
        self._microphone = initial_microphone
        self._sample_rate = sample_rate
        self._qwen3_model = initial_qwen3_model
        self._crispasr_model = initial_crispasr_model
        self._crispasr_root = initial_crispasr_root
        self._gpu_uuid = initial_gpu_uuid
        self._gpu_legacy_index = initial_gpu_legacy_index
        self._on_set_gpu = on_set_gpu
        self._on_reload_model = on_reload_model
        self._gpu_display = "未指定"
        self._feedback_config = feedback_config
        self._on_save_config = on_save_config
        self._on_set_sound_enabled = on_set_sound_enabled
        self._profiles = profiles or {}
        self._postprocessors = postprocessors or {}
        self._profile = initial_profile
        self._postprocessor = initial_postprocessor
        self._on_set_profile = on_set_profile
        self._on_set_postprocessor = on_set_postprocessor
        self._on_open_settings = on_open_settings
        self._state = TrayState.IDLE
        self._icon: Icon | None = None

    def _language_label(self) -> str:
        return {
            "ja": "日本語",
            "en": "English",
        }.get(self._language, self._language or "未選択")

    def _device_label(self) -> str:
        return {
            "cuda": "GPU (CUDA)",
            "cpu": "CPU",
            "mlx": "Apple MLX",
        }.get(self._device, self._device or "未選択")

    def _engine_label(self) -> str:
        if self._engine == ENGINE_WHISPER:
            engine = "Whisper"
        elif self._engine == ENGINE_REAZON_K2:
            engine = "Reazon K2"
        elif self._engine == ENGINE_HAAS:
            engine = "Haas-ja"
        elif self._engine == ENGINE_CRISPASR:
            engine = f"CrispASR {crispasr_profile_label(self._crispasr_model)}"
        elif self._engine == ENGINE_QWEN3_ASR:
            model = qwen3_model_label(self._qwen3_model)
            engine = f"Qwen3-ASR {model}"
        else:
            engine = self._engine or "未選択"
        return f"{engine} / {self._device_label()}"

    def _is_lang(self, lang: str) -> Callable[[MenuItem], bool]:
        """メニューアイテムのチェック状態を返すコールバック。"""
        def checked(item: MenuItem) -> bool:
            return self._language == lang
        return checked

    def _set_lang(self, lang: str) -> Callable[[Icon, MenuItem], None]:
        """言語切替のコールバック。"""
        def handler(icon: Icon, item: MenuItem) -> None:
            accepted = self._on_set_language(lang)
            if accepted is False:
                self.refresh_menu()
                self._update_title()
                return
            self._language = lang
            logger.info("言語を %s に切替えました（トレイメニュー）", lang)
            self.refresh_menu()
            self._update_icon()
        return handler

    def _is_microphone(self, microphone: str) -> Callable[[MenuItem], bool]:
        """マイクメニューアイテムのチェック状態を返すコールバック。"""
        def checked(item: MenuItem) -> bool:
            return self._microphone == microphone
        return checked

    def _set_microphone(self, microphone: str) -> Callable[[Icon, MenuItem], None]:
        """マイク切替のコールバック。"""
        def handler(icon: Icon, item: MenuItem) -> None:
            if self._on_set_microphone is not None:
                accepted = self._on_set_microphone(microphone)
                if accepted is False:
                    self.refresh_menu()
                    self._update_title()
                    return
            self._microphone = microphone
            logger.info(
                "マイクを %s に切替えました（トレイメニュー）",
                microphone or "OS既定",
            )
            self._update_title()
        return handler

    def _refresh_microphones(self, icon: Icon, item: MenuItem) -> None:
        """マイク一覧を再取得してメニューを更新する。"""
        logger.info("マイク一覧を更新します（トレイメニュー）")
        if not refresh_input_devices(force=True):
            self.notify("マイク一覧を更新できませんでした。録音・再生中は終了後に再試行してください")
            return
        self.refresh_menu()
        self.notify("マイク一覧を更新しました")

    def _build_microphone_menu(self) -> Menu:
        default_name = default_input_name(self._sample_rate)
        items: list[MenuItem] = [
            MenuItem(
                f"OS既定: {default_name}",
                self._set_microphone(""),
                checked=self._is_microphone(""),
                radio=True,
            )
        ]

        if self._microphone and not microphone_available(self._microphone, self._sample_rate):
            items.append(
                MenuItem(
                    f"選択中: {self._microphone}（未検出・OS既定へfallback）",
                    None,
                    enabled=False,
                )
            )

        for name in list_microphone_names(self._sample_rate):
            items.append(
                MenuItem(
                    name,
                    self._set_microphone(name),
                    checked=self._is_microphone(name),
                    radio=True,
                )
            )

        items.extend(
            [
                Menu.SEPARATOR,
                MenuItem("マイク一覧を更新", self._refresh_microphones),
            ]
        )
        return Menu(*items)

    def _is_engine(
        self,
        engine: str,
        model: str | None = None,
        device: str | None = None,
    ) -> Callable[[MenuItem], bool]:
        """Check the selected engine, its own model, and execution device."""
        def checked(item: MenuItem) -> bool:
            if self._engine != engine:
                return False
            if model is not None:
                current = self._crispasr_model if engine == ENGINE_CRISPASR else self._qwen3_model
                if current != model:
                    return False
            return device is None or self._device == device
        return checked

    def _set_engine(
        self,
        engine: str,
        model: str | None = None,
        device: str | None = None,
    ) -> Callable[[Icon, MenuItem], None]:
        """Select a model within its engine without changing another engine's model."""
        def handler(icon: Icon, item: MenuItem) -> None:
            accepted = self._on_set_engine(engine, model, device)
            if accepted is False:
                self.refresh_menu()
                self._update_title()
                return
            self._engine = engine
            if model is not None:
                if engine == ENGINE_CRISPASR:
                    self._crispasr_model = model
                elif engine == ENGINE_QWEN3_ASR:
                    self._qwen3_model = model
            if device is not None:
                self._device = device
            logger.info(
                "エンジンを %s%s%s に切替えました（トレイメニュー）",
                engine,
                f" ({model})" if model else "",
                f" [{device}]" if device else "",
            )
            self.refresh_menu()
            self._update_icon()
        return handler

    def _crispasr_installed(self, profile: str, device: str) -> bool:
        try:
            resolve_installation(
                installation_root(self._crispasr_root), device, profile, verify=False,
            )
            return True
        except (ValueError, OSError, TypeError):
            return False

    def _build_crispasr_menu(self) -> Menu:
        if is_mac() or sys.platform != "win32":
            return Menu()
        models = []
        for profile in crispasr_manifest()["models"]:
            targets = []
            devices = crispasr_profile_devices(crispasr_profile_spec(profile))
            for device, label in (("cuda", "GPU (CUDA)"), ("cpu", "CPU")):
                if device not in devices:
                    continue  # e.g. the 2B Cohere profile is CUDA-only
                installed = self._crispasr_installed(profile, device)
                targets.append(MenuItem(
                    label if installed else f"{label}（未導入）",
                    self._set_engine(ENGINE_CRISPASR, profile, device=device),
                    checked=self._is_engine(ENGINE_CRISPASR, profile, device=device),
                    radio=True,
                    enabled=installed,
                ))
            models.append(MenuItem(crispasr_profile_label(profile), Menu(*targets)))
        return Menu(
            *models,
            Menu.SEPARATOR,
            MenuItem("モデル配置・Decoderの設定...", self._open_settings),
        )

    def _is_qwen3_enabled(self, item: MenuItem) -> bool:
        """Qwen3-ASR メニュー項目が有効かどうかを返す。"""
        return is_qwen3_cuda_available() and not is_mac()

    def _is_reazon_enabled(self, item: MenuItem) -> bool:
        """ReazonSpeech K2 メニュー項目が有効かどうかを返す。"""
        return is_reazon_k2_available() and not is_mac()

    def _is_haas_enabled(self, item: MenuItem) -> bool:
        """Haas-ja メニュー項目が有効かどうかを返す。"""
        return is_haas_available() and is_windows()

    def _is_whisper_cuda_enabled(self, item: MenuItem) -> bool:
        """Whisper CUDA メニュー項目が有効かどうかを返す。"""
        return is_whisper_cuda_available() and not is_mac()

    def _is_whisper_cpu_enabled(self, item: MenuItem) -> bool:
        """Whisper CPU メニュー項目が有効かどうかを返す。"""
        return not is_mac()

    def _is_whisper_mlx_enabled(self, item: MenuItem) -> bool:
        """Whisper MLX メニュー項目が有効かどうかを返す。"""
        return is_mac()

    def _toggle_startup(self, icon: Icon, item: MenuItem) -> None:
        """スタートアップ登録のトグルコールバック。"""
        previous_state = is_registered()
        new_state = toggle_startup()
        if new_state == previous_state:
            logger.warning("スタートアップ設定の変更に失敗しました")
            self.notify("スタートアップ: 変更失敗")
            return
        status = "登録" if new_state else "解除"
        logger.info("スタートアップを%sしました", status)
        self.notify(f"スタートアップ: {status}")

    def _open_settings(self, icon: Icon, item: MenuItem) -> None:
        if self._on_open_settings is not None:
            self._on_open_settings()

    def _is_startup_registered(self, item: MenuItem) -> bool:
        """スタートアップ登録状態を返す。"""
        return is_registered()

    def _toggle_sound(self, icon: Icon, item: MenuItem) -> None:
        """サウンド有効/無効のトグルコールバック。"""
        if self._feedback_config is None:
            return
        previous = self._feedback_config.sound_enabled
        enabled = not previous
        if self._on_set_sound_enabled is not None:
            if not self._on_set_sound_enabled(enabled):
                self.notify("サウンド設定の保存に失敗しました")
                return
            self._feedback_config.sound_enabled = enabled
        else:
            self._feedback_config.sound_enabled = enabled
            if self._on_save_config is not None:
                if not self._on_save_config():
                    self._feedback_config.sound_enabled = previous
                    self.notify("サウンド設定の保存に失敗しました")
                    return
        status = "ON" if enabled else "OFF"
        logger.info("サウンドを %s に切替えました", status)
        self.notify(f"サウンド: {status}")

    def _is_sound_enabled(self, item: MenuItem) -> bool:
        """サウンド有効状態を返す。"""
        if self._feedback_config is None:
            return False
        return self._feedback_config.sound_enabled

    def _profile_label(self) -> str:
        if not self._profile:
            return "オフ"
        profile = self._profiles.get(self._profile)
        return profile.name if profile else f"不明 ({self._profile})"

    @staticmethod
    def _postprocessor_destination_label(preset: PostprocessorPreset) -> str:
        if preset.data_destination == DATA_DESTINATION_LOCAL:
            return "ローカル"
        if preset.data_destination == DATA_DESTINATION_REMOTE:
            return "外部送信"
        return "送信先不明"

    def _postprocessor_label(self, postprocessor_id: str | None = None) -> str:
        selected = self._postprocessor if postprocessor_id is None else postprocessor_id
        if selected == POSTPROCESSOR_OFF:
            return "オフ"
        if selected == POSTPROCESSOR_DICTIONARY:
            return "辞書置換のみ"
        preset = self._postprocessors.get(selected)
        if preset is None:
            return f"不明 ({selected})"
        destination = self._postprocessor_destination_label(preset)
        return f"（{destination}）{preset.display_name}"

    def _is_profile(self, profile_id: str) -> Callable[[MenuItem], bool]:
        def checked(item: MenuItem) -> bool:
            return self._profile == profile_id

        return checked

    def _set_profile(self, profile_id: str) -> Callable[[Icon, MenuItem], None]:
        def handler(icon: Icon, item: MenuItem) -> None:
            if self._on_set_profile is not None:
                accepted = self._on_set_profile(profile_id)
                if accepted is False:
                    self.refresh_menu()
                    self._update_title()
                    return
            self._profile = profile_id
            logger.info(
                "プロファイルを %s に切替えました（トレイメニュー）",
                profile_id or "off",
            )
            self.refresh_menu()
            self._update_title()

        return handler

    def _is_postprocessor(self, postprocessor_id: str) -> Callable[[MenuItem], bool]:
        def checked(item: MenuItem) -> bool:
            return self._postprocessor == postprocessor_id

        return checked

    def _set_postprocessor(
        self,
        postprocessor_id: str,
    ) -> Callable[[Icon, MenuItem], None]:
        def handler(icon: Icon, item: MenuItem) -> None:
            if self._on_set_postprocessor is not None:
                accepted = self._on_set_postprocessor(postprocessor_id)
                if accepted is False:
                    self.refresh_menu()
                    self._update_title()
                    return
            self._postprocessor = postprocessor_id
            logger.info(
                "後処理を %s に切替えました（トレイメニュー）",
                postprocessor_id,
            )
            self.refresh_menu()
            self._update_title()

        return handler

    def _build_profile_menu(self) -> Menu:
        items: list[MenuItem] = [
            MenuItem(
                "オフ",
                self._set_profile(""),
                checked=self._is_profile(""),
                radio=True,
            )
        ]
        if self._profiles:
            items.append(Menu.SEPARATOR)
            for profile_id, profile in self._profiles.items():
                items.append(
                    MenuItem(
                        profile.name,
                        self._set_profile(profile_id),
                        checked=self._is_profile(profile_id),
                        radio=True,
                    )
                )
        return Menu(*items)

    def _build_postprocessor_menu(self) -> Menu:
        items: list[MenuItem] = [
            MenuItem(
                "オフ",
                self._set_postprocessor(POSTPROCESSOR_OFF),
                checked=self._is_postprocessor(POSTPROCESSOR_OFF),
                radio=True,
            ),
            MenuItem(
                "辞書置換のみ",
                self._set_postprocessor(POSTPROCESSOR_DICTIONARY),
                checked=self._is_postprocessor(POSTPROCESSOR_DICTIONARY),
                radio=True,
            ),
        ]
        if self._postprocessors:
            items.append(Menu.SEPARATOR)
            for preset_id, preset in self._postprocessors.items():
                items.append(
                    MenuItem(
                        self._postprocessor_label(preset_id),
                        self._set_postprocessor(preset_id),
                        checked=self._is_postprocessor(preset_id),
                        radio=True,
                    )
                )
        return Menu(*items)

    def _quit(self, icon: Icon, item: MenuItem) -> None:
        """終了コールバック。"""
        logger.info("トレイメニューから終了が選択されました")
        self._on_quit()
        icon.stop()

    def _set_gpu(self, identity: str):
        def handler(icon, item):
            if self._on_set_gpu is not None and self._on_set_gpu(identity):
                self._gpu_uuid = identity
            self.refresh_menu()
        return handler

    def _build_gpu_menu(self) -> Menu:
        self._gpu_count = 0
        from src.gpu import GPUSelectionError, list_nvidia_gpus
        if sys.platform != "win32" or getattr(self, "_on_set_gpu", None) is None:
            return Menu(MenuItem("GPU選択はWindowsで利用できます", None, enabled=False))
        try:
            devices = list_nvidia_gpus()
        except GPUSelectionError as exc:
            self._gpu_display = "取得できません"
            return Menu(MenuItem(str(exc), None, enabled=False), MenuItem("GPU一覧を更新", lambda icon, item: self.refresh_menu()))
        self._gpu_count = len(devices)
        selected = self._gpu_uuid
        legacy = self._gpu_legacy_index if self._engine == ENGINE_CRISPASR else 0
        self._gpu_display = "未検出" if selected else "未指定"
        items = []
        for gpu in devices:
            checked = gpu.uuid == selected if selected else gpu.index == legacy
            if checked:
                self._gpu_display = gpu.name
            items.append(MenuItem(
                f"{gpu.label} 空き {gpu.free_mib / 1024:.1f} GiB",
                self._set_gpu(gpu.uuid), checked=lambda item, value=checked: value, radio=True,
            ))
        if not items:
            items.append(MenuItem("NVIDIA GPUが見つかりません", None, enabled=False))
        items.extend((Menu.SEPARATOR, MenuItem("GPU一覧・空き容量を更新", lambda icon, item: self.refresh_menu())))
        return Menu(*items)

    def _reload_model(self, icon, item):
        if self._on_reload_model is not None:
            self._on_reload_model()

    def _build_menu(self) -> Menu:
        gpu_menu = self._build_gpu_menu()
        return Menu(
            MenuItem(
                f"言語: {self._language_label()}",
                Menu(
                    MenuItem(
                        "日本語",
                        self._set_lang("ja"),
                        checked=self._is_lang("ja"),
                        radio=True,
                    ),
                    MenuItem(
                        "English",
                        self._set_lang("en"),
                        checked=self._is_lang("en"),
                        radio=True,
                    ),
                ),
            ),
            MenuItem("マイク", self._build_microphone_menu()),
            MenuItem(
                f"エンジン: {self._engine_label()}",
                Menu(
                    MenuItem(
                        "Whisper",
                        Menu(
                            MenuItem(
                                "GPU (CUDA)",
                                self._set_engine(ENGINE_WHISPER, device="cuda"),
                                checked=self._is_engine(ENGINE_WHISPER, device="cuda"),
                                radio=True,
                                enabled=self._is_whisper_cuda_enabled,
                            ),
                            MenuItem(
                                "CPU (int8)",
                                self._set_engine(ENGINE_WHISPER, device="cpu"),
                                checked=self._is_engine(ENGINE_WHISPER, device="cpu"),
                                radio=True,
                                enabled=self._is_whisper_cpu_enabled,
                            ),
                            MenuItem(
                                "MLX",
                                self._set_engine(ENGINE_WHISPER, device="mlx"),
                                checked=self._is_engine(ENGINE_WHISPER, device="mlx"),
                                radio=True,
                                enabled=self._is_whisper_mlx_enabled,
                            ),
                        ),
                    ),
                    MenuItem(
                        "Reazon K2",
                        self._set_engine(ENGINE_REAZON_K2, device="cpu"),
                        checked=self._is_engine(ENGINE_REAZON_K2),
                        radio=True,
                        enabled=self._is_reazon_enabled,
                    ),
                    MenuItem(
                        "Haas-ja (CPU)",
                        self._set_engine(ENGINE_HAAS, device="cpu"),
                        checked=self._is_engine(ENGINE_HAAS),
                        radio=True,
                        enabled=self._is_haas_enabled,
                        visible=lambda item: is_windows(),
                    ),
                    MenuItem(
                        "CrispASR",
                        self._build_crispasr_menu(),
                        visible=lambda item: not is_mac() and sys.platform == "win32",
                    ),
                    MenuItem(
                        "Qwen3-ASR (Transformers)",
                        Menu(
                            MenuItem(
                                "1.7B",
                                self._set_engine(
                                    ENGINE_QWEN3_ASR,
                                    QWEN3_MODEL_LARGE,
                                    device="cuda",
                                ),
                                checked=self._is_engine(
                                    ENGINE_QWEN3_ASR,
                                    QWEN3_MODEL_LARGE,
                                    device="cuda",
                                ),
                                radio=True,
                                enabled=self._is_qwen3_enabled,
                            ),
                            MenuItem(
                                "0.6B",
                                self._set_engine(
                                    ENGINE_QWEN3_ASR,
                                    QWEN3_MODEL_SMALL,
                                    device="cuda",
                                ),
                                checked=self._is_engine(
                                    ENGINE_QWEN3_ASR,
                                    QWEN3_MODEL_SMALL,
                                    device="cuda",
                                ),
                                radio=True,
                                enabled=self._is_qwen3_enabled,
                            ),
                        ),
                    ),
                ),
            ),
            MenuItem(
                f"GPU: {getattr(self, '_gpu_display', '未指定')}", gpu_menu,
                visible=lambda item: sys.platform == "win32" and self._gpu_count > 1,
            ),
            MenuItem("モデルを再読み込み", self._reload_model,
                     visible=lambda item: getattr(self, "_on_reload_model", None) is not None),
            MenuItem(
                f"プロファイル: {self._profile_label()}",
                self._build_profile_menu(),
            ),
            MenuItem(
                f"後処理: {self._postprocessor_label()}",
                self._build_postprocessor_menu(),
            ),
            MenuItem("設定...", self._open_settings),
            Menu.SEPARATOR,
            MenuItem(
                "スタートアップに登録",
                self._toggle_startup,
                checked=self._is_startup_registered,
            ),
            MenuItem(
                "サウンド",
                self._toggle_sound,
                checked=self._is_sound_enabled,
            ),
            Menu.SEPARATOR,
            MenuItem("終了", self._quit),
        )

    def _update_icon(self) -> None:
        if self._icon is not None:
            self._icon.icon = _create_icon_image(_STATE_COLORS[self._state])
            self._update_title()

    def _title_text(self) -> str:
        microphone = self._microphone or "OS既定"
        title = (
            f"zen-whisper - 後処理: {self._postprocessor_label()}"
            f" - マイク: {microphone}"
        )
        return title[:127]

    def _update_title(self) -> None:
        if self._icon is not None:
            self._icon.title = self._title_text()

    def refresh_menu(self) -> None:
        """トレイメニューを現在のデバイス状態で再構築する。"""
        if self._icon is not None:
            self._icon.menu = self._build_menu()

    def set_state(self, state: TrayState) -> None:
        """トレイアイコンの状態を変更する。"""
        self._state = state
        self._update_icon()

    def set_language(self, lang: str) -> None:
        """現在の言語表示を更新する（ホットキーからの切替時に呼ぶ）。"""
        self._language = lang
        self.refresh_menu()
        self._update_icon()

    def apply_settings(
        self,
        cfg: AppConfig,
        profiles: dict[str, Profile],
        postprocessors: dict[str, PostprocessorPreset],
    ) -> None:
        """Apply a saved settings snapshot to tray labels and menus."""
        self._language = cfg.recognition.language
        self._engine = cfg.recognition.engine
        self._device = cfg.recognition.device
        self._microphone = cfg.recording.microphone
        self._sample_rate = cfg.recording.sample_rate
        self._qwen3_model = cfg.recognition.qwen3_model
        self._crispasr_model = cfg.recognition.crispasr_model
        self._crispasr_root = cfg.recognition.crispasr_root
        self._gpu_uuid = cfg.recognition.cuda_gpu_uuid
        self._gpu_legacy_index = cfg.recognition.crispasr_gpu_device
        self._feedback_config = cfg.feedback
        self._profiles = profiles
        self._postprocessors = postprocessors
        self._profile = cfg.enhancement.profile
        self._postprocessor = cfg.enhancement.postprocessor
        self.refresh_menu()
        self._update_title()

    def notify(self, message: str, title: str = "zen-whisper") -> None:
        """トレイ通知を表示する。"""
        if self._icon is not None:
            try:
                self._icon.notify(message, title)
            except Exception:
                logger.debug("トレイ通知の表示に失敗しました", exc_info=True)

    def run(self, setup: Callable[[Icon], None] | None = None) -> None:
        """
        トレイアイコンを表示し、イベントループを開始する（メインスレッドをブロック）。

        Args:
            setup: Icon.run() の setup コールバック。アイコン表示後に呼ばれる。
        """
        self._icon = Icon(
            name="zen-whisper",
            icon=_create_icon_image(_STATE_COLORS[TrayState.IDLE]),
            title=self._title_text(),
            menu=self._build_menu(),
        )
        def _setup_wrapper(icon: Icon) -> None:
            icon.visible = True
            if setup is not None:
                setup(icon)

        self._icon.run(setup=_setup_wrapper)

    def run_detached(self, setup: Callable[[Icon], None] | None = None) -> None:
        """
        トレイアイコンをバックグラウンドスレッドで起動する（メインスレッドをブロックしない）。

        Args:
            setup: Icon.run_detached() の setup コールバック。アイコン表示後に呼ばれる。
        """
        self._icon = Icon(
            name="zen-whisper",
            icon=_create_icon_image(_STATE_COLORS[TrayState.IDLE]),
            title=self._title_text(),
            menu=self._build_menu(),
        )
        def _setup_wrapper(icon: Icon) -> None:
            icon.visible = True
            if setup is not None:
                setup(icon)

        self._icon.run_detached(setup=_setup_wrapper)

    def stop(self) -> None:
        """トレイアイコンを停止する。"""
        if self._icon is not None:
            self._icon.stop()
