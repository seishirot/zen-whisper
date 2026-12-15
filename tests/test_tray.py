"""Tray UI behavior tests."""

from __future__ import annotations

import pytest


pytest.importorskip("pystray")
pytest.importorskip("PIL")


@pytest.mark.parametrize("success", [False, True])
def test_refresh_microphones_rescans_before_rebuilding_menu(monkeypatch, success):
    import src.tray as tray_module

    events = []
    app = object.__new__(tray_module.TrayApp)
    app.refresh_menu = lambda: events.append("menu")
    app.notify = lambda message: events.append(message)

    def refresh(*, force):
        assert force
        events.append("rescan")
        return success

    monkeypatch.setattr(tray_module, "refresh_input_devices", refresh)
    app._refresh_microphones(None, None)
    assert events[0] == "rescan"
    assert ("menu" in events) == success
    assert ("更新できません" in events[-1]) == (not success)


def test_toggle_startup_notifies_failure_when_state_unchanged(monkeypatch):
    import src.tray as tray_module

    app = object.__new__(tray_module.TrayApp)
    notices = []
    monkeypatch.setattr(tray_module, "is_registered", lambda: False)
    monkeypatch.setattr(tray_module, "toggle_startup", lambda: False)
    monkeypatch.setattr(app, "notify", lambda message: notices.append(message))

    app._toggle_startup(None, None)

    assert notices == ["スタートアップ: 変更失敗"]


def test_postprocessor_label_keeps_destination_visible():
    import src.tray as tray_module
    from src.postprocessing import PostprocessorPreset

    app = object.__new__(tray_module.TrayApp)
    app._postprocessor = "remote"
    app._postprocessors = {
        "remote": PostprocessorPreset(
            preset_id="remote",
            display_name="Remote 校正",
            command="remote-cli",
            data_destination="remote",
        )
    }

    assert app._postprocessor_label() == "（外部送信）Remote 校正"


def test_long_postprocessor_name_keeps_destination_in_tooltip():
    import src.tray as tray_module
    from src.postprocessing import PostprocessorPreset

    app = object.__new__(tray_module.TrayApp)
    app._postprocessor = "remote"
    app._microphone = "OS既定"
    app._postprocessors = {
        "remote": PostprocessorPreset(
            preset_id="remote",
            display_name="長" * 200,
            command="remote",
            data_destination="remote",
        )
    }

    title = app._title_text()

    assert len(title) == 127
    assert "外部送信" in title


def test_enhancement_submenus_build_from_data_definitions():
    import src.tray as tray_module
    from src.postprocessing import PostprocessorPreset
    from src.profiles import Profile

    app = object.__new__(tray_module.TrayApp)
    app._profile = ""
    app._profiles = {"coding": Profile(profile_id="coding", name="Coding")}
    app._postprocessor = "off"
    app._postprocessors = {
        "custom": PostprocessorPreset(
            preset_id="custom",
            display_name="Custom",
            command="custom",
        )
    }
    app._on_set_profile = None
    app._on_set_postprocessor = None

    assert len(app._build_profile_menu().items) == 3
    assert len(app._build_postprocessor_menu().items) == 4


def test_settings_menu_dispatches_callback():
    import src.tray as tray_module

    calls = []
    app = object.__new__(tray_module.TrayApp)
    app._on_open_settings = lambda: calls.append("open")

    app._open_settings(None, None)

    assert calls == ["open"]


def test_rejected_engine_change_keeps_tray_selection(monkeypatch):
    import src.tray as tray_module

    app = object.__new__(tray_module.TrayApp)
    app._engine = "whisper"
    app._device = "cuda"
    app._qwen3_model = "large"
    app._on_set_engine = lambda engine, model, device: False
    refreshed = []
    monkeypatch.setattr(app, "refresh_menu", lambda: refreshed.append(True))
    monkeypatch.setattr(app, "_update_title", lambda: None)

    handler = app._set_engine("reazon-k2", device="cpu")
    handler(None, None)

    assert app._engine == "whisper"
    assert app._device == "cuda"
    assert refreshed == [True]


def test_tray_labels_make_current_language_and_engine_visible():
    import src.tray as tray_module
    from src.config import QWEN3_MODEL_LARGE

    app = object.__new__(tray_module.TrayApp)
    app._language = "ja"
    app._engine = "whisper"
    app._device = "cuda"
    app._qwen3_model = QWEN3_MODEL_LARGE

    assert app._language_label() == "日本語"
    assert app._engine_label() == "Whisper / GPU (CUDA)"


def test_qwen_label_keeps_model_size_visible_for_hf_checkpoint():
    import src.tray as tray_module
    from src.config import QWEN3_MODEL_SMALL

    app = object.__new__(tray_module.TrayApp)
    app._engine = "qwen3-asr"
    app._device = "cuda"
    app._qwen3_model = QWEN3_MODEL_SMALL

    assert app._engine_label() == "Qwen3-ASR 0.6B / GPU (CUDA)"


def test_qwen_cuda_menu_check_requires_matching_device():
    import src.tray as tray_module
    from src.config import QWEN3_MODEL_LARGE

    app = object.__new__(tray_module.TrayApp)
    app._engine = "qwen3-asr"
    app._device = "cpu"
    app._qwen3_model = QWEN3_MODEL_LARGE

    checked = app._is_engine(
        "qwen3-asr",
        QWEN3_MODEL_LARGE,
        device="cuda",
    )

    assert checked(None) is False


def test_qwen_tray_menu_requires_cuda_runtime(monkeypatch):
    import src.tray as tray_module

    app = object.__new__(tray_module.TrayApp)
    monkeypatch.setattr(tray_module, "is_mac", lambda: False)
    monkeypatch.setattr(
        tray_module,
        "is_qwen3_cuda_available",
        lambda: False,
    )

    assert app._is_qwen3_enabled(None) is False

    monkeypatch.setattr(
        tray_module,
        "is_qwen3_cuda_available",
        lambda: True,
    )
    assert app._is_qwen3_enabled(None) is True


def test_tray_parent_menu_text_contains_current_language_and_engine(
    monkeypatch,
):
    import src.tray as tray_module

    app = tray_module.TrayApp(
        on_set_language=lambda language: True,
        on_set_engine=lambda engine, model, device: True,
        on_quit=lambda: None,
        initial_language="ja",
        initial_engine="whisper",
        initial_device="cuda",
    )
    monkeypatch.setattr(
        app,
        "_build_microphone_menu",
        lambda: tray_module.Menu(),
    )

    menu = app._build_menu()

    assert menu.items[0].text == "言語: 日本語"
    assert menu.items[2].text == "エンジン: Whisper / GPU (CUDA)"


def test_accepted_engine_change_refreshes_parent_label(monkeypatch):
    import src.tray as tray_module

    app = object.__new__(tray_module.TrayApp)
    app._engine = "whisper"
    app._device = "cuda"
    app._qwen3_model = "large"
    app._on_set_engine = lambda engine, model, device: True
    refreshed = []
    monkeypatch.setattr(app, "refresh_menu", lambda: refreshed.append(True))
    monkeypatch.setattr(app, "_update_icon", lambda: None)

    handler = app._set_engine("reazon-k2", device="cpu")
    handler(None, None)

    assert app._engine_label() == "Reazon K2 / CPU"
    assert refreshed == [True]


def test_set_language_refreshes_parent_menu_for_hotkey_change(monkeypatch):
    import src.tray as tray_module

    app = object.__new__(tray_module.TrayApp)
    app._language = "ja"
    refreshed: list[str] = []
    monkeypatch.setattr(
        app,
        "refresh_menu",
        lambda: refreshed.append("menu"),
    )
    monkeypatch.setattr(
        app,
        "_update_icon",
        lambda: refreshed.append("icon"),
    )

    app.set_language("en")

    assert app._language == "en"
    assert app._language_label() == "English"
    assert refreshed == ["menu", "icon"]


def test_accepted_language_change_refreshes_parent_label(monkeypatch):
    import src.tray as tray_module

    app = object.__new__(tray_module.TrayApp)
    app._language = "ja"
    app._on_set_language = lambda language: True
    refreshed: list[str] = []
    monkeypatch.setattr(
        app,
        "refresh_menu",
        lambda: refreshed.append("menu"),
    )
    monkeypatch.setattr(
        app,
        "_update_icon",
        lambda: refreshed.append("icon"),
    )

    handler = app._set_lang("en")
    handler(None, None)

    assert app._language == "en"
    assert app._language_label() == "English"
    assert refreshed == ["menu", "icon"]


@pytest.mark.parametrize(
    (
        "state_attribute",
        "callback_attribute",
        "handler_factory",
        "old_value",
        "new_value",
    ),
    [
        ("_language", "_on_set_language", "_set_lang", "ja", "en"),
        (
            "_microphone",
            "_on_set_microphone",
            "_set_microphone",
            "Old Mic",
            "New Mic",
        ),
        ("_profile", "_on_set_profile", "_set_profile", "old", "new"),
        (
            "_postprocessor",
            "_on_set_postprocessor",
            "_set_postprocessor",
            "off",
            "remote",
        ),
    ],
)
def test_rejected_tray_change_keeps_selection(
    monkeypatch,
    state_attribute,
    callback_attribute,
    handler_factory,
    old_value,
    new_value,
):
    import src.tray as tray_module

    app = object.__new__(tray_module.TrayApp)
    setattr(app, state_attribute, old_value)
    setattr(app, callback_attribute, lambda value: False)
    refreshed = []
    monkeypatch.setattr(app, "refresh_menu", lambda: refreshed.append(True))
    monkeypatch.setattr(app, "_update_title", lambda: None)

    handler = getattr(app, handler_factory)(new_value)
    handler(None, None)

    assert getattr(app, state_attribute) == old_value
    assert refreshed == [True]


def test_sound_toggle_uses_app_callback_and_keeps_state_on_failure(
    monkeypatch,
):
    import src.tray as tray_module
    from src.config import FeedbackConfig

    app = object.__new__(tray_module.TrayApp)
    app._feedback_config = FeedbackConfig(sound_enabled=True)
    app._on_save_config = None
    requested = []
    app._on_set_sound_enabled = lambda enabled: requested.append(enabled) or False
    notices = []
    monkeypatch.setattr(app, "notify", notices.append)

    app._toggle_sound(None, None)

    assert requested == [False]
    assert app._feedback_config.sound_enabled is True
    assert notices == ["サウンド設定の保存に失敗しました"]


def test_apply_settings_refreshes_tray_snapshot(monkeypatch):
    import src.tray as tray_module
    from src.config import AppConfig
    from src.postprocessing import PostprocessorPreset
    from src.profiles import Profile

    cfg = AppConfig()
    cfg.recognition.language = "en"
    cfg.recognition.engine = "reazon-k2"
    cfg.recognition.device = "cpu"
    cfg.recording.microphone = "USB Mic"
    cfg.enhancement.profile = "coding"
    cfg.enhancement.postprocessor = "local"
    profiles = {"coding": Profile(profile_id="coding", name="Coding")}
    postprocessors = {
        "local": PostprocessorPreset(
            preset_id="local",
            display_name="Local",
            command="ollama run local",
            data_destination="local",
        )
    }
    app = object.__new__(tray_module.TrayApp)
    app._icon = None
    refreshed = []
    monkeypatch.setattr(
        app,
        "refresh_menu",
        lambda: refreshed.append("menu"),
    )
    monkeypatch.setattr(
        app,
        "_update_title",
        lambda: refreshed.append("title"),
    )

    app.apply_settings(cfg, profiles, postprocessors)

    assert app._language == "en"
    assert app._engine == "reazon-k2"
    assert app._device == "cpu"
    assert app._microphone == "USB Mic"
    assert app._profiles == profiles
    assert app._postprocessors == postprocessors
    assert app._profile == "coding"
    assert app._postprocessor == "local"
    assert refreshed == ["menu", "title"]


@pytest.mark.parametrize("accepted", [True, False])
def test_crispasr_qwen_menu_uses_installed_runtime_without_transformers(
    monkeypatch, tmp_path, accepted,
):
    import src.tray as tray_module
    from src.asr.crispasr_assets import manifest

    profile = "qwen3-1.7b-q8"
    data = manifest()
    runtime = tmp_path / "cuda"
    executable = runtime / data["runtimes"]["cuda"]["asset"].removesuffix(".zip") / "crispasr.exe"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"not executed")
    (runtime / "receipt.json").write_text("{}", encoding="utf-8")
    models = tmp_path / "models"
    models.mkdir()
    (models / data["models"][profile]["file"]).write_bytes(b"not loaded")
    calls = []
    app = tray_module.TrayApp(
        on_set_language=lambda language: True,
        on_set_engine=lambda *selection: calls.append(selection) or accepted,
        on_quit=lambda: None,
        initial_crispasr_root=str(tmp_path),
    )
    previous_qwen = app._qwen3_model
    monkeypatch.setattr(tray_module.sys, "platform", "win32")
    monkeypatch.setattr(tray_module, "is_mac", lambda: False)
    monkeypatch.setattr(tray_module, "is_qwen3_cuda_available", lambda: False)
    monkeypatch.setattr(app, "_build_microphone_menu", lambda: tray_module.Menu())
    monkeypatch.setattr(app, "refresh_menu", lambda: None)
    monkeypatch.setattr(app, "_update_icon", lambda: None)
    monkeypatch.setattr(app, "_update_title", lambda: None)

    engine_items = app._build_menu().items[2].submenu.items
    crisp = next(item for item in engine_items if item.text == "CrispASR")
    legacy = next(item for item in engine_items if item.text == "Qwen3-ASR (Transformers)")
    qwen = next(item for item in crisp.submenu.items if item.text == "Qwen3 1.7B Q8")
    gpu, cpu = qwen.submenu.items

    assert crisp.visible
    assert gpu.enabled
    assert not cpu.enabled and "未導入" in cpu.text
    assert all(not item.enabled for item in legacy.submenu.items)
    gpu(None)

    assert calls == [("crispasr", profile, "cuda")]
    assert app._qwen3_model == previous_qwen
    assert gpu.checked is accepted
    if accepted:
        assert app._crispasr_model == profile
        assert app._engine_label() == "CrispASR Qwen3 1.7B Q8 / GPU (CUDA)"
    else:
        assert app._engine == "whisper"
        assert app._crispasr_model == "parakeet-ja-0.6b-q8"


def test_crispasr_cohere_menu_offers_gpu_only(monkeypatch, tmp_path):
    import src.tray as tray_module

    app = tray_module.TrayApp(
        on_set_language=lambda language: True,
        on_set_engine=lambda *selection: True,
        on_quit=lambda: None,
        initial_crispasr_root=str(tmp_path),
    )
    monkeypatch.setattr(tray_module.sys, "platform", "win32")
    monkeypatch.setattr(tray_module, "is_mac", lambda: False)
    monkeypatch.setattr(app, "_build_microphone_menu", lambda: tray_module.Menu())
    menu = app._build_crispasr_menu()
    cohere = next(item for item in menu.items if item.text == "Cohere Transcribe 2 (2B) Q8")
    texts = [item.text for item in cohere.submenu.items]
    assert len(texts) == 1 and texts[0].startswith("GPU (CUDA)")


def test_crispasr_tray_menu_stays_hidden_on_mac(monkeypatch):
    import src.tray as tray_module

    app = tray_module.TrayApp(
        on_set_language=lambda language: True,
        on_set_engine=lambda *selection: True,
        on_quit=lambda: None,
    )
    monkeypatch.setattr(tray_module, "is_mac", lambda: True)
    monkeypatch.setattr(app, "_build_microphone_menu", lambda: tray_module.Menu())
    engines = app._build_menu().items[2].submenu.items
    crisp = next(item for item in engines if item.text == "CrispASR")

    assert not crisp.visible
    assert not crisp.submenu.items
