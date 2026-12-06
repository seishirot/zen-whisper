"""src.overlay のテスト。"""

from __future__ import annotations

import sys
from collections import deque

import pytest

import src.overlay as overlay_module
from src.overlay import (
    _FONT_FAMILY,
    _format_elapsed_seconds,
    _get_active_monitor_rect,
    _is_recording_state,
    OverlayIndicator,
)
from src.tray import TrayState


class _FakeCanvas:
    def __init__(self):
        self.next_id = 100
        self.itemconfigs = []

    def itemconfig(self, item_id, **kwargs):
        self.itemconfigs.append((item_id, kwargs))

    def delete(self, item_id):
        pass

    def create_oval(self, *args, **kwargs):
        return self._next_item_id()

    def create_arc(self, *args, **kwargs):
        return self._next_item_id()

    def create_line(self, *args, **kwargs):
        return self._next_item_id()

    def _next_item_id(self):
        item_id = self.next_id
        self.next_id += 1
        return item_id


class _FakeRoot:
    def __init__(self):
        self.after_calls = []
        self.cancelled = []
        self.deiconify_count = 0
        self.lift_count = 0
        self.current_geometry = "110x68+100+100"
        self.geometry_calls = []

    def geometry(self, new_geometry=None):
        if new_geometry is None:
            return self.current_geometry
        self.geometry_calls.append(new_geometry)
        self.current_geometry = new_geometry
        return ""

    def after(self, delay_ms, callback):
        if delay_ms == 0:
            callback()
            return "after#immediate"
        after_id = f"after#{len(self.after_calls) + 1}"
        self.after_calls.append((after_id, delay_ms, callback))
        return after_id

    def after_cancel(self, after_id):
        self.cancelled.append(after_id)

    def deiconify(self):
        self.deiconify_count += 1

    def lift(self):
        self.lift_count += 1


def _make_overlay_for_timer_tests():
    overlay = object.__new__(OverlayIndicator)
    overlay._cfg = type("Cfg", (), {"enabled": True})()
    overlay._on_click = None
    overlay._root = _FakeRoot()
    overlay._body_canvas = _FakeCanvas()
    overlay._label_id = 1
    overlay._current_state = TrayState.IDLE
    overlay._positioned = True
    overlay._recording_started_at = None
    overlay._timer_after_id = None
    overlay._drag_x = 0
    overlay._drag_y = 0
    overlay._press_x = 0
    overlay._press_y = 0
    overlay._dragged = False
    overlay._levels = deque(maxlen=overlay_module._METER_BARS)
    overlay._meter_ids = []
    overlay._mic_ids = []
    overlay._dot_ids = []
    overlay._busy_after_id = None
    overlay._busy_step = 0
    overlay._mic_x = float(overlay_module._MIC_CX)
    return overlay


class TestRecordingTimer:
    """録音経過タイマー表示のテスト。"""

    @pytest.mark.parametrize(
        ("elapsed_seconds", "expected"),
        [
            (0, "00:00"),
            (0.9, "00:00"),
            (5, "00:05"),
            (65, "01:05"),
            (600, "10:00"),
            (-1, "00:00"),
        ],
    )
    def test_format_elapsed_seconds(self, elapsed_seconds, expected):
        assert _format_elapsed_seconds(elapsed_seconds) == expected

    @pytest.mark.parametrize(
        "state",
        [
            TrayState.RECORDING,
            TrayState.SPEECH_DETECTED,
        ],
    )
    def test_recording_states_show_timer(self, state):
        assert _is_recording_state(state) is True

    @pytest.mark.parametrize(
        "state",
        [
            TrayState.IDLE,
            TrayState.LOADING,
            TrayState.TRANSCRIBING,
            TrayState.POSTPROCESSING,
        ],
    )
    def test_non_recording_states_do_not_show_timer(self, state):
        assert _is_recording_state(state) is False

    def test_recording_timer_does_not_reset_during_speech_state_transition(self, monkeypatch):
        overlay = _make_overlay_for_timer_tests()
        times = iter([100.0, 100.0, 103.0])
        monkeypatch.setattr(overlay_module.time, "monotonic", lambda: next(times))

        overlay.set_state(TrayState.RECORDING)
        started_at = overlay._recording_started_at

        overlay.set_state(TrayState.SPEECH_DETECTED)

        assert overlay._recording_started_at == started_at
        assert overlay._timer_after_id == "after#1"
        assert len(overlay._root.after_calls) == 1
        assert overlay._body_canvas.itemconfigs[0] == (
            1,
            {"text": "00:00", "fill": "#FFFFFF"},
        )

    @pytest.mark.parametrize(
        ("next_state", "expected_label", "expected_fill"),
        [
            (TrayState.TRANSCRIBING, "処理中", "#FFD700"),
            (TrayState.IDLE, "待機中", "#AAAAAA"),
        ],
    )
    def test_recording_timer_stops_when_leaving_recording_state(
        self,
        monkeypatch,
        next_state,
        expected_label,
        expected_fill,
    ):
        overlay = _make_overlay_for_timer_tests()
        monkeypatch.setattr(overlay_module.time, "monotonic", lambda: 100.0)

        overlay.set_state(TrayState.RECORDING)
        overlay.set_state(next_state)

        assert overlay._recording_started_at is None
        assert overlay._timer_after_id is None
        assert overlay._root.cancelled == ["after#1"]
        assert overlay._body_canvas.itemconfigs[-1] == (
            1,
            {"text": expected_label, "fill": expected_fill},
        )


class TestOffscreenRecovery:
    """画面外に出たウィジェットを表示時に戻すテスト。"""

    @pytest.mark.parametrize(
        ("geometry", "expected"),
        [
            ("110x68+100+200", (100, 200)),
            ("110x68+-500+200", (-500, 200)),
            ("110x68+100+-30", (100, -30)),
            ("110x68-10+200", None),
            ("garbage", None),
        ],
    )
    def test_parse_geometry_position(self, geometry, expected):
        assert overlay_module._parse_geometry_position(geometry) == expected

    @pytest.mark.parametrize(
        ("x", "y", "expected"),
        [
            (100, 100, (100, 100)),  # 収まっていれば動かさない
            (-500, 100, (0, 100)),  # 左に外れた
            (1900, 100, (1810, 100)),  # 右にはみ出した
            (100, 1070, (100, 972)),  # 下（タスクバー）にはみ出した
            (100, -40, (100, 0)),  # 上に外れた
        ],
    )
    def test_clamp_into_work_area(self, x, y, expected):
        work = (0, 0, 1920, 1040)
        assert overlay_module._clamp_into_work_area(x, y, 110, 68, work) == expected

    def test_offscreen_widget_is_moved_back_when_shown(self, monkeypatch):
        overlay = _make_overlay_for_timer_tests()
        overlay._root.current_geometry = "110x32+-3000+500"
        requested = []

        def fake_nearest(rect):
            requested.append(rect)
            return (0, 0, 1920, 1040)

        monkeypatch.setattr(overlay_module, "_get_nearest_monitor_rect", fake_nearest)
        monkeypatch.setattr(overlay_module.time, "monotonic", lambda: 100.0)

        overlay.set_state(TrayState.RECORDING)

        assert requested == [(-3000, 500, -2890, 532)]
        assert overlay._root.geometry_calls == ["110x32+0+500"]
        assert overlay._root.deiconify_count == 1

    def test_onscreen_widget_keeps_user_position(self, monkeypatch):
        overlay = _make_overlay_for_timer_tests()
        overlay._root.current_geometry = "110x32+300+400"
        monkeypatch.setattr(
            overlay_module, "_get_nearest_monitor_rect", lambda rect: (0, 0, 1920, 1040),
        )

        overlay.set_state(TrayState.TRANSCRIBING)

        assert overlay._root.geometry_calls == []

    def test_unknown_monitor_leaves_position_untouched(self, monkeypatch):
        overlay = _make_overlay_for_timer_tests()
        overlay._root.current_geometry = "110x32+-3000+500"
        monkeypatch.setattr(overlay_module, "_get_nearest_monitor_rect", lambda rect: None)

        overlay.set_state(TrayState.TRANSCRIBING)

        assert overlay._root.geometry_calls == []

    def test_first_show_uses_default_position(self, monkeypatch):
        overlay = _make_overlay_for_timer_tests()
        overlay._positioned = False
        monkeypatch.setattr(
            overlay_module, "_get_active_monitor_rect", lambda: (0, 0, 1920, 1040),
        )
        nearest_calls = []
        monkeypatch.setattr(
            overlay_module,
            "_get_nearest_monitor_rect",
            lambda rect: nearest_calls.append(rect),
        )

        overlay.set_state(TrayState.TRANSCRIBING)

        assert overlay._root.geometry_calls == ["110x32+905+948"]
        assert overlay._positioned is True
        assert nearest_calls == []


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 API")
class TestNearestMonitorRectWindows:
    def test_far_offscreen_rect_maps_to_real_monitor(self):
        from src.platform.windows import get_nearest_monitor_rect

        work = get_nearest_monitor_rect((-100000, -100000, -99890, -99932))

        assert work is not None
        left, top, right, bottom = work
        assert right > left
        assert bottom > top


class TestFontFamily:
    """プラットフォーム別フォント設定のテスト。"""

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
    def test_windows_font(self):
        assert _FONT_FAMILY == "Segoe UI"

    @pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
    def test_mac_font(self):
        assert _FONT_FAMILY == "Helvetica Neue"


class TestGetActiveMonitorRect:
    """モニター情報取得のテスト。"""

    def test_returns_4_tuple(self):
        result = _get_active_monitor_rect()
        assert isinstance(result, tuple)
        assert len(result) == 4

    def test_all_elements_are_int(self):
        left, top, right, bottom = _get_active_monitor_rect()
        assert isinstance(left, int)
        assert isinstance(top, int)
        assert isinstance(right, int)
        assert isinstance(bottom, int)

    def test_right_greater_than_left(self):
        left, top, right, bottom = _get_active_monitor_rect()
        assert right > left

    def test_bottom_greater_than_top(self):
        left, top, right, bottom = _get_active_monitor_rect()
        assert bottom > top


class _MeterCanvas(_FakeCanvas):
    def __init__(self):
        super().__init__()
        self.coords_calls = {}

    def coords(self, item_id, *args):
        self.coords_calls[item_id] = args

    def bbox(self, item_id):
        return (0, 0, 44, 15)  # 3文字の状態テキスト相当

    def move(self, item_id, dx, dy):
        self.moves = getattr(self, "moves", {})
        self.moves[item_id] = self.moves.get(item_id, 0) + dx


def _make_overlay_with_meter():
    overlay = _make_overlay_for_timer_tests()
    overlay._body_canvas = _MeterCanvas()
    overlay._meter_ids = list(range(200, 200 + overlay_module._METER_BARS))
    return overlay


class TestLevelMeter:
    @pytest.mark.parametrize(
        ("rms", "expected"),
        [
            (0.0, 0.0),
            (10 ** (-60 / 20), 0.0),
            (10 ** (-36 / 20), 0.5),
            (10 ** (-12 / 20), 1.0),
            (1.0, 1.0),
        ],
    )
    def test_meter_fraction(self, rms, expected):
        assert overlay_module._meter_fraction(rms) == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("rms", "peak", "expected"),
        [
            (0.0005, 0.001, overlay_module._METER_COLOR_SILENCE),  # -66 dBFS
            (0.008, 0.05, overlay_module._METER_COLOR_VOICE),  # -42 dBFS（小声）
            (0.05, 0.3, overlay_module._METER_COLOR_VOICE),  # -26 dBFS
            (0.3, 0.95, overlay_module._METER_COLOR_CLIP),
        ],
    )
    def test_meter_color(self, rms, peak, expected):
        assert overlay_module._meter_color(rms, peak) == expected

    def test_push_level_keeps_latest_bars_only(self):
        overlay = _make_overlay_for_timer_tests()
        for i in range(overlay_module._METER_BARS + 5):
            overlay.push_level(i / 1000, i / 1000)
        assert len(overlay._levels) == overlay_module._METER_BARS
        assert overlay._levels[-1][0] == pytest.approx(
            (overlay_module._METER_BARS + 4) / 1000
        )

    def test_push_level_ignored_when_overlay_disabled(self):
        overlay = _make_overlay_for_timer_tests()
        overlay._cfg = type("Cfg", (), {"enabled": False})()
        overlay.push_level(0.1, 0.1)
        assert len(overlay._levels) == 0

    def test_draw_meter_right_aligns_newest_level(self):
        overlay = _make_overlay_with_meter()
        overlay.push_level(10 ** (-12 / 20), 0.3)
        overlay._draw_meter()
        canvas = overlay._body_canvas
        newest = overlay._meter_ids[-1]
        oldest = overlay._meter_ids[0]
        _, top, _, bottom = canvas.coords_calls[newest]
        assert bottom - top == 2 * overlay_module._METER_HALF_HEIGHT
        _, top, _, bottom = canvas.coords_calls[oldest]
        assert bottom - top == 2  # 未入力の棒は最小高さ

    def test_meter_shown_while_recording_and_hidden_after(self, monkeypatch):
        overlay = _make_overlay_with_meter()
        monkeypatch.setattr(overlay_module.time, "monotonic", lambda: 100.0)
        overlay.push_level(0.1, 0.1)  # 前回録音の残り

        overlay.set_state(TrayState.RECORDING)
        canvas = overlay._body_canvas
        assert canvas.coords_calls[overlay._label_id] == (
            overlay_module._TIMER_X,
            overlay_module._CONTENT_CY,
        )
        shown = [kw for item, kw in canvas.itemconfigs if item == overlay._meter_ids[0]]
        assert shown[0] == {"state": "normal"}

        overlay.set_state(TrayState.TRANSCRIBING)
        assert canvas.coords_calls[overlay._label_id] == (
            overlay_module._TEXT_X,
            overlay_module._CONTENT_CY,
        )
        states = [
            kw["state"]
            for item, kw in canvas.itemconfigs
            if item == overlay._meter_ids[0] and "state" in kw
        ]
        assert states[-1] == "hidden"


class _Event:
    def __init__(self, x_root, y_root):
        self.x_root = x_root
        self.y_root = y_root


class _DragRoot(_FakeRoot):
    def winfo_x(self):
        return 100

    def winfo_y(self):
        return 100


class TestClickAndDrag:
    def _overlay(self, clicks):
        overlay = _make_overlay_for_timer_tests()
        overlay._root = _DragRoot()
        overlay._on_click = lambda: clicks.append(True)
        return overlay

    def test_click_without_movement_toggles_recording(self, monkeypatch):
        clicks = []
        overlay = self._overlay(clicks)
        monkeypatch.setattr(
            overlay_module.threading,
            "Thread",
            lambda target, daemon: type("T", (), {"start": lambda self: target()})(),
        )
        overlay._on_press(_Event(10, 10))
        overlay._on_drag_motion(_Event(11, 11))  # しきい値未満の揺れ
        overlay._on_release(_Event(11, 11))
        assert clicks == [True]
        assert overlay._root.geometry_calls == []

    def test_drag_moves_window_without_toggling(self):
        clicks = []
        overlay = self._overlay(clicks)
        overlay._on_press(_Event(10, 10))
        overlay._on_drag_motion(_Event(30, 25))
        overlay._on_release(_Event(30, 25))
        assert clicks == []
        assert overlay._root.geometry_calls == ["+120+115"]


class TestIdleAndBusyLayout:
    def _overlay(self):
        overlay = _make_overlay_with_meter()
        overlay._mic_ids = [300, 301, 302, 303]
        overlay._dot_ids = [400, 401, 402]
        return overlay

    def test_mic_hidden_while_recording_and_back_when_processing(self, monkeypatch):
        overlay = self._overlay()
        monkeypatch.setattr(overlay_module.time, "monotonic", lambda: 100.0)
        canvas = overlay._body_canvas

        overlay.set_state(TrayState.RECORDING)
        mic_states = [kw["state"] for item, kw in canvas.itemconfigs if item == 300 and "state" in kw]
        assert mic_states[-1] == "hidden"

        overlay.set_state(TrayState.TRANSCRIBING)
        mic_states = [kw["state"] for item, kw in canvas.itemconfigs if item == 300 and "state" in kw]
        assert mic_states[-1] == "normal"
        mic_fills = [kw["fill"] for item, kw in canvas.itemconfigs if item == 300 and "fill" in kw]
        assert mic_fills[-1] == "#FFD700"

    def test_busy_dots_animate_while_processing(self):
        overlay = self._overlay()
        canvas = overlay._body_canvas

        overlay.set_state(TrayState.TRANSCRIBING)
        assert overlay._busy_after_id is not None
        first = [kw["fill"] for item, kw in canvas.itemconfigs if item == 400 and "fill" in kw]
        assert first[-1] == "#FFD700"

        # 次のフレームで2つ目のドットが光る
        _, _, callback = overlay._root.after_calls[-1]
        callback()
        second = [kw["fill"] for item, kw in canvas.itemconfigs if item == 401 and "fill" in kw]
        assert second[-1] == "#FFD700"
        first = [kw["fill"] for item, kw in canvas.itemconfigs if item == 400 and "fill" in kw]
        assert first[-1] == "#555555"

    def test_busy_dots_stop_when_idle(self):
        overlay = self._overlay()
        canvas = overlay._body_canvas

        overlay.set_state(TrayState.TRANSCRIBING)
        busy_id = overlay._busy_after_id
        overlay.set_state(TrayState.IDLE)

        assert overlay._busy_after_id is None
        assert busy_id in overlay._root.cancelled
        dot_states = [kw["state"] for item, kw in canvas.itemconfigs if item == 400 and "state" in kw]
        assert dot_states[-1] == "hidden"


class TestStatusCentering:
    def _overlay(self):
        overlay = _make_overlay_with_meter()
        overlay._mic_ids = [300, 301, 302, 303]
        overlay._dot_ids = [400, 401, 402]
        return overlay

    def _group_bounds(self, overlay, busy):
        canvas = overlay._body_canvas
        left = overlay._mic_x - overlay_module._MIC_HALF_WIDTH
        if busy:
            right = canvas.coords_calls[overlay._dot_ids[-1]][2]
        else:
            right = canvas.coords_calls[overlay._label_id][0] + 44
        return left, right

    @pytest.mark.parametrize(
        ("state", "busy"),
        [(TrayState.IDLE, False), (TrayState.TRANSCRIBING, True)],
    )
    def test_icon_and_text_group_is_centered(self, state, busy):
        overlay = self._overlay()
        overlay.set_state(state)
        left, right = self._group_bounds(overlay, busy)
        assert left == pytest.approx(overlay_module._WIDTH - right)

    def test_mic_moves_by_delta_between_layouts(self):
        overlay = self._overlay()
        overlay.set_state(TrayState.TRANSCRIBING)
        busy_x = overlay._mic_x
        overlay.set_state(TrayState.IDLE)
        moved = overlay._body_canvas.moves[300]
        assert overlay._mic_x > busy_x  # 待機中はドットが無い分右へ寄る
        assert moved == pytest.approx(overlay._mic_x - overlay_module._MIC_CX)
