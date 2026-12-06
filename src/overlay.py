"""フローティング録音ウィジェット。録音中は入力レベルの波形と経過時間を表示する。"""

from __future__ import annotations

import logging
import math
import re
import sys
import threading
import time
import tkinter as tk
from collections import deque
from collections.abc import Callable

from src.config import OverlayConfig
from src.platform import is_mac, is_windows
from src.tray import TrayState

logger = logging.getLogger(__name__)

# 録音以外の状態テキストの色（録音中はレベルメーターで状態を示す）
_STATE_TEXT_COLORS: dict[TrayState, str] = {
    TrayState.IDLE: "#AAAAAA",
    TrayState.LOADING: "#FF9F40",
    TrayState.TRANSCRIBING: "#FFD700",
    TrayState.POSTPROCESSING: "#C77DFF",
}

# 「…」の代わりにドットのアニメーションで進行中を示す
_STATE_LABELS: dict[TrayState, str] = {
    TrayState.IDLE: "待機中",
    TrayState.LOADING: "準備中",
    TrayState.RECORDING: "録音中",
    TrayState.SPEECH_DETECTED: "録音中",
    TrayState.TRANSCRIBING: "処理中",
    TrayState.POSTPROCESSING: "校正中",
}

# 進行中ドットのアニメーションを出す状態
_BUSY_STATES = frozenset(
    {TrayState.LOADING, TrayState.TRANSCRIBING, TrayState.POSTPROCESSING}
)

# レイアウト定数
# 待機・処理中: [マイク] 状態テキスト [進行ドット] を中央寄せ
# 録音中:       [レベルメーター] 経過時間
# 本体クリックで録音トグル、ドラッグで移動、右クリックで隠す。
_WIDTH = 110
_HEIGHT = 32
_CONTENT_CY = 16
_MIC_CX = 14
_MIC_HALF_WIDTH = 7
_MIC_TEXT_GAP = 7
_TEXT_X = 28
_TIMER_X = 84
_DOT_GAP = 8
_DOT_PITCH = 6
_DOT_RADIUS = 1.5
_FALLBACK_TEXT_WIDTH = 45
# 録音経過タイマーとレベルメーターを同じループで更新する（約20fps）
_TIMER_UPDATE_MS = 50
_BUSY_ANIMATION_MS = 300
# これ以上動いたらクリックではなくドラッグとみなす
_DRAG_THRESHOLD_PX = 3

# レベルメーター（録音中のみ表示）。左が古く右が新しい入力レベルの棒列。
_METER_LEFT = 8
_METER_BARS = 18
_METER_BAR_WIDTH = 2
_METER_BAR_PITCH = 3
_METER_HALF_HEIGHT = 11
_METER_FLOOR_DB = -60.0
_METER_CEIL_DB = -12.0
# 色は3段だけ: 無音（灰）/ 声が入っている（緑）/ 音割れ（赤）
_METER_SILENCE_DB = -50.0
_METER_CLIP_PEAK = 0.89  # 約 -1 dBFS
_METER_COLOR_SILENCE = "#5A5A5A"
_METER_COLOR_VOICE = "#34C759"
_METER_COLOR_CLIP = "#FF3B30"

# プラットフォーム別フォント
_FONT_FAMILY = "Helvetica Neue" if sys.platform == "darwin" else "Segoe UI"


def _level_to_db(level: float) -> float:
    """振幅 (0〜1) を dBFS に変換する。無音は -inf の代わりに -120 を返す。"""
    if level <= 1e-6:
        return -120.0
    return 20.0 * math.log10(level)


def _meter_fraction(rms: float) -> float:
    """RMS をメーターの高さ比率 (0〜1) に変換する。"""
    db = _level_to_db(rms)
    span = _METER_CEIL_DB - _METER_FLOOR_DB
    return max(0.0, min(1.0, (db - _METER_FLOOR_DB) / span))


def _meter_color(rms: float, peak: float) -> str:
    """入力レベルに応じたメーター色を返す（音割れ / 声 / 無音）。"""
    if peak >= _METER_CLIP_PEAK:
        return _METER_COLOR_CLIP
    if _level_to_db(rms) < _METER_SILENCE_DB:
        return _METER_COLOR_SILENCE
    return _METER_COLOR_VOICE


def _is_recording_state(state: TrayState) -> bool:
    """録音タイマーを表示する状態かどうかを返す。"""
    return state in (TrayState.RECORDING, TrayState.SPEECH_DETECTED)


def _format_elapsed_seconds(elapsed_seconds: float) -> str:
    """経過秒数を MM:SS 形式に整形する。"""
    total_seconds = max(0, int(elapsed_seconds))
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes:02d}:{seconds:02d}"


def _get_active_monitor_rect() -> tuple[int, int, int, int]:
    """アクティブウィンドウがあるモニターのワークエリア (left, top, right, bottom) を返す。"""
    if sys.platform == "win32":
        from src.platform.windows import get_active_monitor_rect
        return get_active_monitor_rect()
    elif sys.platform == "darwin":
        from src.platform.darwin import get_active_monitor_rect
        return get_active_monitor_rect()
    else:
        return (0, 0, 1920, 1080)


def _get_nearest_monitor_rect(
    rect: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    """矩形に最も近いモニターのワークエリアを返す。判定できない環境では None。"""
    if is_windows():
        from src.platform.windows import get_nearest_monitor_rect
        return get_nearest_monitor_rect(rect)
    return None


# 左上基準の "+X+Y" のみ扱う（負座標は "+-100" 形式）。右下基準の "-X" は対象外。
_GEOMETRY_RE = re.compile(r"^\d+x\d+\+(-?\d+)\+(-?\d+)$")


def _parse_geometry_position(geometry: str) -> tuple[int, int] | None:
    """Tk の geometry 文字列 ("WxH+X+Y") からウィンドウ左上座標を取り出す。"""
    match = _GEOMETRY_RE.match(geometry.strip())
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2)))


def _clamp_into_work_area(
    x: int,
    y: int,
    width: int,
    height: int,
    work: tuple[int, int, int, int],
) -> tuple[int, int]:
    """ウィンドウ全体がワークエリアに収まるよう、最小限の移動量で座標を補正する。"""
    left, top, right, bottom = work
    x = max(left, min(x, right - width))
    y = max(top, min(y, bottom - height))
    return (x, y)


def _setup_overlay_window(root: tk.Tk) -> None:
    """プラットフォーム固有のウィンドウ属性を設定する。"""
    if sys.platform == "win32":
        from src.platform.windows import setup_overlay_window
        setup_overlay_window(root)
    elif sys.platform == "darwin":
        from src.platform.darwin import setup_overlay_window
        setup_overlay_window(root)
        # オプション: Cmd キートグルでクリックスルーを動的に切り替え
        try:
            from src.platform.darwin import setup_overlay_event_monitor
            setup_overlay_event_monitor(root)
        except Exception:
            logger.debug("Cmd キートグルイベントモニターの設定に失敗しました", exc_info=True)


class OverlayIndicator:
    """録音状態とレベルメーターを表示するフローティングウィジェット。"""

    def __init__(self, cfg: OverlayConfig, on_click: Callable[[], None] | None = None) -> None:
        self._cfg = cfg
        self._on_click = on_click
        self._root: tk.Tk | None = None
        self._body_canvas: tk.Canvas | None = None
        self._label_id: int | None = None
        self._ready = threading.Event()
        self._current_state = TrayState.IDLE
        self._positioned = False
        self._recording_started_at: float | None = None
        self._timer_after_id: str | None = None
        # レベルメーター: 録音スレッドが append し、Tk スレッドが描画時に読む
        self._levels: deque[tuple[float, float]] = deque(maxlen=_METER_BARS)
        self._meter_ids: list[int] = []
        self._mic_ids: list[int] = []
        self._dot_ids: list[int] = []
        self._busy_after_id: str | None = None
        self._busy_step = 0
        self._mic_x = float(_MIC_CX)
        # ドラッグ用
        self._drag_x = 0
        self._drag_y = 0
        self._press_x = 0
        self._press_y = 0
        self._dragged = False

        if not cfg.enabled:
            return

        t = threading.Thread(target=self._run_tk, daemon=True)
        t.start()
        self._ready.wait(timeout=5.0)

    def _run_tk(self) -> None:
        """専用スレッドで tkinter mainloop を実行する。"""
        try:
            self._root = tk.Tk()
            root = self._root

            root.overrideredirect(True)
            root.attributes("-topmost", True)
            root.configure(bg="#2D2D2D")
            root.geometry(f"{_WIDTH}x{_HEIGHT}")

            # プラットフォーム固有のウィンドウ属性を設定
            _setup_overlay_window(root)

            # ── ボディ（レベルメーター + 状態テキスト）───────
            self._body_canvas = tk.Canvas(
                root, width=_WIDTH, height=_HEIGHT,
                bg="#2D2D2D", highlightthickness=0, cursor="hand2",
            )
            self._body_canvas.pack(fill="both", expand=True)
            canvas = self._body_canvas

            # マイクアイコン（待機・処理中のみ。録音中はメーターに置き換わる）
            self._create_mic_icon(_STATE_TEXT_COLORS[TrayState.IDLE])

            # 状態テキスト（録音中は経過時間）
            self._label_id = canvas.create_text(
                _TEXT_X, _CONTENT_CY, text="待機中",
                fill="#AAAAAA", font=(_FONT_FAMILY, 11),
                anchor="w",
            )

            # 進行中ドット
            for _ in range(3):
                self._dot_ids.append(canvas.create_oval(
                    0, 0, 0, 0, fill="#555555", outline="", state="hidden",
                ))
            self._layout_status(busy=False)

            # レベルメーター (左側、録音中のみ表示)
            for i in range(_METER_BARS):
                x = _METER_LEFT + i * _METER_BAR_PITCH
                self._meter_ids.append(self._body_canvas.create_rectangle(
                    x, _CONTENT_CY - 1, x + _METER_BAR_WIDTH, _CONTENT_CY + 1,
                    fill=_METER_COLOR_SILENCE, outline="", state="hidden",
                ))

            # クリック → 録音トグル / ドラッグ → 移動 / 右クリック → 隠す
            self._body_canvas.bind("<ButtonPress-1>", self._on_press)
            self._body_canvas.bind("<B1-Motion>", self._on_drag_motion)
            self._body_canvas.bind("<ButtonRelease-1>", self._on_release)
            # Tk on macOS reports the secondary button as Button-2
            right_click = "<Button-2>" if is_mac() else "<Button-3>"
            self._body_canvas.bind(right_click, lambda e: self._hide())

            # 初期状態は非表示
            root.withdraw()
            self._ready.set()
            root.mainloop()
        except Exception:
            logger.exception("オーバーレイの初期化に失敗しました")
            self._ready.set()

    def _create_mic_icon(self, color: str) -> None:
        """マイクアイコンを描画する（色は _set_mic_color で変える）。"""
        if self._body_canvas is None:
            return
        canvas = self._body_canvas
        cx, cy = _MIC_CX, _CONTENT_CY
        self._mic_ids = [
            canvas.create_oval(cx - 4, cy - 10, cx + 4, cy + 1, fill=color, outline=""),
            canvas.create_arc(
                cx - 7, cy - 6, cx + 7, cy + 6, start=180, extent=180,
                style="arc", outline=color, width=2,
            ),
            canvas.create_line(cx, cy + 6, cx, cy + 10, fill=color, width=2),
            canvas.create_line(cx - 4, cy + 10, cx + 4, cy + 10, fill=color, width=2),
        ]

    def _layout_status(self, *, busy: bool) -> None:
        """マイク・状態テキスト・（処理中なら）ドットの一群を横方向の中央に置く。"""
        if self._body_canvas is None or not self._mic_ids or self._label_id is None:
            return
        canvas = self._body_canvas
        bbox = canvas.bbox(self._label_id)
        text_width = bbox[2] - bbox[0] if bbox else _FALLBACK_TEXT_WIDTH
        dots_width = (
            _DOT_GAP + _DOT_PITCH * (len(self._dot_ids) - 1) + 2 * _DOT_RADIUS
            if busy and self._dot_ids
            else 0
        )
        group_width = 2 * _MIC_HALF_WIDTH + _MIC_TEXT_GAP + text_width + dots_width
        left = (_WIDTH - group_width) / 2

        mic_x = left + _MIC_HALF_WIDTH
        for item_id in self._mic_ids:
            canvas.move(item_id, mic_x - self._mic_x, 0)
        self._mic_x = mic_x

        text_x = left + 2 * _MIC_HALF_WIDTH + _MIC_TEXT_GAP
        canvas.coords(self._label_id, text_x, _CONTENT_CY)

        dot_x = text_x + text_width + _DOT_GAP + _DOT_RADIUS
        for i, dot_id in enumerate(self._dot_ids):
            x = dot_x + i * _DOT_PITCH
            canvas.coords(
                dot_id,
                x - _DOT_RADIUS, _CONTENT_CY - _DOT_RADIUS,
                x + _DOT_RADIUS, _CONTENT_CY + _DOT_RADIUS,
            )

    def _set_mic_color(self, color: str) -> None:
        if self._body_canvas is None or not self._mic_ids:
            return
        body, arc, *lines = self._mic_ids
        self._body_canvas.itemconfig(body, fill=color)
        self._body_canvas.itemconfig(arc, outline=color)
        for line_id in lines:
            self._body_canvas.itemconfig(line_id, fill=color)

    def _start_busy_animation(self, color: str) -> None:
        """処理中ドットを順に光らせる。ドットが無い環境（テスト等）では何もしない。"""
        self._stop_busy_animation()
        if self._root is None or self._body_canvas is None or not self._dot_ids:
            return
        for dot_id in self._dot_ids:
            self._body_canvas.itemconfig(dot_id, state="normal")
        self._busy_step = 0
        self._tick_busy_animation(color)

    def _tick_busy_animation(self, color: str) -> None:
        self._busy_after_id = None
        if self._root is None or self._body_canvas is None:
            return
        active = self._busy_step % len(self._dot_ids)
        for i, dot_id in enumerate(self._dot_ids):
            self._body_canvas.itemconfig(dot_id, fill=color if i == active else "#555555")
        self._busy_step += 1
        self._busy_after_id = self._root.after(
            _BUSY_ANIMATION_MS, lambda: self._tick_busy_animation(color),
        )

    def _stop_busy_animation(self) -> None:
        if self._root is not None and self._busy_after_id is not None:
            try:
                self._root.after_cancel(self._busy_after_id)
            except tk.TclError:
                logger.debug("処理中アニメーションのキャンセルに失敗しました", exc_info=True)
        self._busy_after_id = None
        if self._body_canvas is not None:
            for dot_id in self._dot_ids:
                self._body_canvas.itemconfig(dot_id, state="hidden")

    def _on_press(self, event: tk.Event) -> None:
        self._press_x = self._drag_x = event.x_root
        self._press_y = self._drag_y = event.y_root
        self._dragged = False

    def _on_release(self, event: tk.Event) -> None:
        if self._dragged:
            return
        if self._on_click is not None:
            threading.Thread(target=self._on_click, daemon=True).start()

    def _on_drag_motion(self, event: tk.Event) -> None:
        if self._root is None:
            return
        if not self._dragged:
            moved = max(
                abs(event.x_root - self._press_x),
                abs(event.y_root - self._press_y),
            )
            if moved < _DRAG_THRESHOLD_PX:
                return
            self._dragged = True
        dx = event.x_root - self._drag_x
        dy = event.y_root - self._drag_y
        x = self._root.winfo_x() + dx
        y = self._root.winfo_y() + dy
        self._root.geometry(f"+{x}+{y}")
        self._drag_x = event.x_root
        self._drag_y = event.y_root

    def _position_on_active_monitor(self) -> None:
        """アクティブモニターの下部中央にウィジェットを配置する。"""
        if self._root is None:
            return
        left, top, right, bottom = _get_active_monitor_rect()
        x = left + (right - left - _WIDTH) // 2
        y = bottom - _HEIGHT - 60  # タスクバー/Dock の少し上
        self._root.geometry(f"{_WIDTH}x{_HEIGHT}+{x}+{y}")

    def _place_for_show(self) -> None:
        """表示前に位置を決める。初回は既定位置、以降は画面外なら画面内へ戻す。"""
        if not self._positioned:
            self._position_on_active_monitor()
            self._positioned = True
            return
        self._ensure_on_screen()

    def _ensure_on_screen(self) -> None:
        """モニター構成の変化やドラッグで画面外に出たウィジェットを最寄りモニター内へ戻す。"""
        if self._root is None:
            return
        # 非表示中は winfo_x/y が実位置を返さないことがあるため、geometry 文字列から読む
        try:
            position = _parse_geometry_position(self._root.geometry())
        except tk.TclError:
            logger.debug("オーバーレイ位置の取得に失敗しました", exc_info=True)
            return
        if position is None:
            return
        x, y = position
        work = _get_nearest_monitor_rect((x, y, x + _WIDTH, y + _HEIGHT))
        if work is None:
            return
        new_x, new_y = _clamp_into_work_area(x, y, _WIDTH, _HEIGHT, work)
        if (new_x, new_y) != (x, y):
            logger.info(
                "オーバーレイが画面外にあったため移動しました: (%d, %d) -> (%d, %d)",
                x, y, new_x, new_y,
            )
            self._root.geometry(f"{_WIDTH}x{_HEIGHT}+{new_x}+{new_y}")

    def push_level(self, rms: float, peak: float) -> None:
        """録音スレッドから入力レベルを受け取る。描画はタイマーループで行う。"""
        if not self._cfg.enabled:
            return
        self._levels.append((float(rms), float(peak)))

    def _set_meter_visible(self, visible: bool) -> None:
        """録音中はメーター+経過時間、それ以外はマイク+状態テキストに切り替える。"""
        if self._body_canvas is None or not self._meter_ids:
            return
        canvas = self._body_canvas
        meter_state = "normal" if visible else "hidden"
        mic_state = "hidden" if visible else "normal"
        for item_id in self._meter_ids:
            canvas.itemconfig(item_id, state=meter_state)
        for item_id in self._mic_ids:
            canvas.itemconfig(item_id, state=mic_state)
        if self._label_id is not None:
            x = _TIMER_X if visible else _TEXT_X
            canvas.coords(self._label_id, x, _CONTENT_CY)
            canvas.itemconfig(self._label_id, anchor="center" if visible else "w")

    def _draw_meter(self) -> None:
        """直近の入力レベルを中央対称の棒列として描画する。"""
        if self._body_canvas is None or not self._meter_ids:
            return
        canvas = self._body_canvas
        levels = list(self._levels)
        padding = len(self._meter_ids) - len(levels)
        for i, item_id in enumerate(self._meter_ids):
            if i < padding:
                rms, peak = 0.0, 0.0
            else:
                rms, peak = levels[i - padding]
            half = max(1, round(_meter_fraction(rms) * _METER_HALF_HEIGHT))
            x = _METER_LEFT + i * _METER_BAR_PITCH
            canvas.coords(
                item_id,
                x, _CONTENT_CY - half, x + _METER_BAR_WIDTH, _CONTENT_CY + half,
            )
            canvas.itemconfig(item_id, fill=_meter_color(rms, peak))

    def _start_recording_timer(self) -> None:
        """録音経過タイマーを開始する。"""
        if self._root is None or self._body_canvas is None or self._label_id is None:
            return
        if self._recording_started_at is None:
            self._recording_started_at = time.monotonic()
            self._levels.clear()
            self._set_meter_visible(True)
        if self._timer_after_id is None:
            self._update_recording_timer()

    def _stop_recording_timer(self) -> None:
        """録音経過タイマーを停止して開始時刻をリセットする。"""
        if self._root is not None and self._timer_after_id is not None:
            try:
                self._root.after_cancel(self._timer_after_id)
            except tk.TclError:
                logger.debug("録音タイマーのキャンセルに失敗しました", exc_info=True)
        self._timer_after_id = None
        self._recording_started_at = None
        self._set_meter_visible(False)

    def _update_recording_timer(self) -> None:
        """録音経過タイマーの表示を更新し、次回更新を予約する。"""
        self._timer_after_id = None
        if (
            self._root is None
            or self._body_canvas is None
            or self._label_id is None
            or not _is_recording_state(self._current_state)
        ):
            return
        if self._recording_started_at is None:
            self._recording_started_at = time.monotonic()

        elapsed = time.monotonic() - self._recording_started_at
        self._body_canvas.itemconfig(
            self._label_id,
            text=_format_elapsed_seconds(elapsed),
            fill="#FFFFFF",
        )
        self._draw_meter()
        self._timer_after_id = self._root.after(_TIMER_UPDATE_MS, self._update_recording_timer)

    def set_state(self, state: TrayState) -> None:
        """ウィジェットの状態を変更する。"""
        if not self._cfg.enabled or self._root is None:
            return

        def _update() -> None:
            if self._root is None or self._body_canvas is None:
                return

            prev_state = self._current_state
            self._current_state = state
            color = _STATE_TEXT_COLORS.get(state, "#FFFFFF")
            label = _STATE_LABELS.get(state, "")

            if _is_recording_state(state):
                self._stop_busy_animation()
                self._place_for_show()
                self._start_recording_timer()
                self._root.deiconify()
                self._root.lift()
            elif state == TrayState.IDLE:
                self._stop_recording_timer()
                self._stop_busy_animation()
                self._set_mic_color(color)
                self._body_canvas.itemconfig(self._label_id, text=label, fill=color)
                self._layout_status(busy=False)
                # LOADING → IDLE 遷移時はオーバーレイを自動で非表示にする
                if prev_state == TrayState.LOADING:
                    self._root.withdraw()
                    self._positioned = False
            else:
                self._stop_recording_timer()
                self._place_for_show()
                self._set_mic_color(color)
                self._body_canvas.itemconfig(self._label_id, text=label, fill=color)
                self._layout_status(busy=state in _BUSY_STATES)
                if state in _BUSY_STATES:
                    self._start_busy_animation(color)
                else:
                    self._stop_busy_animation()
                self._root.deiconify()
                self._root.lift()

        try:
            self._root.after(0, _update)
        except Exception:
            logger.debug("オーバーレイの更新に失敗しました", exc_info=True)

    def _hide(self) -> None:
        """ウィジェットを非表示にする。次回表示時に再配置される。"""
        if self._root is not None:
            self._root.withdraw()
            self._positioned = False

    def stop(self) -> None:
        """オーバーレイを停止する。"""
        if self._root is not None:
            try:
                def _destroy() -> None:
                    self._stop_recording_timer()
                    self._stop_busy_animation()
                    if self._root is not None:
                        self._root.destroy()

                self._root.after(0, _destroy)
            except Exception:
                pass
