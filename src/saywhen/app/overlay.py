"""Floating level meter for the recording. The panel never takes focus, so typing stays in your text box."""

from collections import deque

import AppKit
import numpy as np
from PyObjCTools import AppHelper

BARS = 36
WIDTH, HEIGHT = 240, 44
FPS = 30


class _Bars(AppKit.NSView):
    levels = ()

    def drawRect_(self, _rect):
        AppKit.NSColor.colorWithWhite_alpha_(0.0, 0.78).setFill()
        AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(self.bounds(), 14, 14).fill()
        AppKit.NSColor.whiteColor().setFill()
        step = WIDTH / (BARS + 1)
        for i, level in enumerate(self.levels):
            height = max(2.0, level * (HEIGHT - 14))
            AppKit.NSBezierPath.fillRect_(
                ((step * (i + 0.75), (HEIGHT - height) / 2), (step * 0.5, height))
            )


class Overlay:
    def __init__(self):
        self.levels = deque([0.0] * BARS, maxlen=BARS)
        self.visible = False

    def push(self, frame: np.ndarray) -> None:
        """Add one audio frame. Safe to call from any thread."""
        rms = float(np.sqrt(np.mean(np.square(frame))))
        self.levels.append(min(1.0, (rms * 8) ** 0.7))  # speech RMS is roughly 0.02 to 0.2

    def run(self) -> None:
        """Run the AppKit loop on the main thread until Ctrl+C."""
        app = AppKit.NSApplication.sharedApplication()
        app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
        screen = AppKit.NSScreen.mainScreen().frame()
        panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            (((screen.size.width - WIDTH) / 2, 96), (WIDTH, HEIGHT)),
            AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel,
            AppKit.NSBackingStoreBuffered,
            False,
        )
        panel.setLevel_(AppKit.NSStatusWindowLevel)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(AppKit.NSColor.clearColor())
        panel.setIgnoresMouseEvents_(True)
        panel.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        view = _Bars.alloc().initWithFrame_(((0, 0), (WIDTH, HEIGHT)))
        panel.setContentView_(view)

        def tick(_timer):
            if self.visible and not panel.isVisible():
                panel.orderFrontRegardless()
            elif not self.visible and panel.isVisible():
                panel.orderOut_(None)
            view.levels = tuple(self.levels)
            view.setNeedsDisplay_(True)

        self._timer = AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
            1 / FPS, True, tick
        )
        AppHelper.runConsoleEventLoop(installInterrupt=True)
