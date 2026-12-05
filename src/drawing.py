"""Pixel drawing state, undo and foreground centering (no terminal dependencies)."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps


class DrawingCanvas:
    def __init__(self, shape: tuple[int, int]) -> None:
        self.pixels = np.zeros(shape, dtype=np.float64)
        self.cursor = (shape[1] // 2, shape[0] // 2)
        self.brush = 1
        self.eraser = False
        self.draw_on_move = False
        self.history: list[np.ndarray] = []
        self.last_point: tuple[int, int] | None = None
        self.stroke_eraser = False

    def remember(self) -> None:
        self.history.append(self.pixels.copy())
        self.history = self.history[-32:]

    def set_image(self, image: np.ndarray) -> None:
        image = np.asarray(image, dtype=np.float64)
        if image.shape != self.pixels.shape or not np.isfinite(image).all() or np.any((image < 0) | (image > 1)):
            raise ValueError('Drawing image has invalid shape or pixel values.')
        self.remember()
        self.pixels = image.copy()
        self.last_point = None

    def clear(self) -> None:
        self.remember()
        self.pixels.fill(0)
        self.last_point = None

    def undo(self) -> None:
        if self.history:
            self.pixels = self.history.pop()
        self.last_point = None

    def dab(self, x: int, y: int, erase: bool | None = None) -> None:
        height, width = self.pixels.shape
        x, y = max(0, min(width - 1, x)), max(0, min(height - 1, y))
        radius = self.brush - 1
        self.pixels[max(0, y-radius):min(height, y+radius+1),
                    max(0, x-radius):min(width, x+radius+1)] = 0 if (self.eraser if erase is None else erase) else 1
        self.cursor = (x, y)

    def begin_stroke(self, x: int, y: int, erase: bool | None = None) -> None:
        self.remember()
        self.stroke_eraser = self.eraser if erase is None else erase
        self.last_point = (x, y)
        self.dab(x, y, self.stroke_eraser)

    def stroke_to(self, x: int, y: int) -> None:
        if self.last_point is None:
            return
        x0, y0 = self.last_point
        distance = max(abs(x - x0), abs(y - y0), 1)
        for step in range(1, distance + 1):
            self.dab(round(x0+(x-x0)*step/distance), round(y0+(y-y0)*step/distance), self.stroke_eraser)
        self.last_point = (x, y)

    def end_stroke(self) -> None:
        self.last_point = None

    def move(self, dx: int, dy: int) -> bool:
        x, y = self.cursor
        height, width = self.pixels.shape
        target = (max(0, min(width-1, x+dx)), max(0, min(height-1, y+dy)))
        changed = target != self.cursor
        if self.draw_on_move and changed:
            self.begin_stroke(*self.cursor)
            self.stroke_to(*target)
            self.end_stroke()
        self.cursor = target
        return changed and self.draw_on_move

    def center(self) -> None:
        active = np.argwhere(self.pixels > .1)
        if not len(active):
            return
        low, high = active.min(axis=0), active.max(axis=0) + 1
        crop = self.pixels[low[0]:high[0], low[1]:high[1]]
        image = Image.fromarray(np.uint8(np.clip(crop * 255, 0, 255)))
        height, width = self.pixels.shape
        image = ImageOps.contain(image, (max(1, round(width*.75)), max(1, round(height*.75))), Image.Resampling.LANCZOS)
        canvas = Image.new('L', (width, height))
        canvas.paste(image, ((width-image.width)//2, (height-image.height)//2))
        self.set_image(np.asarray(canvas, dtype=np.float64) / 255.)
