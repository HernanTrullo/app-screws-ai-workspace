"""Central PNG icon registry.

Lucide PNG assets can be placed in ``gui/assets/icons`` using the names in
``ICON_FILES``. The interface remains functional without them and never falls
back to emoji glyphs, avoiding encoding and platform font issues.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from typing import Dict, Optional


ICON_DIR = Path(__file__).resolve().parents[1] / "assets" / "icons"
ICON_FILES = {
    "screws": "orbit.png",
    "ai": "brain-circuit.png",
    "traditional": "table-properties.png",
    "settings": "settings.png",
    "calculate": "calculator.png",
    "inverse": "target.png",
    "reset": "rotate-ccw.png",
    "load": "folder-open.png",
    "save": "save.png",
    "copy": "copy.png",
}


class IconRegistry:
    """Keep PhotoImage references alive for the lifetime of the application."""

    def __init__(self, master: tk.Misc):
        self.master = master
        self._images: Dict[str, tk.PhotoImage] = {}

    def get(self, name: str) -> Optional[tk.PhotoImage]:
        if name in self._images:
            return self._images[name]
        filename = ICON_FILES.get(name)
        if not filename:
            return None
        path = ICON_DIR / filename
        if not path.exists():
            return None
        image = tk.PhotoImage(master=self.master, file=str(path))
        self._images[name] = image
        return image


__all__ = ["ICON_DIR", "ICON_FILES", "IconRegistry"]
