"""Desktop application entry point."""

import ctypes
import sys
import tkinter as tk

from gui.app import App


def configure_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass


def create_root():
    configure_dpi_awareness()
    try:
        import ttkbootstrap as tb

        return tb.Window(themename="flatly")
    except ImportError:
        return tk.Tk()


if __name__ == "__main__":
    root = create_root()
    app = App(root)
    root.mainloop()
