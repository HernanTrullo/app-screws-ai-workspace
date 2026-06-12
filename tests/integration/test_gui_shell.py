import tkinter as tk
import time

import pytest

from gui.app import App
from main import create_root


@pytest.mark.gui
def test_gui_shell_builds_without_entering_mainloop():
    try:
        root = create_root()
    except tk.TclError as exc:
        pytest.skip(f"Tk no disponible en este entorno: {exc}")

    try:
        root.withdraw()
        app = App(root)
        root.update_idletasks()

        assert app.current_view == "screws"
        assert app.app_state.robot.id in app.app_state.available_robots
        assert set(app.nav_buttons) == {"screws", "ia", "traditional", "settings"}
        assert "screws" in app.views

        for view_id in ("ia", "traditional", "settings"):
            app.show_view(view_id)
            root.update()
            assert app.current_view == view_id
            assert view_id in app.views

        traditional = app.views["traditional"]
        deadline = time.monotonic() + 10.0
        while traditional._busy and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        assert not traditional._busy
        assert traditional.conversion is not None
        assert traditional.conversion.validated

        scientific = app.views["screws"]
        ia_workspace = app.views["ia"]
        scientific_identity = id(scientific)
        assert len(scientific.ik_figure.axes) == 2
        assert scientific.ik_error_axis is scientific.ik_axis
        assert scientific.ik_manip_axis is not scientific.ik_error_axis
        assert scientific.ik_canvas.get_tk_widget().master is scientific.ik_charts_tab
        assert "Gráficos IK" in scientific.result_tabs.tabs() or any(
            scientific.result_tabs.tab(tab_id, "text") == "Gráficos IK"
            for tab_id in scientific.result_tabs.tabs()
        )
        app.app_state.set_robot("SCARA")
        root.update()

        assert id(app.views["screws"]) == scientific_identity
        assert scientific.robot.id == "SCARA"
        assert len(scientific.joint_entries) == 4
        assert ia_workspace.robot.id == "SCARA"
        assert len(ia_workspace.target_vars) == 3
        assert traditional.robot.id == "SCARA"
        assert len(traditional.parameter_rows) == 4

        deadline = time.monotonic() + 10.0
        while traditional._busy and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        assert traditional.conversion.validated

        app.app_state.set_robot("UR")
        root.update()
        assert ia_workspace.io_contract.input_features == (
            "x",
            "y",
            "z",
            "rz",
            "ry",
            "rx",
        )
        assert len(ia_workspace.target_vars) == 6
        assert ia_workspace.io_contract.output_dim == 4
        assert ia_workspace.io_contract.canonical_dof == 6
    finally:
        root.destroy()
