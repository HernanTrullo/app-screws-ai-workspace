import numpy as np
from matplotlib.figure import Figure

from gui.components.scientificWorkspace import ScientificWorkspace


def test_nearly_equal_manipulability_is_presented_as_delta():
    values = np.array(
        [
            9.052456466e-3,
            9.052456466e-3 + 1e-14,
            9.052456466e-3 - 2e-14,
        ]
    )

    plotted, ylabel, title = ScientificWorkspace._format_manipulability_series(values)

    assert ylabel == "Δw"
    assert "w₀=" in title
    assert np.max(np.abs(plotted)) < 3e-14


def test_widely_spread_manipulability_keeps_absolute_values():
    values = np.array([0.01, 0.02, 0.03])

    plotted, ylabel, title = ScientificWorkspace._format_manipulability_series(values)

    np.testing.assert_allclose(plotted, values)
    assert ylabel == "w"
    assert title == "Manipulabilidad"


def test_chart_text_wrap_adapts_to_available_width():
    text = "Manipulabilidad y comparación entre soluciones de cinemática inversa"

    narrow = ScientificWorkspace._wrap_chart_text(text, 220)
    wide = ScientificWorkspace._wrap_chart_text(text, 900)

    assert "\n" in narrow
    assert wide.count("\n") < narrow.count("\n")


def test_ik_chart_width_never_uses_less_than_safe_layout_width():
    workspace = object.__new__(ScientificWorkspace)

    class Widget:
        @staticmethod
        def winfo_width():
            return 120

    class Canvas:
        @staticmethod
        def get_tk_widget():
            return Widget()

    workspace.ik_canvas = Canvas()

    assert workspace._ik_chart_width() == 420


def test_chart_title_uses_standard_axis_title():
    workspace = object.__new__(ScientificWorkspace)
    figure = Figure()
    axis = figure.add_subplot(111)

    axis._responsive_title = "Error posicional"
    workspace._wrap_axis_text(axis, 500)

    assert axis.get_title(loc="left") == "Error posicional"
    assert axis._responsive_title_artist is None


def test_scientific_ticks_do_not_need_a_floating_multiplier():
    formatter = ScientificWorkspace._format_scientific_tick

    assert formatter(0.0) == "0"
    assert formatter(1e-13) == "1.0e-13"
    assert formatter(-2.5e-8) == "-2.5e-08"
    assert formatter(0.009052456466) == "0.00905246"
