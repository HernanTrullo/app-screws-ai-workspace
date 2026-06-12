def test_redesigned_gui_modules_import_without_starting_tk():
    from gui.app import App, SettingsWorkspace
    from gui.components.iaWorkspace import IAWorkspace
    from gui.components.scientificWorkspace import ScientificWorkspace
    from gui.components.traditionalWorkspace import TraditionalWorkspace

    assert App is not None
    assert SettingsWorkspace is not None
    assert IAWorkspace is not None
    assert ScientificWorkspace is not None
    assert TraditionalWorkspace is not None
