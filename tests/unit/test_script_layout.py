import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_manual_scripts_are_valid_and_do_not_import_legacy_snapshot():
    script_paths = (
        PROJECT_ROOT / "scripts" / "analysis" / "analyze_manipulability.py",
        PROJECT_ROOT / "scripts" / "diagnostics" / "debug_endo_manipulability.py",
    )

    for script_path in script_paths:
        source = script_path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(script_path))
        assert "Screws_ik_version_final" not in source
        assert "from toolbox" not in source
