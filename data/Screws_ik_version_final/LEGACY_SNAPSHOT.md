# Screws IK Legacy Snapshot

This directory is an archived reference for comparison, regression analysis,
and extraction of validated algorithms. It is not an active package or a
runtime dependency of the canonical robotics API.

## Origin

- Repository: `https://github.com/HernanTrullo/toolbox_screws_theory.git`
- Branch at archival time: `main`
- Base commit: `587e71acef0a77803fb0359181d45e6aa2f16696`
- Base commit message: `pruebas con jacobiano`
- Archived on: `2026-06-12`

The working tree contained local modifications and generated scientific
results when it was archived. Those current files were preserved as the
snapshot content. The original nested Git metadata was moved to the ignored
sibling directory:

`data/Screws_ik_version_final.git-backup`

That local backup is intentionally not part of the parent repository.

## Usage Rules

- Do not import this directory from production or canonical code.
- Port reusable logic into `core.toolbox.ScrewsTheory.scr` with tests.
- Use the scripts and result files only as historical or regression evidence.
- Keep new generated caches and Python bytecode out of version control.
