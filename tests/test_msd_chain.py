"""Regression tests for msd_chain/ experiment scripts."""

from pathlib import Path

from conftest import CODE_DIR, run_script_and_compare


def test_model_based():
    run_script_and_compare(
        CODE_DIR / 'msd_chain' / 'run_model-based.py',
        Path('msd_chain') / 'model-based',
        rtol=1e-14,
        atol=1e-8,
    )

def test_parametric():
    run_script_and_compare(
        CODE_DIR / 'msd_chain' / 'run_parametric.py',
        Path('msd_chain') / 'parametric',
        rtol=1e-14,
        atol=1e-6,
    )

def test_data_driven():
    run_script_and_compare(
        CODE_DIR / 'msd_chain' / 'run_data-driven.py',
        Path('msd_chain') / 'data-driven',
        rtol=1e-14,
        atol=1e-7,
    )
