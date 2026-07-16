"""Regression tests for navier_stokes/ experiment scripts."""

from pathlib import Path

from conftest import CODE_DIR, run_script_and_compare


def test_compute_solutions():
    run_script_and_compare(
        CODE_DIR / 'navier_stokes' / 'run_compute_solutions.py',
        Path('navier_stokes') / 'solutions',
        rtol=1e-14,
        atol=1e-12,
    )

def test_pod_deim():
    run_script_and_compare(
        CODE_DIR / 'navier_stokes' / 'run_pod_deim.py',
        Path('navier_stokes') / 'pod_deim',
        rtol=1e-14,
        atol=1e-9,
    )

def test_fom_output_ml():
    run_script_and_compare(
        CODE_DIR / 'navier_stokes' / 'run_fom_output_ml.py',
        [Path('navier_stokes') / 'ml' / 'fom_output_ml_nn',
         Path('navier_stokes') / 'ml' / 'fom_output_ml_vkoga'],
         rtol=1e-14,
         atol=1e-14,
    )

def test_fom_pod_state_output_ml():
    run_script_and_compare(
        CODE_DIR / 'navier_stokes' / 'run_fom_pod_state_output_ml.py',
        [Path('navier_stokes') / 'ml' / 'fom_pod_state_output_ml_nn',
         Path('navier_stokes') / 'ml' / 'fom_pod_state_output_ml_vkoga'],
         rtol=1e-14,
         atol=1e-14,
    )

def test_pod_deim_state_output_ml():
    run_script_and_compare(
        CODE_DIR / 'navier_stokes' / 'run_pod_deim_state_output_ml.py',
        [Path('navier_stokes') / 'ml' / 'pod_deim_state_output_ml_nn',
         Path('navier_stokes') / 'ml' / 'pod_deim_state_output_ml_vkoga'],
         rtol=1e-14,
         atol=1e-14,
    )

def test_dmd():
    run_script_and_compare(
        CODE_DIR / 'navier_stokes' / 'run_dmd.py',
        Path('navier_stokes') / 'dmd',
         rtol=1e-14,
         atol=1e-14,
    )
