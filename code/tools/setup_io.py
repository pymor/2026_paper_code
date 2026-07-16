"""
Shared I/O setup utilities for experiment scripts.

Provides setup_io() for configuring logging and output directories,
along with helper functions for metadata-aware file writing.
"""

import os
from pathlib import Path
import sys

from pymor.core.logger import set_log_levels

from .metadata import get_metadata


class Tee(object):
    """Duplicate stdout writes to both console and file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def setup_io(tag, output_path=None):
    """
    Set up logging and output directory for experiment scripts.

    Parameters
    ----------
    tag : str
        Subdirectory name under <output_path>/ for output files.
    output_path : Path
        Base directory to use.

    Returns
    -------
    tuple
        (BASE_PATH, METADATA) where BASE_PATH is the output directory Path
        and METADATA is the metadata string for file headers.
    """
    set_log_levels({'pymor.algorithms.gram_schmidt': 'WARN',
                    'pymor.algorithms.pod': 'WARN',
                    'pymor.algorithms.svd_va': 'WARN'})
    OUTPUT_DIR =os.environ.get('OUTPUT_DIR', None)

    if OUTPUT_DIR:
        output_path = Path(OUTPUT_DIR)
    elif not output_path:
        output_path = Path(__file__).parent.parent.parent / 'output'
    if not isinstance(output_path, Path):
        output_path = Path(output_path)
    BASE_PATH = output_path / tag
    BASE_PATH.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(sys.stdout, open(BASE_PATH / 'stdout.txt', 'w'))

    _metadata = get_metadata()

    return BASE_PATH, _metadata


def format_mu(mu):
    """Format mu parameter for display."""
    return f'{mu["mu"].item():.5f}'


def savetxt_with_metadata(filename, data, metadata_str, *args, **kwargs):
    """
    Save numpy array to file with metadata header.

    Parameters
    ----------
    filename : Path or str
        Output file path.
    data : array_like
        Data to save.
    metadata_str : str
        Metadata header string (from get_metadata() or setup_io()).
    *args, **kwargs
        Passed to numpy.savetxt().
    """
    import numpy as np

    with open(filename, 'w') as f:
        f.write(metadata_str)
        np.savetxt(f, data, *args, **kwargs)
