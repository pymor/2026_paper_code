"""
Metadata generation for reproducible scientific computations.

Generates header comments containing hardware and git information
to be prepended to output .dat files.
"""

import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _get_cpu_info() -> str:
    """Extract CPU model name from /proc/cpuinfo."""
    try:
        with open('/proc/cpuinfo', 'r') as f:
            for line in f:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except (FileNotFoundError, IOError):
        pass
    return 'Unknown'


def _get_memory_info() -> str:
    """Extract total system memory from /proc/meminfo."""
    try:
        with open('/proc/meminfo', 'r') as f:
            for line in f:
                if line.startswith('MemTotal'):
                    mem_kb = int(line.split()[1])
                    mem_gb = mem_kb // (1024 * 1024)
                    return f'{mem_gb} GB'
    except (FileNotFoundError, IOError, ValueError):
        pass
    return 'Unknown'


def _get_git_info() -> tuple[str, str]:
    """Get git SHA and dirty status from repository."""
    try:
        repo_root = Path(__file__).parent.parent
        result = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5
        )
        sha = result.stdout.strip()[:8] if result.returncode == 0 else 'unknown'

        result = subprocess.run(
            ['git', 'status', '--porcelain'],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5
        )
        dirty = 'dirty' if result.stdout.strip() else 'clean'

        return sha, dirty
    except (subprocess.SubprocessError, FileNotFoundError):
        return 'unknown', 'unknown'


def get_metadata() -> str:
    """
    Generate metadata header block for output files.

    Returns
    -------
    str
        Multi-line metadata string with '#' comment prefixes, ready to prepend
        to .dat files. Includes timestamp, git SHA, and hardware info.
    """
    timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    git_sha, git_dirty = _get_git_info()
    machine = f'{platform.node()} ({platform.machine()})'

    lines = [
        f'# Generated: {timestamp}',
        f'# Git: {git_sha} ({git_dirty})',
        f'# CPU: {_get_cpu_info()}',
        f'# Memory: {_get_memory_info()}',
        f'# Machine: {machine}',
    ]

    return '\n'.join(lines) + '\n'
