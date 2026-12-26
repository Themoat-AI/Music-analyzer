"""Parallel workers sharing one numba cache can corrupt it and segfault, so split it."""
import os
import tempfile

os.environ["NUMBA_CACHE_DIR"] = os.path.join(
    tempfile.gettempdir(), f"practice-coach-numba-{os.getuid()}-{os.getenv('PYTEST_XDIST_WORKER', 'main')}")
