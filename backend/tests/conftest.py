import sys
import os
import pytest

# Ensure backend/ is on the Python path so imports work
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── Async support ──────────────────────────────────────────────────────────────
pytest_plugins = ["pytest_asyncio"]


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: mark test as slow (skip with -m 'not slow')")
    config.addinivalue_line("markers", "gpu: mark test as requiring GPU")
    config.addinivalue_line("markers", "integration: mark test as integration test")


@pytest.fixture(scope="session")
def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def sample_bgr_image():
    """224×224 BGR uint8 test image (session-scoped for performance)."""
    import numpy as np
    rng = np.random.default_rng(0)
    return (rng.random((224, 224, 3)) * 255).astype(np.uint8)
