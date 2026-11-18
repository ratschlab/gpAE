"""Test-session setup for hosts that cannot pin memory.

On a host without an accelerator, such as GitHub's CPU-only runners, torch cannot page-lock host
memory and `Tensor.pin_memory()` raises. gpAE's data loader pins by default
(GPAE_PIN_HOST_MEMORY=1), which suits the GPU machines it trains on. Pinning changes how memory is
allocated, never a value (tests/test_loader_pin_flag.py). On such a host the session therefore runs
with GPAE_PIN_HOST_MEMORY=0, set here before gpae.utils.loaders is first imported and inherited by
every trainer a test launches, and the tests about pinning (marked `pins_host_memory`) are skipped.
On a host that can pin (CUDA, or MPS on a Mac) nothing changes.
"""
import os

import pytest

from _tiny import host_can_pin_memory

HOST_CAN_PIN = host_can_pin_memory()
if not HOST_CAN_PIN:
    os.environ["GPAE_PIN_HOST_MEMORY"] = "0"


def pytest_configure(config):
    config.addinivalue_line("markers", "pins_host_memory: needs a host that can pin memory (a CUDA or MPS device)")


def pytest_collection_modifyitems(config, items):
    if HOST_CAN_PIN:
        return
    skip = pytest.mark.skip(reason="this host cannot pin memory (no CUDA or MPS device); loaders run unpinned")
    for item in items:
        if "pins_host_memory" in item.keywords:
            item.add_marker(skip)
