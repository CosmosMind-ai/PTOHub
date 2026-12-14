# Copyright 2026 CosmosMind
# SPDX-License-Identifier: Apache-2.0
import os

import pytest


def pytest_addoption(parser):
    parser.addoption("--base-tree", action="store", default=os.environ.get("PTOHUB_BASE"),
                     help="directory containing the pinned vllm/ and vllm-ascend/ trees")
    parser.addoption("--kernel", action="store", default=None,
                     help="run the hardware-gated bench for a single named component")


@pytest.fixture(scope="session")
def base_dir(request):
    return request.config.getoption("--base-tree")
