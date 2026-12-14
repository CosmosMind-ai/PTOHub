# Copyright 2026 CosmosMind
# SPDX-License-Identifier: Apache-2.0
"""Component registry: loads components/INDEX.json and exposes mountable metadata."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
HUB = os.path.dirname(HERE)
COMPONENTS = os.path.join(HUB, "components")
INDEX = os.path.join(COMPONENTS, "INDEX.json")


class Component:
    def __init__(self, entry):
        self.name = entry["name"]
        self.subsystem = entry["subsystem"]
        self.repo = entry["repo"]  # which base tree the patch applies to
        self.mount_class = entry["mount_class"]  # standalone | on_stack
        self.patch = os.path.join(HUB, entry["patch"])
        self.stack_member = entry.get("stack_member", False)
        self.e2e_evidence = entry.get("e2e_evidence")
        self.config_env = entry.get("config_env") or {}
        self.speedup = entry.get("speedup_vs_cann")
        self.has_bench = entry.get("has_bench", False)


class Kernel:
    def __init__(self, entry):
        self.name = entry["name"]
        self.subsystem = entry["subsystem"]
        self.route = entry.get("route")
        self.path = os.path.join(HUB, entry["path"])
        self.speedup = entry.get("speedup_vs_cann")
        self.maxdiff = entry.get("maxdiff")
        self.machine = entry.get("machine")


def scan(subsys=None, stack_only=False):
    data = json.load(open(INDEX))
    out = []
    for e in data["components"]:
        if subsys and e["subsystem"] != subsys:
            continue
        c = Component(e)
        if stack_only and not c.stack_member:
            continue
        out.append(c)
    return out


def scan_kernels(subsys=None):
    data = json.load(open(INDEX))
    out = []
    for e in data.get("kernels", []):
        if subsys and e["subsystem"] != subsys:
            continue
        out.append(Kernel(e))
    return out


def pins():
    return json.load(open(INDEX))["pins"]
