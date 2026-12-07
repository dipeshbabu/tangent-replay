from importlib import import_module

import pytest


@pytest.mark.parametrize("suffix", ["", ".routed_types", ".routing.attention", ".pythia_compiler_v1"])
def test_legacy_import_resolves_to_canonical_module(suffix):
    legacy = import_module("routing_aware_atos" + suffix)
    canonical = import_module("tangent_replay" + suffix)
    assert legacy is canonical
    assert canonical.__spec__.name == "tangent_replay" + suffix
