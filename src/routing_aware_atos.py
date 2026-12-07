"""Compatibility imports for the former Tangent Replay package name."""

from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.util import find_spec, spec_from_loader
import sys


_LEGACY_NAME = "routing_aware_atos"
_PACKAGE_NAME = "tangent_replay"


class _LegacyImports(MetaPathFinder, Loader):
    """Load legacy submodules as aliases of the canonical modules."""

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(_LEGACY_NAME + "."):
            return None
        current = find_spec(_PACKAGE_NAME + fullname[len(_LEGACY_NAME):])
        if current is None:
            return None
        return spec_from_loader(fullname, self, is_package=current.submodule_search_locations is not None)

    def exec_module(self, module):
        legacy = module.__name__
        sys.modules[legacy] = import_module(_PACKAGE_NAME + legacy[len(_LEGACY_NAME):])


sys.meta_path.insert(0, _LegacyImports())
sys.modules[__name__] = import_module(_PACKAGE_NAME)
