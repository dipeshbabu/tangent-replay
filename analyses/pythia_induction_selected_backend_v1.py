"""Selected-only capacity admission around the immutable discovery adapter.

The original constructor code object runs in a private namespace whose sole
change is admission of capacity1. Search/DEV choices remain64/256/1024. All
backend preparation, execution, full-vector access and cleanup are inherited.
"""
from __future__ import annotations

from analyses.pythia_induction_backends_v1 import OwnedExecutor as DiscoveryExecutor
from analyses.pythia_induction_delegated_budget_v1 import clone_with_globals


class OwnedExecutor(DiscoveryExecutor):
    def __init__(self, model, record, method, initial_masks, chunk):
        if chunk == 1:
            constructor = clone_with_globals(DiscoveryExecutor.__init__, {"CHUNKS": (1, 64, 256, 1024)})
            constructor(self, model, record, method, initial_masks, chunk)
            self._metadata["selected_only_capacity_admission"] = {
                "capacity": 1, "search_choice_eligible": False,
                "injection": "Private constructor CHUNKS guard only; same code object and native backend setup/cleanup",
                "discovery_adapter_globals_mutated": False}
        else:
            super().__init__(model, record, method, initial_masks, chunk)
