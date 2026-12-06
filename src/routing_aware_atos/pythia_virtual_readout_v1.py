"""Optional read-only VMM shadow head; no CUDA or Torch imports at module load.

Only requested logits are preserved. Private pages retain the complete original
page, including neighboring rows; all other virtual pages alias one zero page.
This is not a full-vocabulary/argmax replacement or a performance claim.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from importlib import import_module, metadata
import operator
import time
import weakref


def positive_integer(value, name):
    if isinstance(value, bool):
        raise ValueError(name + " must be a positive integer.")
    value = operator.index(value)
    if value <= 0:
        raise ValueError(name + " must be a positive integer.")
    return value


@dataclass(frozen=True)
class PagePlan:
    vocabulary: int
    width: int
    labels: tuple
    granularity: int
    logical_bytes: int
    virtual_bytes: int
    live_pages: tuple
    dead_pages: tuple
    private_copies: tuple
    physical_bytes: int


def padded_placement(labels, output_width, vocabulary=50304):
    """CPU-only placement for the three prospectively declared dense controls."""
    vocabulary = positive_integer(vocabulary, "Vocabulary")
    output_width = positive_integer(output_width, "Padded output width")
    if output_width not in (128, 1024, 4096):
        raise ValueError("The padded controls use only widths 128, 1024 and 4096.")
    labels = tuple(labels)
    if len(labels) != 2 or any(type(label) is not int or not 0 <= label < vocabulary for label in labels) or labels[0] == labels[1]:
        raise ValueError("Exactly two distinct integer vocabulary labels are required.")
    slots = tuple(label % output_width for label in labels)
    supported = slots[0] != slots[1]
    return {"output_width": output_width, "original_labels": labels, "wanted_slots": slots,
            "supported": supported, "policy": "Original label index modulo padded width; zeros in other rows",
            "unsupported_reason": None if supported else "wanted_slots_collide",
            "projection_calls_if_unsupported": 0}


def plan_pages(vocabulary, width, labels, granularity, *, maximum_virtual_bytes=512 * 1024**2,
               maximum_physical_bytes=16 * 1024**2):
    vocabulary, width = positive_integer(vocabulary, "Vocabulary"), positive_integer(width, "Width")
    granularity = positive_integer(granularity, "Granularity")
    if granularity % 4:
        raise ValueError("FP32 page granularity must be divisible by four.")
    labels = tuple(labels)
    if len(labels) != 2 or any(type(label) is not int or not 0 <= label < vocabulary for label in labels) or labels[0] == labels[1]:
        raise ValueError("Exactly two distinct integer vocabulary labels are required.")
    logical = vocabulary * width * 4
    pages = (logical + granularity - 1) // granularity
    if pages > 8192:
        raise MemoryError("The bounded prototype permits at most 8192 page mappings.")
    live = set()
    for label in labels:
        start, stop = label * width * 4, (label + 1) * width * 4
        live.update(range(start // granularity, (stop - 1) // granularity + 1))
    live = tuple(sorted(live))
    dead = tuple(page for page in range(pages) if page not in live)
    physical = (len(live) + bool(dead)) * granularity
    virtual = pages * granularity
    if virtual > positive_integer(maximum_virtual_bytes, "Virtual bound") or physical > positive_integer(maximum_physical_bytes, "Physical bound"):
        raise MemoryError("The VMM shadow exceeds its declared virtual or physical byte bound.")
    copies = tuple((page, page * granularity, min(granularity, logical - page * granularity)) for page in live)
    return PagePlan(vocabulary, width, labels, granularity, logical, virtual, live, dead, copies, physical)


class DriverError(RuntimeError):
    pass


class CleanupError(RuntimeError):
    def __init__(self, errors):
        self.errors = errors
        super().__init__("VMM cleanup is incomplete: " + repr(errors))


class SetupError(RuntimeError):
    def __init__(self, owner, original, cleanup):
        self.owner, self.original, self.cleanup = owner, original, cleanup
        super().__init__(f"VMM setup failed: {type(original).__name__}: {original}; cleanup={cleanup!r}")


def vmm_attribute(api):
    """Resolve official old/new spellings and verify the stable ABI number.

    This is pure Python enum inspection; it must run before any driver call.
    Reject disagreement rather than guessing which exported alias is correct.
    """
    names = ("CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED",
             "CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED")
    exported = [(name, getattr(api.CUdevice_attribute, name)) for name in names
                if hasattr(api.CUdevice_attribute, name)]
    if not exported or any(int(value) != 102 for _, value in exported):
        raise RuntimeError("The official CUDA binding must export a supported VMM attribute spelling with ABI value 102.")
    return exported[0]


class OfficialCudaDriver:
    """Deferred official cuda-python 12.4 bindings; requires an existing context.

    No handwritten CUDA structure layouts, context creation or primary-context
    retention. Instantiation is a real driver operation and belongs only in the
    coordinated, isolated GPU worker after its queue is available.
    """
    def __init__(self, device=0):
        version = metadata.version("cuda-python")
        if not version.startswith("12.4."):
            raise RuntimeError("The source-qualified optional dependency is cuda-python 12.4.x.")
        self.api = import_module("cuda.cuda")
        self.device = operator.index(device)
        self.vmm_attribute_name, attribute = vmm_attribute(self.api)
        context = self.call("cuCtxGetCurrent")
        if not int(context):
            raise RuntimeError("Use an existing caller-owned CUDA context; this backend creates none.")
        if int(self.call("cuCtxGetDevice")) != self.device:
            raise RuntimeError("The caller's active CUDA context belongs to another device.")
        supported = self.call("cuDeviceGetAttribute", attribute, self.device)
        if not supported:
            raise RuntimeError("CUDA VMM is unsupported on this device.")
        self.identity = {"binding": "cuda.cuda", "version": version, "context_created": False,
                         "context_retained": False, "device": self.device,
                         "vmm_attribute_name": self.vmm_attribute_name, "vmm_attribute_value": int(attribute)}

    def call(self, name, *args):
        result = getattr(self.api, name)(*args)
        if result[0] != self.api.CUresult.CUDA_SUCCESS:
            raise DriverError(f"{name} returned {result[0]!s}")
        return result[1] if len(result) == 2 else result[1:]

    def properties(self):
        value = self.api.CUmemAllocationProp()
        value.type = self.api.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        value.location.type = self.api.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        value.location.id = self.device
        value.requestedHandleTypes = self.api.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_NONE
        return value

    def granularity(self):
        return int(self.call("cuMemGetAllocationGranularity", self.properties(), self.api.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM))

    def reserve(self, size, alignment):
        return int(self.call("cuMemAddressReserve", size, alignment, 0, 0))

    def create(self, size):
        return self.call("cuMemCreate", size, self.properties(), 0)

    def map(self, address, size, handle):
        self.call("cuMemMap", address, size, 0, handle, 0)

    def access(self, address, size, readonly):
        value = self.api.CUmemAccessDesc()
        value.location.type = self.api.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        value.location.id = self.device
        value.flags = (self.api.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ if readonly else
                       self.api.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE)
        self.call("cuMemSetAccess", address, size, [value], 1)

    def zero(self, address, size):
        self.call("cuMemsetD8", address, 0, size)

    def copy(self, destination, source, size):
        self.call("cuMemcpyDtoD", destination, source, size)

    def synchronize(self):
        self.call("cuCtxSynchronize")

    def unmap(self, address, size):
        self.call("cuMemUnmap", address, size)

    def release(self, handle):
        self.call("cuMemRelease", handle)

    def free_reservation(self, address, size):
        self.call("cuMemAddressFree", address, size)


class _ArrayLease:
    def __init__(self, owner):
        self.owner = owner
        owner._views += 1
        weakref.finalize(self, owner._release_view)

    @property
    def __cuda_array_interface__(self):
        owner = self.owner
        if not owner.ready or owner.closed:
            raise RuntimeError("The VMM head is unavailable.")
        # Torch 2.6 rejects the protocol's read-only flag. Hardware VMM access
        # remains READONLY; this restricted bridge is for F.linear inputs only.
        return {"shape": (owner.plan.vocabulary, owner.plan.width),
                "strides": (owner.plan.width * 4, 4), "typestr": "<f4",
                "data": (owner.base, False), "version": 3}


class ShadowHead:
    """Own an isolated read-only shadow mapping while the original stays intact.

    Every captured graph reading this mapping must be registered with own_graph
    and reset using release_graph before close. Live tensor-storage leases also
    prevent close. Synchronization precedes all unmaps. No destructor performs
    driver cleanup: explicit close and its ledger are the lifetime contract.
    """
    def __init__(self, driver, original_pointer, vocabulary, width, labels, *, original_owner=None,
                 maximum_virtual_bytes=512 * 1024**2, maximum_physical_bytes=16 * 1024**2):
        self.driver, self.original_owner = driver, original_owner
        self.base, self.plan, self.ready, self.closed = None, None, False, False
        self.handles, self.mappings, self.trace, self._graphs = [], [], [], {}
        self._views = 0
        self.original_pointer = positive_integer(original_pointer, "Original device pointer")
        # Validate scalar inputs before the driver query, without materializing
        # a hypothetical tiny-page map for the complete vocabulary.
        vocabulary, width = positive_integer(vocabulary, "Vocabulary"), positive_integer(width, "Width")
        labels = tuple(labels)
        if len(labels) != 2 or any(type(label) is not int or not 0 <= label < vocabulary for label in labels) or labels[0] == labels[1]:
            raise ValueError("Exactly two distinct integer vocabulary labels are required.")
        started = time.perf_counter()
        try:
            granularity = self._op("granularity")
            self.plan = plan_pages(vocabulary, width, labels, granularity,
                                   maximum_virtual_bytes=maximum_virtual_bytes,
                                   maximum_physical_bytes=maximum_physical_bytes)
            self.base = self._op("reserve", self.plan.virtual_bytes, granularity)
            if self.plan.dead_pages:
                zero = self._allocate("zero")
                first = self.plan.dead_pages[0]
                self._map(first, zero)
                self._op("access", self.base + first * granularity, granularity, False)
                self._op("zero", self.base + first * granularity, granularity)
                self._op("synchronize")  # Complete initialization before alias reads.
                for page in self.plan.dead_pages[1:]:
                    self._map(page, zero)
            for page, offset, count in self.plan.private_copies:
                handle = self._allocate("private_" + str(page))
                self._map(page, handle)
                address = self.base + offset
                self._op("access", address, granularity, False)
                if count < granularity:
                    self._op("zero", address, granularity)
                self._op("copy", address, self.original_pointer + offset, count)
            self._op("synchronize")
            self._op("access", self.base, self.plan.virtual_bytes, True)
            self.ready = True
        except BaseException as error:
            cleanup = None
            try:
                self.close()
            except BaseException as closing:
                cleanup = repr(closing)
            raise SetupError(self, error, cleanup) from error
        finally:
            self.setup_seconds = time.perf_counter() - started

    def _op(self, name, *args):
        started, passed = time.perf_counter(), False
        try:
            result = getattr(self.driver, name)(*args)
            passed = True
            return result
        finally:
            self.trace.append({"operation": name, "arguments": [int(value) for value in args],
                               "passed": passed, "seconds": time.perf_counter() - started})

    def _allocate(self, role):
        handle = self._op("create", self.plan.granularity)
        self.handles.append({"handle": handle, "role": role, "released": False})
        return handle

    def _map(self, page, handle):
        address = self.base + page * self.plan.granularity
        self._op("map", address, self.plan.granularity, handle)
        self.mappings.append({"page": page, "address": address, "handle": handle, "unmapped": False})

    def borrow_array_interface(self):
        if not self.ready or self.closed:
            raise RuntimeError("Cannot borrow an unavailable VMM head.")
        return _ArrayLease(self)

    def _release_view(self):
        self._views -= 1

    def torch_weight(self):
        """Deferred, zero-copy input view; do not mutate or expose as model state."""
        import torch

        lease = self.borrow_array_interface()
        tensor = torch.as_tensor(lease, device="cuda:" + str(self.driver.device))
        if tensor.data_ptr() != self.base or tuple(tensor.shape) != (self.plan.vocabulary, self.plan.width) or tensor.stride() != (self.plan.width, 1):
            raise RuntimeError("The external shadow view did not preserve pointer, shape and strides.")
        return tensor

    def own_graph(self, graph):
        if not self.ready or self.closed or id(graph) in self._graphs:
            raise RuntimeError("A live, previously unregistered graph is required.")
        self._graphs[id(graph)] = graph
        return id(graph)

    def release_graph(self, token):
        graph = self._graphs[token]
        self._op("synchronize")
        graph.reset()
        del self._graphs[token]

    def close(self):
        if self.closed:
            return self.ledger()
        if self._views or self._graphs:
            raise RuntimeError("Release every tensor-storage lease and reset every owned graph before unmapping.")
        self.ready = False  # A partial cleanup must never admit a fresh view.
        started = time.perf_counter()
        self._op("synchronize")  # Failure leaves every resource available for retry.
        errors = []
        for entry in reversed(self.mappings):
            if not entry["unmapped"]:
                try:
                    self._op("unmap", entry["address"], self.plan.granularity)
                    entry["unmapped"] = True
                except Exception as error:
                    errors.append(repr(error))
        for entry in reversed(self.handles):
            still_mapped = any(row["handle"] == entry["handle"] and not row["unmapped"] for row in self.mappings)
            if not entry["released"] and not still_mapped:
                try:
                    self._op("release", entry["handle"])
                    entry["released"] = True
                except Exception as error:
                    errors.append(repr(error))
        if self.base is not None and not any(not row["unmapped"] for row in self.mappings):
            try:
                self._op("free_reservation", self.base, self.plan.virtual_bytes)
                self.base = None
            except Exception as error:
                errors.append(repr(error))
        self.closed = self.base is None and all(row["released"] for row in self.handles)
        self.ready = self.ready and not self.closed
        self.cleanup_seconds = time.perf_counter() - started
        if errors:
            raise CleanupError(errors)
        return self.ledger()

    def ledger(self):
        return {"plan": asdict(self.plan) if self.plan else None, "base": self.base,
                "handles": [{**row, "handle": int(row["handle"])} for row in self.handles],
                "mappings": [{**row, "handle": int(row["handle"])} for row in self.mappings],
                "closed": self.closed, "ready": self.ready, "live_tensor_leases": self._views,
                "owned_graphs": len(self._graphs), "trace": list(self.trace),
                "setup_seconds": getattr(self, "setup_seconds", None),
                "cleanup_seconds": getattr(self, "cleanup_seconds", None),
                "maximum_mapping_pages": 8192,
                "semantics": "Requested logits only; complete copied live pages retain neighboring weights.",
                "access": "Driver READONLY after initialization; Torch input bridge has no immutable-tensor type."}
