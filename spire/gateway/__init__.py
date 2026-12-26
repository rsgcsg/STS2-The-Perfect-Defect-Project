"""Build and load the ABI 4 DHR1 gateway and shared-memory reader.

Run `python -m pytest -q tests/test_gateway.py` with C99 and C++17 compilers.
The first call compiles into SPIREAGENT_NATIVE_CACHE or a per-user temporary
directory. Select compilers with CC and CXX. Use a private cache. After
changing compilers or sources, start a new process. A build or ABI failure
raises before serving. No Python inference process is launched here.

The inference owner uses _bridge.Gateway with a new region, explicit
step_budget (0 disables the clock), and a Vocabulary from spire.p1. It owns
the staging memory until shutdown. For each poll_batch result, supply the
requested padded tensors to complete_batch or signal fail_batch. The native
gateway handles wire decoding, batching, scoring and delivery. Only a matched
Delivered CommitAck can admit a training row. A cut needs the next committed
prediction. Before destroy, stop new requests and check drain_and_stop.

For concurrent learning use the core/shm_reader.hpp API. Its sole advancing
reader releases consumed chunks after all consumers have finished. The
_bridge.ShmRegionReader mapping is for inspection and tests. It does not pin
rows against reuse. See core/abi.h for the shared layouts and core/c_api.h
for the gateway calls. The C99 decoder retains the scan and dense projection
used by p1v3_compact.cpp. Offline page writers and split decoding are omitted.
"""
from .build import build_native_library, load_native_library, native_last_error, native_library_path

__all__ = [
    "build_native_library",
    "load_native_library",
    "native_last_error",
    "native_library_path",
]
