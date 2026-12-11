"""Collect per-request allocator peaks separately from latency measurements."""
import json
import os
from pathlib import Path
import time

import torch

from h3_deterministic import DeterministicWorker


def measure(worker, method, args, kwargs):
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    started = time.time()
    before = {
        'allocated_bytes': torch.npu.memory_allocated(),
        'reserved_bytes': torch.npu.memory_reserved(),
    }
    output = method(*args, **kwargs)
    torch.npu.synchronize()
    record = {
        'source_commit': os.environ['H3_MEMORY_SOURCE_COMMIT'],
        'arm': os.environ['H3_MEMORY_ARM'],
        'rank': worker._memory_probe_rank,
        'device': torch.npu.current_device(),
        'request_index': worker._memory_probe_index,
        'phase': 'warmup' if worker._memory_probe_index < 2 else 'memory_measurement',
        'method': method.__name__,
        'start_epoch': started,
        'end_epoch': time.time(),
        'before': before,
        'peak_allocated_bytes': torch.npu.max_memory_allocated(),
        'peak_reserved_bytes': torch.npu.max_memory_reserved(),
        'after_allocated_bytes': torch.npu.memory_allocated(),
        'after_reserved_bytes': torch.npu.memory_reserved(),
    }
    directory = Path(os.environ['H3_MEMORY_OUTPUT'])
    path = directory / f"request-{worker._memory_probe_index}-rank-{worker._memory_probe_rank}.json"
    with path.open('x') as stream:
        json.dump(record, stream, indent=2)
    print('H3_MEMORY_PROBE ' + json.dumps(record), flush=True)
    worker._memory_probe_index += 1
    return output


class MemoryWorker(DeterministicWorker):
    def __init__(self, *args, **kwargs):
        self._memory_probe_rank = kwargs['rank']
        self._memory_probe_index = 0
        super().__init__(*args, **kwargs)

    def execute_model(self, *args, **kwargs):
        return measure(self, super().execute_model, args, kwargs)

    def execute_model_batch(self, *args, **kwargs):
        return measure(self, super().execute_model_batch, args, kwargs)
