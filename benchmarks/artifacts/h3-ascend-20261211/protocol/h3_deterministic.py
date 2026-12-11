"""Enable deterministic execution before the first operator in every H3 worker."""
import json
import os
import torch


class DeterministicWorker:
    def __init__(self, *args, **kwargs):
        if os.environ.get('HCCL_DETERMINISTIC') != 'true':
            raise RuntimeError('Strict H3 baseline requires HCCL_DETERMINISTIC=true')
        torch.use_deterministic_algorithms(True, warn_only=False)
        print('H3_DETERMINISTIC_WORKER ' + json.dumps({
            'pid': os.getpid(), 'rank': kwargs.get('rank'),
            'torch_deterministic': torch.are_deterministic_algorithms_enabled(),
            'warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
            'hccl_deterministic': os.environ['HCCL_DETERMINISTIC'],
        }), flush=True)
        super().__init__(*args, **kwargs)
