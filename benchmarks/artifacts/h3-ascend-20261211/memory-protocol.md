# Independent NPU allocator measurement

Memory is collected in separate service processes after the formal latency
comparison. The memory runs do not contribute any latency number to the PR.
They use the same source commits, dependencies, checkpoint, input, seed,
precision, topology, 50 steps, output shape and configuration matrix.

Each service executes two complete warmups and one profiled request. The
extension synchronizes and resets the NPU allocator peak counters before every
request on every rank, then synchronizes and records the counters after the
worker execution returns. The reported row uses request index 2 and takes the
maximum across eight ranks. Raw per-rank values for all three requests are
retained. The allocator cache is not emptied between requests.

The metrics are `torch.npu.max_memory_allocated()` and
`torch.npu.max_memory_reserved()`, in bytes. GiB values divide by 2^30. These
measure the PyTorch NPU allocator; they do not represent all driver, firmware,
communication-runtime or other process memory. The measurement spans the worker
request, including diffusion and decoding, but excludes CPU MP4 encoding and
HTTP transfer. Resetting counters and synchronizing is instrumentation, which
is why these runs are separate from the latency measurements.

## Reproduction

Use the same service arguments and environment in
[`effective-config.json`](protocol/effective-config.json), replacing
`--worker-extension-cls h3_deterministic.DeterministicWorker` with
`--worker-extension-cls h3_memory_probe.MemoryWorker`. Put the protocol directory
on `PYTHONPATH` so both extension modules can be imported, and set:

```bash
export H3_MEMORY_ARM=memory-base-01
export H3_MEMORY_SOURCE_COMMIT=b2c19c8e2260868f64244d19975cbbb4c7d9c624
export H3_MEMORY_OUTPUT=/absolute/path/to/new/memory-records
mkdir -p "$H3_MEMORY_OUTPUT"
```

The worker writes one JSON file per request and rank. Use a new output directory
and a fresh server for every arm. Keep the layout flag identical across ranks.

With the selected source, pinned dependency packages and protocol directory on
`PYTHONPATH`, launch from this evidence directory as follows. The model and cache
mounts must match `effective-config.json`; choose a new output directory for the
values above and set the source SHA for the selected arm.

```bash
export VLLM_OMNI_NPU_FUSED_H3_LAYOUT=0
export DLO_RESIDENT_LAYERS=0
export ASCEND_CUSTOM_OPP_PATH="$(python -c 'import mindiesd, os; print(os.environ["ASCEND_CUSTOM_OPP_PATH"])' | tail -n 1)"
python - <<'PY'
import json, os, sys
from pathlib import Path
config = json.loads(Path('protocol/effective-config.json').read_text())
environment = dict(os.environ)
environment.update(config['environment'])
arguments = config['serve_args']
arguments[arguments.index('--worker-extension-cls') + 1] = 'h3_memory_probe.MemoryWorker'
os.execve(sys.executable, [sys.executable, '-m', 'vllm_omni.entrypoints.cli.main',
    *arguments, '--dlo-chunk-size-mb', '64', '--dlo-resident-layers',
    os.environ['DLO_RESIDENT_LAYERS'], '--host', '127.0.0.1', '--port', '8000'], environment)
PY
```

| Arm | Source | Layout gate | Resident layers |
| --- | --- | --- | ---: |
| `memory-base-01` | Baseline | 0 | 0 |
| `memory-off-01` | Candidate | 0 | 0 |
| `memory-layout-01` | Candidate | 1 | 0 |
| `memory-resident16-01` | Candidate | 1 | 16 |

Submit the same request using the generic benchmark client with `--warmup 2`
and `--repeat 1`, passing the latency baseline's `signature.json` as `--oracle`.
Its elapsed times are instrumented diagnostics, not performance results.
The run records bind each response to the memory-probe SHA-256, checkpoint
manifest SHA-256, source manifest, request index, rank and wall-clock interval.

The probe source is retained in
[`h3_memory_probe.py`](protocol/h3_memory_probe.py).
The exact offline binding checks are retained in
[`export_memory.py`](protocol/export_memory.py); its paths refer to the original
capture tree. From a second terminal, the equivalent public client invocation is:

```bash
python /path/to/omni/benchmarks/diffusion/benchmark_video_response.py \
  --base-url http://127.0.0.1:8000 \
  --request-file protocol/request.json --reference protocol/teapot.png \
  --output-dir /absolute/path/to/new/responses \
  --oracle base-03/signature.json --warmup 2 --repeat 1
```
