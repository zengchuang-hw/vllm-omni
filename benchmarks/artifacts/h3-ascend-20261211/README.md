# Ascend 910B4 MiniMax-H3 Ref2VA comparison

This evidence accompanies the default-off H3 layout fusion and configurable
AllGather weight-residency change. It is kept on a separate evidence branch so
that generated media does not enter the code PR.

## Revisions and workload

- Upstream baseline: `b2c19c8e2260868f64244d19975cbbb4c7d9c624`.
- Candidate: `e3ee92c7399306a44b6dd53bd6b41eb9812b80dd`.
- Hardware: eight Ascend 910B4 NPUs, 32 GiB each.
- Checkpoint: `MiniMaxAI/MiniMax-H3`, identified by the complete
  [SHA-256 manifest](protocol/checkpoint-manifest.json): 235 regular files,
  288177855574 bytes, and two symlinks. The local copy did not retain a repository
  revision. All files were rehashed after the latency runs and matched the
  pre-existing migration manifest; the model mount is read-only.
- Ref2VA input: the included teapot reference and prompt, seed 2101, requested
  duration 5 s, short edge 768, 16:9, 24 FPS, 50 denoising steps, BF16,
  concurrency one. Actual frame and audio-sample counts are recorded per response.
- SP 8 / TP 1, text encoder TP 8, tiled VAE across eight devices, distributed
  layerwise offload with 64 MiB chunks. No host CPU affinity binding.
- The full software pins and package versions are in
  [runtime-final.json](protocol/runtime-final.json). Ascend custom plugin kernels
  were not compiled; native torch_npu, MindIE-SD and Triton-Ascend provide the
  exercised diffusion operators.

## Protocol

The HTTP client runs in the same container and uses loopback. Each arm starts
a separate service, runs two complete warmup requests, and then
runs three measured requests. The primary metric is the median wall-clock time
from HTTP request submission through receiving all MP4 response bytes. Reference
file reading, local MP4 file writing and decoding are outside that timing window.
The first request is reported separately; service initialization is not included
in the first-request latency. Disk/compiler caches were not cleared between services.

The submitted generic client is
[`benchmark_video_response.py`](../../diffusion/benchmark_video_response.py).
The comparison also counts unequal decoded RGB elements and audio samples
against the baseline oracle. Video/audio metadata must agree. The new baseline
also retains the decoded video/audio hashes of the original
[frozen oracle](protocol/frozen-oracle-metadata.json). These checks do
not assert equality of encoded MP4 container bytes.

All arms enable strict PyTorch and HCCL deterministic execution using the
included [worker extension](protocol/h3_deterministic.py). The process setup,
service arguments and request fields are provided in the protocol directory.
Keep the gate setting identical on every rank in an All-to-All group.
Initialize MindIE's custom operator search path before any process creates an
NPU context, as in the measured environment:

```bash
export ASCEND_CUSTOM_OPP_PATH="$(python -c 'import mindiesd, os; print(os.environ["ASCEND_CUSTOM_OPP_PATH"])' | tail -n 1)"
```

The source archives were selected with an explicit `PYTHONPATH`. The inherited
installed vLLM-Omni distribution metadata still says `0.34.0+npu`; the source
commits and manifests identify the executed code. No compatibility shims or
source edits were applied to either archived revision.

| Arm | Source | `VLLM_OMNI_NPU_FUSED_H3_LAYOUT` | `--dlo-resident-layers` |
| --- | --- | --- | --- |
| Baseline | Upstream | 0 | 0 |
| Candidate, disabled | Candidate | 0 | 0 |
| Layout fusion | Candidate | 1 | 0 |
| Layout fusion and residency | Candidate | 1 | 16 |

For each running service, use the same client command, replacing the output path
and endpoint. For candidate arms, pass the baseline's `signature.json` with
`--oracle`:

```bash
python benchmarks/diffusion/benchmark_video_response.py \
  --base-url http://127.0.0.1:8000 \
  --request-file protocol/request.json \
  --reference protocol/teapot.png \
  --output-dir results/baseline --warmup 2 --repeat 3
```

## Results

Two warmups and three measured requests per configuration, with a separate
service process for each configuration:

| Configuration | Warm median (s) | Warm maximum (s) | Reduction vs upstream | First request (s) |
| --- | ---: | ---: | ---: | ---: |
| Upstream baseline | 204.483 | 204.982 | 0.00% | 379.291 |
| Candidate, disabled | 203.466 | 205.297 | 0.50% | 370.144 |
| Layout fusion | 198.802 | 199.618 | 2.78% | 365.068 |
| Layout fusion + 16 resident layers | 193.098 | 193.489 | 5.57% | 361.672 |

- Upstream baseline: [raw records](base-03/run.json), [MP4](base-03/request-2.mp4), [preview](base-03/preview.png), [service log](base-03/service.log).
- Candidate, disabled: [raw records](head-off-01/run.json), [MP4](head-off-01/request-2.mp4), [preview](head-off-01/preview.png), [service log](head-off-01/service.log).
- Layout fusion: [raw records](head-layout-01/run.json), [MP4](head-layout-01/request-2.mp4), [preview](head-layout-01/preview.png), [service log](head-layout-01/service.log).
- Layout fusion + 16 resident layers: [raw records](head-resident16-01/run.json), [MP4](head-resident16-01/request-2.mp4), [preview](head-resident16-01/preview.png), [service log](head-resident16-01/service.log).

All 20 requests have identical decoded RGB frames, audio samples, and timing
metadata, and match the original frozen oracle. Each response contains 124 frames
at 24 FPS (5.1667 s) and stereo 32 kHz audio with 165600 samples per channel
(5.175 s); these counts and timestamp sequences are unchanged across arms.
The audio/video duration difference is 8.33 ms in every arm.
The request asks for 5 seconds and keeps the model's native frame-count rounding.
The combined option reduces the median by 5.57% versus
upstream and 5.10% versus the disabled candidate.

### Stage attribution

All values below are medians of the same three warmed requests. Residuals are
calculated per request before taking the median. Medians are not additive.
Video decoding, uninstrumented pipeline work, response encoding, scheduling and
HTTP transfer are included in the end-to-end metric but are not separately
instrumented. The residual rows must not be interpreted as pure encoding or
communication costs.

| SP0 profiler field / derived residual | Upstream (s) | Disabled (s) | Layout (s) | Layout + resident 16 (s) |
| --- | ---: | ---: | ---: | ---: |
| `MiniMaxH3Pipeline.encode_prompt` | 0.966 | 0.942 | 0.936 | 1.073 |
| `MiniMaxH3Pipeline._encode_local_media` | 1.272 | 1.349 | 1.271 | 1.377 |
| `MiniMaxH3Pipeline.diffuse` | 193.958 | 193.514 | 188.685 | 182.616 |
| `MiniMaxH3Pipeline.audio_vae.decode_latent` | 1.062 | 1.054 | 1.062 | 1.054 |
| `MiniMaxH3Pipeline.forward` | 203.346 | 202.621 | 197.884 | 192.377 |
| E2E minus forward (unattributed) | 0.593 | 0.845 | 0.917 | 0.972 |
| Forward minus named sub-stages (unattributed) | 5.951 | 5.896 | 5.908 | 5.937 |

## Independent memory comparison

Maximum per-rank PyTorch NPU allocator peaks, measured in separate fresh service
processes with two warmups and one profiled request per arm. These requests do
not contribute to the latency statistics above. All 12 additional responses
match the baseline and original frozen oracle exactly.

| Configuration | Peak allocated (GiB) | Peak reserved (GiB) |
| --- | ---: | ---: |
| Upstream baseline | 13.883 | 14.668 |
| Candidate, disabled | 13.883 | 14.668 |
| Layout fusion | 13.883 | 14.668 |
| Layout fusion + 16 resident layers | 23.450 | 23.730 |

See the [memory protocol and reproduction commands](memory-protocol.md) and
[all per-rank measurements](memory-comparison.json). Driver/firmware and other
non-allocator memory are outside these counters. Residency raises the measured
allocated peak by 9.567 GiB; the added resident buffers are released before VAE decode.

## Regression coverage

The exact candidate passed 267 CPU tests and 33 NPU tests. Coverage includes
real two-rank AllGather lifecycle and failure handling, mixed-stride reverse
All-to-All, native attention-preparation/cast comparisons, partial RoPE,
unsupported-shape fallbacks and existing offloader behavior.

Pinned changed-file pre-commit passed in an isolated Linux directory. The usual
A2 validation server timed out during SSH banner exchange on three attempts;
checks ran on the 910B4 host instead. Actionlint and shellcheck were skipped after
Go download stalled; no files applicable to either hook are changed. Markdown,
mypy, test marks, SPDX, forbidden imports, torch.cuda guard and other applicable
hooks passed. The exact commands and raw logs are retained with this evidence.

## Interpretation

After the comparison, upstream advanced to an overlapping H3-Image CUDA change.
The candidate merges cleanly with target `3fac0d0cbff6` into tree `91421e568af9`.
That [integration tree](integration-91421e568/README.md) passed 279 CPU and 33 NPU
tests plus one full resident16 Ref2VA request with exact frozen-oracle parity.
This smoke request does not enter the performance tables above.

This fixed-input comparison establishes behavior only for the tested workload,
hardware and dependency versions. Partial RoPE is a fallback optimization: native
packed Eagle retains priority when available. Residency consumes additional HBM
and releases its buffers before VAE decode. The prior ten-round InferRSI campaign
used older code and included host-specific affinity; its results are not used as
a speedup claim for this candidate.
