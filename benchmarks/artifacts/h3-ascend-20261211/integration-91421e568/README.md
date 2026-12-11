# Integration with the advanced upstream target

The performance comparison remains pinned to baseline
`b2c19c8e2260868f64244d19975cbbb4c7d9c624` and candidate
`e3ee92c7399306a44b6dd53bd6b41eb9812b80dd`.

Upstream subsequently advanced to
`3fac0d0cbff6b12350bbb51a958bef5c993e2d3a`, including H3-Image CUDA changes.
The candidate merges without conflicts into tree
`91421e568af968aed433e91ed047486d24226a9a`:

```bash
git merge-tree --write-tree \
  3fac0d0cbff6b12350bbb51a958bef5c993e2d3a \
  e3ee92c7399306a44b6dd53bd6b41eb9812b80dd
git archive --format=tar --output=merge.tar \
  91421e568af968aed433e91ed047486d24226a9a
```

An isolated archive of that tree passed 279 CPU tests, with four hardware tests
deselected, and 33 NPU tests. The CPU selection adds the new BF16 transfer and
online AdaLN coverage to the original offloader suite. CUDA tests were not run.
The new upstream packing and online AdaLN options remain inactive on this
Ref2VA NPU path.

```bash
python -m pytest \
  tests/diffusion/offloader/test_allgather_resident_layers.py \
  tests/diffusion/offloader/test_distributed_layerwise_backend.py \
  tests/diffusion/offloader/test_layerwise_backend.py \
  tests/diffusion/offloader/test_plan_resolver.py \
  tests/diffusion/layers/test_fused_qk_norm_rope_npu.py \
  tests/diffusion/offloader/test_bf16_transfer.py \
  tests/diffusion/models/minimax_h3/test_minimax_h3_adaln_online.py \
  -m 'cpu and core_model' --run-level core_model -q

python -m pytest \
  tests/diffusion/layers/test_h3_layout_npu.py \
  tests/diffusion/distributed/test_h3_reverse_all_to_all_npu.py \
  -m 'npu and core_model' --run-level core_model -q
```

One complete Ref2VA request using layout fusion and 16 resident layers also
passed strict comparison with the frozen oracle, including all decoded frames,
audio samples and metadata. It uses the same input, checkpoint, dependencies and
deployment configuration as the four-arm comparison. This is an integration
smoke test and does not contribute to its latency or memory statistics.

- [Source identity](identity.json), [source manifest](source-manifest.json)
- [CPU log](cpu-tests.log), [NPU log](npu-tests.log)
- [Request and quality record](run.json), [service log](service.log)
- [Complete returned MP4](request-0.mp4)
