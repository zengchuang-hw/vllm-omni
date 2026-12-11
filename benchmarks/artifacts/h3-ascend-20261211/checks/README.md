# Validation commands

Run from the candidate source tree, with the versions in
[`runtime-final.json`](../protocol/runtime-final.json). The source tree and
pinned vLLM/vllm-ascend packages must precede inherited packages on `PYTHONPATH`.

```bash
export HCCL_DETERMINISTIC=true
export PYTHONDONTWRITEBYTECODE=1
export ASCEND_CUSTOM_OPP_PATH="$(python -c 'import mindiesd, os; print(os.environ["ASCEND_CUSTOM_OPP_PATH"])' | tail -n 1)"

python -m pytest \
  tests/diffusion/offloader/test_allgather_resident_layers.py \
  tests/diffusion/offloader/test_distributed_layerwise_backend.py \
  tests/diffusion/offloader/test_layerwise_backend.py \
  tests/diffusion/offloader/test_plan_resolver.py \
  tests/diffusion/layers/test_fused_qk_norm_rope_npu.py \
  -m 'cpu and core_model' --run-level core_model -q

python -m pytest \
  tests/diffusion/layers/test_h3_layout_npu.py \
  tests/diffusion/distributed/test_h3_reverse_all_to_all_npu.py \
  -m 'npu and core_model' --run-level core_model -q
```

Results: 267 passed, 2 deselected (CPU); 33 passed (NPU).

Pre-commit used an isolated Linux checkout exported from the committed candidate,
the repository-pinned hook versions, and the 22 files changed from
`b2c19c8e2260868f64244d19975cbbb4c7d9c624` to
`e3ee92c7399306a44b6dd53bd6b41eb9812b80dd`:

```bash
SKIP=actionlint,shellcheck pre-commit run --files $(cat changed-files.txt)
git diff --exit-code
```

The skipped hooks have no applicable changed files. The normal A2 host was
unreachable during SSH banner exchange; this run used the same 910B4 Linux host
as the benchmark. The empty post-hook diff is retained alongside the hook log.

`mixed-stride-before-fix.log` records the failing two-rank regression on the
earlier candidate before the rank-dependent stride branch was removed. It is
not a result from the final candidate.
