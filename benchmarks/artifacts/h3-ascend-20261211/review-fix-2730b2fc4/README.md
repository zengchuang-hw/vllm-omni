# Review follow-up: AllGather resident allocation errors

The review of PR #12041 found one P1 in `e3ee92c7399306a44b6dd53bd6b41eb9812b80dd`:
resident allocation errors were agreed only within the weight-sharding group.
With another parallel dimension, a failed rank could leave peers in another
group entering model collectives. Both four-process Gloo regressions returned
failure flags `[0, 1, 0, 1]` instead of `[1, 1, 1, 1]`; see [before.log](before.log)
and the exact [added regression used on the old code](before-regression.py).
The tests inject an allocator exception and use real Gloo groups; they do not
measure actual device memory exhaustion.

The fix in `2730b2fc42a3b9698ec2688bc28aafbfec98e552` uses the diffusion-world
CPU group for allocation-error agreement. It preserves the original DP/SP
device group for weight transfers. Every rank rolls back before denoising and
can serve the next request. Final head `cf7e1297266591103b0fd7a672874c24417dcaa5`
adds only a design-document correction; production code and tests are identical.
The final head merges cleanly with target
`3fac0d0cbff6b12350bbb51a958bef5c993e2d3a` as tree
`8b9f25ed843b24716c1c3b39538b5b6f4d2a24ab`.

- [CPU tests](cpu-tests.log): 269 passed, 2 deselected, 19 warnings, 199.05 s.
  This includes failure propagation, rollback and retry for both DP and SP
  weight-group selection using four processes and two interleaved groups.
- [Pinned Linux hooks](precommit.log): applicable hooks passed for the complete
  code-PR file list; [working diff](precommit-diff.log) is empty.
  The final documentation-only delta also passed [pinned hooks](doc-precommit.log).
  Local Windows applicable hooks passed. Linux verification used the existing
  910B container; the usual A2 host had been unavailable. Actionlint and
  shellcheck were skipped with no applicable files.
- [Complete Ref2VA output](request-0.mp4), [run record](run.json), and
  [service log](service.log): one request with layout enabled and 16 resident
  layers passed exact decoded-video/audio comparison to the original frozen
  oracle. There are 124 RGB frames and 165600 samples per audio channel,
  with zero differing elements and equal metadata. Cleanup completed.
- [Source identity](identity.json) and [7144-file manifest](source-manifest.json)
  bind execution to `2730b2fc42a3b9698ec2688bc28aafbfec98e552`. The manifest was
  verified after execution. The final documentation-only commit is not
  retroactively substituted for the actual executed SHA.

The environment and frozen input are the same as the [original protocol](../README.md).
This request is a correctness smoke and is excluded from all performance and
memory tables, which remain bound to the original candidate `e3ee92c739...`.
The original 33 NPU kernel/collective tests were not rerun because their code
is unchanged; those results retain their original SHA binding. CUDA/NCCL and
full-model mixed-topology device-OOM recovery were not exercised here.

The service log includes optional torchcodec import warnings and CANN helper
teardown errors after the successful response. The response passed comparison,
and the harness reaped its service children; these are not a claimed clean log.

With project test dependencies and Gloo installed, rerun the regression:

```bash
python -m pytest tests/diffusion/offloader/test_allgather_resident_layers.py -m 'core_model and cpu' --run-level core_model
```

The exact isolated-server commands are in [reproduce.sh](reproduce.sh),
[validate.sh](validate.sh), [lint.sh](lint.sh), and [lint-doc.sh](lint-doc.sh).
The one-request [smoke harness](bench_review_12041.py) reuses the original
protocol's request, model, runtime and media-comparison helpers.
