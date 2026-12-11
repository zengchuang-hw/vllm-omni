set -euo pipefail
docker exec -i h3-inferrsi-20261210 bash <<'SH'
set -euo pipefail
cd /experiment/pr-20261211
mkdir review-12041-fixed
tar -xf review-12041-fixed.tar -C review-12041-fixed
python - <<'PY'
import hashlib, json
from pathlib import Path
root = Path('review-12041-fixed')
manifest = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*')) if p.is_file()}
(root / 'source-manifest.json').write_text(json.dumps(manifest, sort_keys=True))
source = Path('bench_pr_v3.py').read_text().replace('for index in range(5):', 'for index in range(1):')
source = source.replace("result['phase'] = 'warmup' if index < 2 else 'measure'", "result['phase'] = 'review_fix_smoke'")
source = source.replace("    record['median_ms'] = statistics.median(x['e2e_latency_seconds'] * 1000 for x in record['samples'][2:])", "    record['purpose'] = 'P1 allocation-error propagation fix; correctness smoke only'\n    record['candidate_commit'] = (root / 'review-12041-head.txt').read_text().strip()")
Path('bench_review_12041.py').write_text(source)
PY
export HCCL_DETERMINISTIC=true PYTHONDONTWRITEBYTECODE=1
common_pythonpath=/experiment/pr-20261211/ascend-pre1208-package:/experiment/pr-20261211/vllm-035-package:$PYTHONPATH
export ASCEND_CUSTOM_OPP_PATH="$(runtime035/bin/python -c 'import mindiesd, os; print(os.environ["ASCEND_CUSTOM_OPP_PATH"])' | tail -n 1)"
cd review-12041-fixed
PYTHONPATH=/experiment/pr-20261211/test-deps:$PWD:$common_pythonpath ../runtime035/bin/python -m pytest tests/diffusion/offloader/test_allgather_resident_layers.py tests/diffusion/offloader/test_distributed_layerwise_backend.py tests/diffusion/offloader/test_layerwise_backend.py tests/diffusion/offloader/test_plan_resolver.py tests/diffusion/layers/test_fused_qk_norm_rope_npu.py -m 'cpu and core_model' --run-level core_model -p no:cacheprovider -q > ../review-12041-fixed-cpu.log 2>&1
tail -n 3 ../review-12041-fixed-cpu.log
cd /experiment/pr-20261211
export PYTHONPATH=$common_pythonpath
runtime035/bin/python bench_review_12041.py --source /experiment/pr-20261211/review-12041-fixed --tag review-12041-smoke --fused 1 --resident 16 --oracle /experiment/pr-20261211/base-03/oracle > review-12041-smoke-driver.log 2>&1
python - <<'PY'
import hashlib, json
from pathlib import Path
root = Path('review-12041-fixed')
manifest = json.loads((root / 'source-manifest.json').read_text())
for name, digest in manifest.items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
print('Source manifest unchanged:', len(manifest), 'files')
run = json.loads(Path('review-12041-smoke/run.json').read_text())
print(json.dumps({key: run[key] for key in ['candidate_commit', 'status', 'cleanup', 'quality']}))
PY
SH
