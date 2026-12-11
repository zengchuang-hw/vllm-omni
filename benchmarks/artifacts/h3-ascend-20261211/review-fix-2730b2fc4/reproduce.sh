set -euo pipefail
docker exec -i h3-inferrsi-20261210 bash <<'SH'
set -euo pipefail
cd /experiment/pr-20261211
mkdir review-12041-before
tar -xf review-12041-original.tar -C review-12041-before
cp review-12041-test.py review-12041-before/tests/diffusion/offloader/test_allgather_resident_layers.py
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/experiment/pr-20261211/review-12041-before:/experiment/pr-20261211/test-deps:/experiment/pr-20261211/ascend-pre1208-package:/experiment/pr-20261211/vllm-035-package:$PYTHONPATH
cd review-12041-before
../runtime035/bin/python -c 'import torch, vllm_omni.diffusion.offloader.distributed_layerwise_backend as b; print(torch.__version__, b.__file__)'
set +e
../runtime035/bin/python -m pytest tests/diffusion/offloader/test_allgather_resident_layers.py -k other_parallel_groups -m 'cpu and core_model' --run-level core_model -p no:cacheprovider -q > ../review-12041-before.log 2>&1
result=$?
tail -n 40 ../review-12041-before.log
printf '%s\n' "$result" > ../review-12041-before.exit
exit "$result"
SH
