set -euo pipefail
docker exec -i h3-inferrsi-20261210 bash <<'SH'
set -euo pipefail
cd /experiment/pr-20261211/review-12041-lint
cp ../review-12041-final-design.md docs/design/feature/offloader/distributed_layerwise_offload.md
export PRE_COMMIT_HOME=/experiment/pr-20261211/pre-commit-cache
export PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple
export SKIP=actionlint,shellcheck
pre-commit run --files docs/design/feature/offloader/distributed_layerwise_offload.md > ../review-12041-doc-precommit.log 2>&1
cmp ../review-12041-final-design.md docs/design/feature/offloader/distributed_layerwise_offload.md
tail -n 7 ../review-12041-doc-precommit.log
SH
