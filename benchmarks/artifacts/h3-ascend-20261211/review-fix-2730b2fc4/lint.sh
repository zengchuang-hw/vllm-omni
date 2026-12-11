set -euo pipefail
docker exec -i h3-inferrsi-20261210 bash <<'SH'
set -euo pipefail
cd /experiment/pr-20261211
mkdir review-12041-lint
tar -xf review-12041-fixed.tar -C review-12041-lint
cd review-12041-lint
git init -q
git add -A
git -c user.name=validation -c user.email=validation@localhost commit -qm 'Pinned PR fix validation snapshot'
export PRE_COMMIT_HOME=/experiment/pr-20261211/pre-commit-cache
export PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple
export SKIP=actionlint,shellcheck
mapfile -t changed < <(tr -d '\r' < /experiment/pr-20261211/changed-files-v2.txt)
pre-commit run --files "${changed[@]}" > ../review-12041-precommit.log 2>&1
git diff --exit-code > ../review-12041-precommit-diff.log
tail -n 10 ../review-12041-precommit.log
SH
