#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/repro"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD"
action=${1:---help}
if (($#)); then shift; fi
case "$action" in
    -h|--help|help)
        cat <<'USAGE'
bash run.sh env h100 [--probe|--check]
bash run.sh env b300 [--prepare-only|--check]
bash run.sh fetch [--models|--datasets] [--scan|--metadata-only|--full] [--verify|--list]
bash run.sh prepare [--verify]
bash run.sh short | h100-quick | h100-e2e | b300-smoke | b300-bench | b300-quick | b300-all [--dry-run]
bash run.sh analyze [--input RUN_DIR]
bash run.sh test | pack
USAGE
        exit 0;;
    env) MACHINE=${1:?h100 or b300}; shift;;
    b300-*) MACHINE=b300;;
    short|h100-quick|h100-e2e) MACHINE=h100;;
    fetch|prepare|analyze|test|pack)
        MACHINE=h100
        if [[ -f configs/local.env ]]; then MACHINE=b300; fi;;
    *) echo "Unknown command $action" >&2; exit 2;;
esac
case "$MACHINE" in h100|b300) ;; *) exit 2;; esac
if [[ $action == pack ]]; then exec bash packaging/build.sh "$@"; fi
unset PLAN_ONLY
if [[ $MACHINE == b300 && $action == env && ${1:-} == --prepare-only && ! -f configs/local.env ]]; then export BUILD_ON_H100=yes; fi
source env/paths.sh
if [[ $action == b300-quick ]]; then export QUICK_ONLY=1; fi
if [[ $action == b300-* && ${1:-} == --dry-run ]]; then export PLAN_ONLY=1; fi
stage=$action
trap 'rc=$?; echo "FAILED stage=$stage code=$rc logs=$RESULTS/logs. Retry bash run.sh $action $*" >&2; exit "$rc"' ERR
stage_run() {
    stage=$1
    echo "[$(date -u +%FT%TZ)] $*"
    "$@"
}
if [[ $action == b300-* && ${1:-} == --dry-run ]]; then
    exec "${PYTHON_B:-python3.12}" -m runner.plan
fi
if [[ $action == env ]]; then
    exec bash env/setup.sh "$@"
fi
if [[ $action == b300-all || $action == b300-quick ]]; then
    [[ -f configs/local.env ]] || { echo "Fill repro/configs/local.env from b300.env" >&2; exit 2; }
    stage_run bash env/setup.sh
    stage_run bash env/setup.sh --check
fi
if [[ $action != fetch && $action != test && $action != analyze && ! -x $VIRTUAL_ENV/bin/python ]]; then
    stage_run bash env/setup.sh
fi
case "$action" in
    fetch)
        py="$VIRTUAL_ENV/bin/python"
        if [[ ! -x $py ]]; then py=${PYTHON_B:-python3}; fi
        exec "$py" data/fetch/assets.py "$@";;
    prepare)
        stage_run python data/fetch/assets.py --verify --metadata-only
        exec "$VIRTUAL_ENV/bin/python" data/prepare/freeze.py "$@";;
    analyze) exec "$VIRTUAL_ENV/bin/python" analysis/report.py "$@";;
    test) exec "$VIRTUAL_ENV/bin/python" -m unittest discover -s tests -v;;
    b300-all|b300-quick|h100-e2e)
        [[ $# == 0 ]] || exit 2
        if [[ $MACHINE == h100 ]]; then
            stage_run bash env/setup.sh --check
            stage_run python data/fetch/assets.py
            stage_run python data/fetch/assets.py --metadata-only --verify
        else
            stage_run python data/fetch/assets.py --models --full
            stage_run python data/fetch/assets.py --datasets
            stage_run python data/fetch/assets.py --verify --full
        fi
        stage_run python data/prepare/freeze.py
        stage_run python data/prepare/freeze.py --verify
        stage_run sha256sum -c --quiet manifests/inputs.sha256;;
    b300-bench|b300-smoke)
        stage_run bash env/setup.sh --check
        stage_run python data/fetch/assets.py --verify --full
        stage_run python data/prepare/freeze.py --verify;;
    short|h100-quick)
        stage_run python data/fetch/assets.py --verify --metadata-only
        stage_run python data/prepare/freeze.py --verify;;
    *) exit 2;;
esac
stage_run "$VIRTUAL_ENV/bin/python" -u -m runner.bench "$action" 2>&1 | tee "$RESULTS/logs/$action-$(date +%s).log"
if [[ $action != b300-smoke ]]; then
    stage_run python analysis/report.py --mode "$action"
fi
