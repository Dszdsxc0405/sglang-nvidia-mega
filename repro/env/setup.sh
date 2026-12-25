#!/usr/bin/env bash
set -euo pipefail
[[ -f configs/workloads.json ]] || exit 2
mkdir -p "$PROJECT" "$TMPDIR"
mode=${1:-install}
case $mode in --probe|install|--check|--prepare-only) ;; *) exit 2;; esac
exec > >(tee "$RESULTS/logs/env-$MACHINE-$(date +%s).log") 2>&1
py=${PYTHON_B:-python3.12}
if [[ $MACHINE == h100 ]]; then py=${PYTHON_H:-python3.10}; fi
echo "Machine=$MACHINE mode=$mode environment=$VIRTUAL_ENV cache=$UV_CACHE_DIR"
uname -srm
ldd --version | head -1 || true
nvidia-smi || true
nvidia-smi topo -m || true
free -h
df -h "$ENV_ROOT" "$MODEL_ROOT" || true
"$py" -V
if ! command -v uv >/dev/null; then
    mkdir -p "$PROJECT" "$TMPDIR"
    "$py" -m venv "$PROJECT/bootstrap"
    "$PROJECT/bootstrap/bin/python" -m pip install --cache-dir "$PROJECT/pip" uv==0.9.26
    export PATH="$PATH:$PROJECT/bootstrap/bin"
fi
uv --version
command -v gcc
command -v g++
command -v nvcc || true
if [[ $mode == --probe ]]; then exit; fi
if [[ $MACHINE == b300 && $mode == --prepare-only ]]; then
    export CUDA_VISIBLE_DEVICES=""
fi
if [[ $MACHINE == b300 && $mode != --prepare-only ]]; then
    nvcc --version
    test -x "$CUDA_HOME/bin/nvcc"
    nvcc --list-gpu-code | grep -x sm_103
    test -r "$CUDA_HOME/include/cuda.h"
    mkdir -p "$PROJECT" "$TMPDIR"
    test -w "$PROJECT"
    test -w "$RESULTS"
fi
[[ $(uname -m) == x86_64 ]] || { echo 'lock targets Linux x86_64'; exit 1; }
mkdir -p "$PROJECT" "$TMPDIR"
if [[ $MACHINE == b300 ]]; then
    (cd .. && sha256sum --quiet -c repro/env/official.sha256)
fi
fingerprint=$(sha256sum env/"$MACHINE".lock manifests/sources.json env/official.sha256 env/h100-source.json | sha256sum | cut -d' ' -f1)
marker=$VIRTUAL_ENV/.sgl-ready
if [[ $mode != --check && $(cat "$marker" 2>/dev/null || true) != "$fingerprint" ]]; then
    if [[ ! -x $VIRTUAL_ENV/bin/python ]]; then
        uv venv --python "$py" "$VIRTUAL_ENV"
    fi
    if [[ $MACHINE == h100 ]]; then
        if [[ -d ${H_CACHE:-} && -d ${H_SOURCE:-} ]]; then
            python env/cache_install.py
        else
            uv pip install --python "$VIRTUAL_ENV/bin/python" -r env/h100.lock
        fi
    else
        export SGLANG_BUILD_RUST_EXTS=none SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG=0.0.0+fixed
        python env/source.py
        uv pip install --python "$VIRTUAL_ENV/bin/python" --require-hashes -r env/b300.lock
        uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps --no-build-isolation "$PROJECT/plugin" "$PROJECT/sglang/python"
    fi
fi
[[ -x $VIRTUAL_ENV/bin/python ]] || { echo "Run bash run.sh env $MACHINE"; exit 1; }
uv pip check --python "$VIRTUAL_ENV/bin/python"
"$VIRTUAL_ENV/bin/python" env/check.py "$mode"
"$VIRTUAL_ENV/bin/python" -m sglang.launch_server --help > "$RESULTS/logs/help-$MACHINE.log"
[[ -s "$RESULTS/logs/help-$MACHINE.log" ]]
if [[ $MACHINE == b300 ]]; then
    "$VIRTUAL_ENV/bin/python" -m runner.preflight "$mode"
    if [[ $mode != --check ]] && command -v nvcc >/dev/null; then bash env/compile.sh; fi
    if [[ $mode != --prepare-only ]]; then
        "$VIRTUAL_ENV/bin/python" -m env.communicate
    fi
fi
if [[ $mode != --check ]]; then
    echo "$fingerprint" > "$marker"
fi
uv pip freeze --python "$VIRTUAL_ENV/bin/python" | sed 's| @ file:.*||' > "$RESULTS/logs/$MACHINE.freeze"
echo "OK $MACHINE $mode"
