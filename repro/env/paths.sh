set -euo pipefail
source configs/"$MACHINE".env
if [[ ${BUILD_ON_H100:-} == yes ]]; then
    source configs/h100.env
    CUDA_HOME=$ENV_ROOT/mega-agent-vllm/lib/python3.12/site-packages/nvidia/cu13
    GPU_LIST=""
fi
if [[ $MACHINE == b300 ]]; then
    unset MODEL_SOURCE_ONLY
    MODEL_SEARCH_ROOTS=${MODEL_SEARCH_ROOTS:-}
    for cache in "${HF_HOME:-}/hub" "${HF_HUB_CACHE:-}" "${HUGGINGFACE_HUB_CACHE:-}" "${MODELSCOPE_CACHE:-}"; do
        if [[ $cache != /hub && -d $cache ]]; then MODEL_SEARCH_ROOTS="${MODEL_SEARCH_ROOTS:+$MODEL_SEARCH_ROOTS:}$cache"; fi
    done
    if [[ -f configs/local.env ]]; then source configs/local.env; fi
    export MODEL_SEARCH_ROOTS
    if [[ -n ${MODEL_PATH:-} ]]; then export MODEL_SOURCE_ONLY=1; fi
fi
if [[ $MACHINE == h100 && -f configs/h100.local.env ]]; then source configs/h100.local.env; fi
export ENV_ROOT MODEL_ROOT MACHINE GPU_LIST PORT CUDA_HOME
export PROJECT=$ENV_ROOT/sgl-official
export MODEL_PATH=${MODEL_PATH:-$MODEL_ROOT/DeepSeek-V4.1-Flash-1017}
export DATA_ROOT=${DATA_ROOT:-$MODEL_ROOT/sgl-official-data}
export RESULTS=${RESULTS:-results}
export HF_HOME="$MODEL_ROOT/sgl-official-hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_CACHE_DIR="$PROJECT/cache"
if [[ $MACHINE == h100 ]]; then PROJECT=${H_PROJECT:-$PROJECT}; fi
export VIRTUAL_ENV="$PROJECT/$MACHINE"
if [[ $MACHINE == b300 ]]; then
    export SGLANG_BUILD_RUST_EXTS=none
    export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG=0.0.0+fixed
    export CUDA_PATH=$CUDA_HOME
fi
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$PATH:$PROJECT/bootstrap/bin"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=$GPU_LIST
export CUDA_CACHE_PATH=$VIRTUAL_ENV/cache/cuda TORCH_EXTENSIONS_DIR=$VIRTUAL_ENV/cache/extensions
export FLASHINFER_WORKSPACE_BASE=$VIRTUAL_ENV/cache/flashinfer
export TRITON_CACHE_DIR=$VIRTUAL_ENV/cache/triton
export XDG_CACHE_HOME=$VIRTUAL_ENV/cache
unset SGLANG_NVIDIA_MEGAKERNEL_SLOTS SGLANG_NVIDIA_MEGAKERNEL_PARITY SGLANG_NVIDIA_MEGAKERNEL_FAULT_INJECT
if [[ $MACHINE == h100 ]]; then
    export H_MODEL H_CACHE H_SOURCE
    libs=$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia
    export CUDA_LIB_PATH=$libs/cuda_runtime/lib
    export LD_LIBRARY_PATH="$CUDA_LIB_PATH:$libs/cuda_nvrtc/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
    export CPATH="$libs/cublas/include:$libs/curand/include"
    export LIBRARY_PATH="$libs/cublas/lib"
fi
mkdir -p "$RESULTS/logs"
export PYTHONPATH="$PWD"
export PYTHONUTF8=1
if [[ ${ISOLATED_PREP:-} == yes ]]; then export CUDA_VISIBLE_DEVICES=""; fi
export UV_PYTHON_INSTALL_DIR="$PROJECT/python"
export TORCH_HOME="$PROJECT/torch"
export HF_DATASETS_CACHE="$DATA_ROOT/.datasets"
export CUDA_MODULE_LOADING=LAZY
export HF_DATASETS_OFFLINE=1
unset PYTHONOPTIMIZE SGLANG_LOGGING_CONFIG_PATH SGLANG_PLUGINS
export SGLANG_CACHE_DIR=$VIRTUAL_ENV/cache/sglang
export TORCHINDUCTOR_CACHE_DIR=$VIRTUAL_ENV/cache/inductor
export UV_PYTHON_INSTALL_DIR="$PROJECT/interpreters"
export TMPDIR="$PROJECT/tmp"
if [[ ${PLAN_ONLY:-} != 1 && "${MACHINE}" == h100 ]]; then mkdir -p "$TMPDIR"; fi
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=3600 UV_CONCURRENT_DOWNLOADS=16
