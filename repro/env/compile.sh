# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
set -euo pipefail
dest="$PROJECT/precompile"
mkdir -p "$dest"
nvcc --version
nvcc --list-gpu-code | grep -x sm_103
src=../sgl_nvidia_mega/deepseek_v41/sm103
for file in "$src/src/two_shot_mhc.cu" "$src/markov.cu"; do
    name=$(basename "$file" .cu)
    defines=()
    if [[ $name == markov ]]; then
        defines=(-DSTEPS=5 -DBASE_T=__nv_bfloat16 -DCACHE_T=__nv_bfloat16 -DMARKOV_DIRECT=1)
    fi
    echo "SM103a cross-compile only $file ${defines[*]}"
    nvcc -std=c++20 -O3 -arch=sm_103a --cubin "${defines[@]}" "$file" -o "$dest/$name.cubin"
    sha256sum "$file" "$dest/$name.cubin"
done
