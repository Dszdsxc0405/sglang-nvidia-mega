# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Test the allowlist and actual metadata/data recovery on private copies."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from data.fetch.assets import root,data,get_model,weights


def test_fetch():
    with tempfile.TemporaryDirectory(dir=os.environ['MODEL_ROOT']) as work:
        assert os.environ['MACHINE']=='h100'
        target=Path(work)/'meta'
        fixture=Path(work)/'data'
        shutil.copytree(root,target,ignore=shutil.ignore_patterns('*.safetensors','*.partial'))
        shutil.copytree(data,fixture)
        def attempt(*flags,fail=False):
            result=subprocess.run([sys.executable,'data/fetch/assets.py',*flags],
                   env={**os.environ,'MODEL_PATH':str(target),'DATA_ROOT':str(fixture)},
                   stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            print(flags,result.returncode,result.stdout[:170],result.stdout[-115:],flush=True)
            if bool(result.returncode)!=fail:
                raise RuntimeError(result.stdout[-400:])
        attempt('--models','--full',fail=True)
        attempt('--verify','--full',fail=True)
        attempt('--verify','--metadata-only')
        (target/'config.json').unlink()
        (fixture/'scorer.py').unlink()
        attempt('--verify',fail=True)
        attempt()
        attempt('--verify')
        try:
            get_model(sorted(weights)[0],False,False)
        except ValueError as error:
            print('shard guard',error)
        else:
            raise AssertionError
        assert not list(target.rglob('*.safetensors'))
        print('asset recovery passed. weight bytes = 0')


if __name__=='__main__':
    test_fetch()
