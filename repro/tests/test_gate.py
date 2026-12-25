# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import asyncio
import json
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

from analysis.report import score
from data.fetch import assets
from runner import gate, plan, service
from runner.bench import request, rows


def startup(ranks=4):
    lines=[]
    for rank in range(ranks):
        for role in ('DeepSeek-V4.1','deepseek_v41_dspark_draft_nvidia'):
            prefix=f'[TP{rank}] NVIDIA megakernel: '
            lines.extend([prefix+f'active ({role}: spec; widths [6, 12]; built in 3 s)',
                          prefix+role+' runs the decode graphs of batch sizes [1, 2] (2 of 2)'])
    return '\n'.join(lines)


class Gates(unittest.TestCase):
    def test_switch_and_ranks(self):
        for logs in ('',startup(3),startup().replace('TP3','TP2')):
            with self.assertRaises(ValueError):
                gate.activation(logs,'on',1)
        with self.assertRaises(ValueError):
            gate.activation(startup(),'off',1)

    def test_replay(self):
        logs='Decode batch, cuda graph: True\n'+'\n'.join(f'[TP{i}] Decode graph replay: worker={role} key_size=1 (bs) mode=TARGET_VERIFY raw_bs=1'
                       for role in gate.ROLES for i in range(4))
        with tempfile.TemporaryDirectory() as path:
            root=Path(path)
            point=root/'report_c1'
            point.mkdir()
            (root/'activation.json').write_text(json.dumps(gate.activation(startup(),'on',1)))
            for data in ('',startup(),logs.replace('TP3','TP1'),logs+'\nfallback',
                         logs.replace('key_size=1','key_size=3'),logs+'\nCUDA error'):
                with self.assertRaises(RuntimeError):
                    gate.evidence(point,data,'on',{})
            self.assertTrue(gate.evidence(point,logs,'on',{})['valid'])

    def test_extra_difference(self):
        with patch.object(service,'B300',True),patch.dict('os.environ',PLAN_ONLY='1'):
            off,on=plan.comparison(1,gate.slots())
            self.assertNotIn('--enable-nvidia-megakernel',off['argv'])
            self.assertIn('--enable-nvidia-megakernel',on['argv'])
            off['env']['SGLANG_SPEC_TP_SYNC']='mismatch'
            with patch.object(plan,'command',side_effect=[off,on]),self.assertRaises(RuntimeError):
                plan.comparison(1,gate.slots())
            with self.assertRaises(ValueError):
                service.command(True,1,31237,())

    def test_cleanup_and_recovery(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            cmd=dict(argv=[sys.executable,'-c','raise SystemExit(7)'],env={})
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0))
                chosen=sock.getsockname()[1]
                self.addCleanup(patch.stopall)
                patch.object(service,'port',chosen).start()
                patch.object(service,'base',f'http://127.0.0.1:{chosen}').start()
                with self.assertRaises(OSError),service.launch(root,cmd,1):
                    self.fail()
                self.assertFalse((root/'command.json').exists())
            with self.assertRaises(RuntimeError),service.launch(root,cmd,5):
                self.fail()
            cmd['argv'][-1]='import time; time.sleep(20)'
            with self.assertRaises(TimeoutError),service.launch(root,cmd,.15):
                self.fail()
            self.assertIsInstance(json.loads((root/'stop.json').read_text())['code'],int)

    def test_h100_closed(self):
        with patch.dict('os.environ',MACHINE='h100'):
            with self.assertRaises(RuntimeError):
                assets.allow_full()
            with self.assertRaises(ValueError):
                assets.get_model(sorted(assets.weights)[0],False,False)
        with patch.object(service,'B300',False),self.assertRaises(ValueError):
            service.command(True,2,32123,['x'])

    def test_http_timeout(self):
        class Never:
            async def __aenter__(self):
                raise asyncio.TimeoutError('stalled stream')
            async def __aexit__(self,*args):
                pass
        class Client:
            def post(self,*args,**kw):
                return Never()
        rec=asyncio.run(request(Client(),dict(id='t',prompt=2,output=3,input_ids=[1,2]),timeout=.01))
        self.assertIn('Timeout',rec['error'])
        self.assertEqual(rec['tokens'],0)

    def test_scores(self):
        self.assertEqual(score('a 21,000. Final 5,982'),5982)
        self.assertIsNone(score('timeout'))
        self.assertEqual(len(rows('report_c1')),100)
