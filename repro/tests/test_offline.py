"""Offline evidence: boundaries, four workers, corrupted measurements and pairing."""
import json
from pathlib import Path
import tempfile
import unittest

from analysis import offline
from analysis.offline_power import Boards, Channel, SECOND
from runner import gate
from tests.test_gate import startup


class Metrics(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.point = Path(tmp.name)/'quick-on'/'report_c1'
        self.point.mkdir(parents=True)

    def test_idle_and_boundaries(self):
        rows = [dict(sent=1*SECOND,done=4*SECOND),dict(sent=2*SECOND,done=5*SECOND)]
        v = offline.flow(rows,0,6*SECOND)
        self.assertEqual((v['peak_inflight'],v['http_mean'],v['zero_inflight_s']),(2,1,2))
        self.assertEqual(offline.flow(rows,0,2*SECOND)['peak_inflight'],1)
        raw = [dict(sent=1,first=2,last=6,done=7,tokens=5)]
        self.assertEqual(offline.delivered(raw,1,7),(5,0))
        self.assertEqual(offline.delivered(raw,1,6),(None,1))
        self.assertEqual(offline.delivered(raw,7,8),(0,0))

    def test_token_source(self):
        r = dict(id='x',sent=1,first=1000001,last=5000001,done=6000001,
                 tokens=3,limit=3,chunks=2,error=None,output_ids=[1,2,3])
        row = offline.latency_metrics(r,1,False)
        self.assertEqual((row['ttft_ms'],row['tpot_ms'],row['e2e_ms']),(1,2,6))
        self.assertIsNone(row['dispatch_lag_ms'])
        r.pop('output_ids')
        r['response']='hello'
        row = offline.latency_metrics(r,1,False)
        self.assertIsNone(row['ttft_ms'])
        self.assertIsNone(row['tpot_ms'])
        self.assertEqual(row['first_text_ms'],1)
        self.assertEqual(offline.delivered([r],0,SECOND),(None,1))

    def test_four_board_energy(self):
        board = Boards.__new__(Boards)
        board.errors=[]
        board.uuids=list('ABCD')
        counter = Channel([(0,0),(SECOND,100)],SECOND,True)
        power = Channel([(0,100),(SECOND,100)],SECOND)
        board.devices = [(counter,power)]*4
        result=board.measure(100000000,600000000)
        self.assertAlmostEqual(result['energy_J'],200)
        self.assertNotIn('integral_J',result)
        self.assertNotIn('integral_diff_pct',result)
        self.assertEqual(result['avg_W'],400)
        board.devices[2]=(counter,Channel([],SECOND))
        measured=board.measure(100000000,600000000)
        self.assertEqual(measured['energy_J'],200)
        self.assertEqual(measured['power_coverage_pct'],0)
        self.assertFalse(measured['energy_issues'])
        for channel in [Channel([],SECOND,True),Channel([(0,10),(SECOND,2)],SECOND,True),
                        Channel([(0,0),(SECOND,10)],SECOND//2,True)]:
            board.devices[2]=(channel,power)
            self.assertIsNone(board.measure(0,SECOND)['energy_J'])
        self.assertIsNone(counter.window(-1,SECOND)[0])

    def test_instant_power_cannot_supply_energy(self):
        board = Boards.__new__(Boards)
        board.errors=[]
        board.uuids=['A']
        for watts in (10,900):
            power=Channel([(0,watts),(SECOND,watts)],SECOND)
            board.devices=[(Channel([(0,5),(SECOND,45)],SECOND,True),power)]
            result=board.measure(0,SECOND)
            self.assertEqual(result['energy_J'],40)
            self.assertEqual(result['avg_W'],40)
            self.assertFalse(result['energy_issues'])
            board.devices=[(Channel([],SECOND,True),power)]
            result=board.measure(0,SECOND)
            self.assertIsNone(result['energy_J'])
            self.assertIsNone(result['avg_W'])
            self.assertTrue(result['energy_issues'])

    def test_deduplicated_sensor(self):
        path=self.point
        with (path/'power.csv').open('w') as out:
            out.write('rank,time_ns,instant_mW,counter_mJ,sensor_timestamp_us,read_ns,gpu_util_percent,memory_used_bytes\n')
            for t in range(4):
                out.write(f'0,{t*100000000},100000,{t*10000},{1+t//2},100,,\n')
        (path/'ownership.jsonl').write_text(json.dumps(dict(rank=0,pids=[2],allowed_pids=[2]))+'\n')
        sensor=Boards(path,['GPU-A'],300)
        self.assertEqual(sensor.quality[0]['duplicates'],2)
        self.assertAlmostEqual(sensor.measure(0,200000000)['energy_J'],20)

    def test_evidence(self):
        startup_path=self.point.parent/'activation.json'
        lines='Decode batch, cuda graph: True\n'+'\n'.join(
            f'[TP{i}] Decode graph replay: worker={role} key_size=1 (bs) mode=TARGET_VERIFY raw_bs=1'
            for role in gate.ROLES for i in range(4))
        for arm,log in [('off',''),('on',startup())]:
            startup_path.write_text(json.dumps(gate.activation(log,arm,1)))
            gate.evidence(self.point,lines,arm,{})
            observed={}
            offline.metric_details(self.point,{'gpus':list('abcd')},observed)
            self.assertTrue(observed['original_gate_valid'])
            self.assertEqual(observed['target_raw_batch_rank0'],{'1':1})
            path=self.point/'evidence.json'
            value=json.loads(path.read_text())
            del value['rank_replays']['3']
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                offline.metric_details(self.point,{'gpus':list('abcd')},{})

    def test_log_samples(self):
        log=(b'Decode batch, #running-req: 2, accept len: 2.50, accept rate: 0.53, '
             b'gen throughput (token/s): 310.12, #queue-req: 1, cuda graph: True\n')
        (self.point.parent/'server.log').write_bytes(b'warm\n'+log+log)
        values=offline.log_data(self.point,dict(log_begin=5,log_end=5+len(log)))
        self.assertEqual(values['log_accept_length_p50'],2.5)
        self.assertEqual(values['log_accept_rate_n'],1)
        self.assertEqual(values['log_gen_tok_s_p50'],310.12)

    def test_failure_inventory(self):
        (self.point/'requests.jsonl').write_text(json.dumps(dict(
            id='x',phase='window',error='TimeoutError',tokens=2))+'\n{"id":')
        row=offline.qc_record(self.point.parents[1],'quick-on/report_c1')
        self.assertEqual(row['timeouts'],1)
        self.assertIsNone(row['unaccounted_ids'])
        self.assertTrue(row['errors_in_log'])
