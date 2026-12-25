# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess

from tokenizers import Tokenizer
from integration.replay import load_plan


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, payload, verify):
    if verify:
        if path.read_bytes()!=payload:
            raise ValueError('checksum changed '+str(path))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp')
        tmp.write_bytes(payload)
        tmp.replace(path)


def prepare(verify):
    cfg=json.loads(Path('configs/workloads.json').read_text())
    path=Path(os.environ['DATA_ROOT'])/'test.jsonl'
    source=json.loads(Path('manifests/sources.json').read_text())
    assert sha(path)==source['gsm']['file_sha256']
    subprocess.run(['sha256sum','-c','SHA256SUMS','--quiet'],cwd='workloads',check=True)
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows)==1319 and all(r['question'] and '####' in r['answer'] for r in rows)
    plans={}
    for name,file in cfg['trace'].items():
        plan=load_plan(Path('workloads')/name/file,cfg['context'])
        plans[name]=plan.metadata()
        plans[name]['source']=str(plan.source.relative_to(Path.cwd()))
    machines=['b300'] if os.environ['MACHINE']=='b300' else ['h100','b300']
    for machine in machines:
        model=Path(os.environ['H_MODEL' if machine=='h100' else 'MODEL_PATH'])
        manifest=json.loads(Path('manifests/'+('h100' if machine=='h100' else 'model')+'.json').read_text())
        if machine=='b300':
            from transformers import PreTrainedTokenizerFast
            chat=PreTrainedTokenizerFast.from_pretrained(str(model),local_files_only=True)
        target=Path('manifests')/machine
        tokenizer=Tokenizer.from_file(str(model/'tokenizer.json'))
        template=(model/'chat_template.jinja').read_text() if machine=='b300' else json.loads(
            (model/'tokenizer_config.json').read_text())['chat_template']
        meta=dict(config=cfg,revision=manifest.get('sha',manifest.get('revision')),
                  tokenizer=sha(model/'tokenizer.json'),template=hashlib.sha256(template.encode()).hexdigest(),
                  data=sha(path),raw=len(rows),invalid=0,workloads={})
        def save(name,items):
            payload=''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in items).encode()
            dest=target/(name+'.jsonl')
            write(dest,payload,verify)
            lengths=Counter(i['prompt'] for i in items)
            meta['workloads'][name]=dict(count=len(items),lengths=lengths,sha256=sha(dest),
                excluded=len(rows)-len(items) if name.startswith(('gsm','report','small')) else 0)
        shots=''.join(f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for r in rows[:cfg['shots']])
        questions=[]
        for i,r in enumerate(rows[:cfg['gsm_count']]):
            prompt=shots+f"Question: {r['question']}\nAnswer:"
            length=len(tokenizer.encode(prompt).ids)
            if machine=='b300':
                messages=[{'role':'user','content':prompt}]
                length=len(chat.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                                   thinking=False))
            questions.append(dict(id=f'gsm-{i}',text=prompt,prompt=length,
                answer=r['answer'].split('####')[-1].strip(),output=cfg['gsm_output']))
        save('gsm8k_200',questions)
        meta['shots_test_overlap']=list(range(cfg['shots']))
        available=list(range(cfg['gsm_count'],len(rows)))
        random.Random(cfg['seed']).shuffle(available)
        for name,length,count in [('report_c1',cfg['report_input'],cfg['report_count'])]+[
                (f'small_{n}',n,cfg['small_per_length']) for n in cfg['small_lengths']]:
            items=[]
            for i in range(count):
                start=available.pop()
                text=rows[start]['question']
                ids_used=[start]
                cursor=start
                while True:
                    text+=f"\n{rows[cursor]['answer']}\n"
                    cursor=(cursor+1)%len(rows)
                    ids_used.append(cursor)
                    text+=rows[cursor]['question']
                    ids=tokenizer.encode(text,add_special_tokens=False).ids
                    if len(ids)>=length:
                        break
                items.append(dict(id=f'{name}-{i}',source=ids_used,input_ids=ids[:length],
                                  prompt=length,trim=len(ids)-length,output=cfg['output']))
            save(name,items)
        for name,plan in plans.items():
            save(name,[dict(id=name+'-'+r['request_id'],**r) for r in plan['requests']])
            meta[name]={k:v for k,v in plan.items() if k!='requests'}
        if machine=='b300':
            meta['chat_mode']='thinking=False / user, generation prompt'
            meta['reserved_trace_ids']=[1000,66535]
            if tokenizer.get_vocab_size()<=66535:
                raise ValueError('trace token id range')
        write(target/'index.json',json.dumps(meta,indent=2,ensure_ascii=False).encode(),verify)
        print(machine,meta['revision'],sha(target/'index.json'),{k:v['count'] for k,v in meta['workloads'].items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    prepare(parser.parse_args().verify)
