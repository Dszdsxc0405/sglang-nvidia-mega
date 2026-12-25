# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""One TP4 communicator before weight acquisition."""
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import socket


def test(rank,port):
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl',init_method=f'tcp://127.0.0.1:{port}',rank=rank,world_size=4)
    try:
        tensor=torch.full((1024,),rank+1,device='cuda')
        dist.all_reduce(tensor)
        assert torch.all(tensor==10).item()
        print('nccl OK',rank,torch.cuda.nccl.version(),flush=True)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    mp.spawn(test,args=(port,),nprocs=4)
