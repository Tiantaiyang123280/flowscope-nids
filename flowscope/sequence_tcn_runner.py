import torch
from threadpoolctl import threadpool_limits
from .sequence_tcn_focus import run
if __name__=='__main__':
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    with threadpool_limits(limits=4):run()
