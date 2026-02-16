
import torch
from torch import tensor, device
import torch.fx as fx
from torch._dynamo.testing import rand_strided
from math import inf
import torch._inductor.inductor_prims

import torch._dynamo.config
import torch._inductor.config
import torch._functorch.config
import torch.fx.experimental._config


torch._functorch.config.unlift_effect_tokens = True
torch._functorch.config.debug_partitioner = True



isolate_fails_code_str = None



# torch version: 2.5.1+cu121
# torch cuda version: 12.1
# torch git version: a8d6afb511a69687bbb2b7e88a3cf67917e1697e


# CUDA Info: 
# nvcc not found
# GPU Hardware Info: 
# NVIDIA GeForce RTX 3060 Ti : 1 


from torch.nn import *
class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    
    
    def forward(self, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15):
        sub = torch.ops.aten.sub.Tensor(primals_10, primals_11);  primals_10 = None
        mul = torch.ops.aten.mul.Tensor(primals_1, sub)
        add = torch.ops.aten.add.Tensor(primals_11, mul);  primals_11 = mul = None
        add_1 = torch.ops.aten.add.Tensor(primals_12, add);  primals_12 = add = None
        mean = torch.ops.aten.mean.default(primals_13);  primals_13 = None
        mean_1 = torch.ops.aten.mean.default(primals_14);  primals_14 = None
        mean_2 = torch.ops.aten.mean.default(primals_15);  primals_15 = None
        mean_3 = torch.ops.aten.mean.default(primals_2);  primals_2 = None
        mean_4 = torch.ops.aten.mean.default(primals_1)
        mean_5 = torch.ops.aten.mean.default(primals_3);  primals_3 = None
        mean_6 = torch.ops.aten.mean.default(primals_4);  primals_4 = None
        mean_7 = torch.ops.aten.mean.default(primals_5);  primals_5 = None
        mean_8 = torch.ops.aten.mean.default(primals_6);  primals_6 = None
        mean_9 = torch.ops.aten.mean.default(primals_7);  primals_7 = None
        mean_10 = torch.ops.aten.mean.default(primals_8);  primals_8 = None
        mean_11 = torch.ops.aten.mean.default(primals_9);  primals_9 = None
        return (add_1, mean, mean_1, mean_2, mean_3, mean_4, mean_5, mean_6, mean_7, mean_8, mean_9, mean_10, mean_11, primals_1, sub)
        
def load_args(reader):
    buf0 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf0, (2, 132, 1), is_leaf=True)  # primals_1
    buf1 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf1, (2, 132, 1), is_leaf=True)  # primals_2
    buf2 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf2, (2, 132, 1), is_leaf=True)  # primals_3
    buf3 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf3, (2, 132, 1), is_leaf=True)  # primals_4
    buf4 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf4, (2, 132, 1), is_leaf=True)  # primals_5
    buf5 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf5, (2, 132, 1), is_leaf=True)  # primals_6
    buf6 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf6, (2, 132, 1), is_leaf=True)  # primals_7
    buf7 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf7, (2, 132, 1), is_leaf=True)  # primals_8
    buf8 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf8, (2, 132, 1), is_leaf=True)  # primals_9
    buf9 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf9, (2, 132, 256), dtype=torch.bfloat16, is_leaf=True)  # primals_10
    buf10 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf10, (2, 132, 256), dtype=torch.bfloat16, is_leaf=True)  # primals_11
    buf11 = reader.storage(None, 270336, device=device(type='cuda', index=0))
    reader.tensor(buf11, (2, 132, 256), is_leaf=True)  # primals_12
    buf12 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf12, (2, 132, 1), is_leaf=True)  # primals_13
    buf13 = reader.storage(None, 528, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf13, (2, 132, 1), dtype=torch.bfloat16, is_leaf=True)  # primals_14
    buf14 = reader.storage(None, 528, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf14, (2, 132, 1), dtype=torch.bfloat16, is_leaf=True)  # primals_15
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)