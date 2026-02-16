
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

    
    
    def forward(self, primals_1, primals_2):
        sub = torch.ops.aten.sub.Tensor(primals_1, primals_2)
        mul = torch.ops.aten.mul.Tensor(sub, sub);  sub = None
        mean = torch.ops.aten.mean.dim(mul, [-1], True);  mul = None
        mul_1 = torch.ops.aten.mul.Tensor(primals_1, primals_1)
        mean_1 = torch.ops.aten.mean.dim(mul_1, [-1], True);  mul_1 = None
        return (mean_1, mean, primals_1, primals_2)
        
def load_args(reader):
    buf0 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf0, (2, 132, 256), dtype=torch.bfloat16, is_leaf=True)  # primals_1
    buf1 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf1, (2, 132, 256), dtype=torch.bfloat16, is_leaf=True)  # primals_2
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)