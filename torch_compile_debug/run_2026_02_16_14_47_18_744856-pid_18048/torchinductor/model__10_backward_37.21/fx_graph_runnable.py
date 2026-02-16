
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

    
    
    def forward(self, primals_1, primals_2, tangents_1, tangents_2):
        expand = torch.ops.aten.expand.default(tangents_1, [2, 132, 256]);  tangents_1 = None
        div = torch.ops.aten.div.Scalar(expand, 256);  expand = None
        mul_2 = torch.ops.aten.mul.Tensor(div, primals_1);  div = None
        add = torch.ops.aten.add.Tensor(mul_2, mul_2);  mul_2 = None
        expand_1 = torch.ops.aten.expand.default(tangents_2, [2, 132, 256]);  tangents_2 = None
        div_1 = torch.ops.aten.div.Scalar(expand_1, 256);  expand_1 = None
        sub = torch.ops.aten.sub.Tensor(primals_1, primals_2);  primals_1 = primals_2 = None
        mul_4 = torch.ops.aten.mul.Tensor(div_1, sub);  div_1 = sub = None
        add_1 = torch.ops.aten.add.Tensor(mul_4, mul_4);  mul_4 = None
        neg = torch.ops.aten.neg.default(add_1)
        add_2 = torch.ops.aten.add.Tensor(add, add_1);  add = add_1 = None
        return (add_2, neg)
        
def load_args(reader):
    buf0 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf0, (2, 132, 256), dtype=torch.bfloat16, is_leaf=True)  # primals_1
    buf1 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf1, (2, 132, 256), dtype=torch.bfloat16, is_leaf=True)  # primals_2
    buf2 = reader.storage(None, 528, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf2, (2, 132, 1), dtype=torch.bfloat16, is_leaf=True)  # tangents_1
    buf3 = reader.storage(None, 528, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf3, (2, 132, 1), dtype=torch.bfloat16, is_leaf=True)  # tangents_2
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)