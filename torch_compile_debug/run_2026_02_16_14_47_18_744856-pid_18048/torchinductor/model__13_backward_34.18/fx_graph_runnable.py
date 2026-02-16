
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

    
    
    def forward(self, primals_1, sub, tangents_1):
        convert_element_type = torch.ops.prims.convert_element_type.default(tangents_1, torch.bfloat16)
        mul_1 = torch.ops.aten.mul.Tensor(tangents_1, primals_1);  primals_1 = None
        mul_2 = torch.ops.aten.mul.Tensor(tangents_1, sub);  sub = None
        sum_1 = torch.ops.aten.sum.dim_IntList(mul_2, [2], True, dtype = torch.float32);  mul_2 = None
        convert_element_type_1 = torch.ops.prims.convert_element_type.default(mul_1, torch.bfloat16);  mul_1 = None
        neg = torch.ops.aten.neg.default(convert_element_type_1)
        add_2 = torch.ops.aten.add.Tensor(convert_element_type, neg);  convert_element_type = neg = None
        return (sum_1, None, None, None, None, None, None, None, None, convert_element_type_1, add_2, tangents_1, None, None, None)
        
def load_args(reader):
    buf0 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf0, (2, 132, 1), is_leaf=True)  # primals_1
    buf1 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf1, (2, 132, 256), dtype=torch.bfloat16, is_leaf=True)  # sub
    buf2 = reader.storage(None, 270336, device=device(type='cuda', index=0))
    reader.tensor(buf2, (2, 132, 256), is_leaf=True)  # tangents_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)