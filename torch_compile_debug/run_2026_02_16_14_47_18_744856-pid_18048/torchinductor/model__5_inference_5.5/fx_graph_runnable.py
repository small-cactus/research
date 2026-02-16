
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

    
    
    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1):
        sub = torch.ops.aten.sub.Tensor(arg9_1, arg10_1);  arg9_1 = None
        mul = torch.ops.aten.mul.Tensor(arg0_1, sub);  sub = None
        add = torch.ops.aten.add.Tensor(arg10_1, mul);  arg10_1 = mul = None
        add_1 = torch.ops.aten.add.Tensor(arg11_1, add);  arg11_1 = add = None
        mean = torch.ops.aten.mean.default(arg12_1)
        mean_1 = torch.ops.aten.mean.default(arg13_1)
        mean_2 = torch.ops.aten.mean.default(arg14_1)
        mean_3 = torch.ops.aten.mean.default(arg1_1)
        mean_4 = torch.ops.aten.mean.default(arg0_1)
        mean_5 = torch.ops.aten.mean.default(arg2_1)
        mean_6 = torch.ops.aten.mean.default(arg3_1)
        mean_7 = torch.ops.aten.mean.default(arg4_1)
        mean_8 = torch.ops.aten.mean.default(arg5_1)
        mean_9 = torch.ops.aten.mean.default(arg6_1)
        mean_10 = torch.ops.aten.mean.default(arg7_1)
        mean_11 = torch.ops.aten.mean.default(arg8_1)
        return (add_1, mean, mean_1, mean_2, mean_3, mean_4, mean_5, mean_6, mean_7, mean_8, mean_9, mean_10, mean_11, arg12_1, arg13_1, arg14_1, arg1_1, arg0_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1)
        
def load_args(reader):
    buf0 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf0, (2, 132, 1), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf1, (2, 132, 1), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf2, (2, 132, 1), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf3, (2, 132, 1), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf4, (2, 132, 1), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf5, (2, 132, 1), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf6, (2, 132, 1), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf7, (2, 132, 1), is_leaf=True)  # arg7_1
    buf8 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf8, (2, 132, 1), is_leaf=True)  # arg8_1
    buf9 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf9, (2, 132, 256), dtype=torch.bfloat16, is_leaf=True)  # arg9_1
    buf10 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf10, (2, 132, 256), dtype=torch.bfloat16, is_leaf=True)  # arg10_1
    buf11 = reader.storage(None, 270336, device=device(type='cuda', index=0))
    reader.tensor(buf11, (2, 132, 256), is_leaf=True)  # arg11_1
    buf12 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf12, (2, 132, 1), is_leaf=True)  # arg12_1
    buf13 = reader.storage(None, 528, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf13, (2, 132, 1), dtype=torch.bfloat16, is_leaf=True)  # arg13_1
    buf14 = reader.storage(None, 528, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf14, (2, 132, 1), dtype=torch.bfloat16, is_leaf=True)  # arg14_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)