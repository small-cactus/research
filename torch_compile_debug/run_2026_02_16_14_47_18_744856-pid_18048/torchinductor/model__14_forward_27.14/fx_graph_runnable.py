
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

    
    
    def forward(self, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8):
        var_mean = torch.ops.aten.var_mean.correction(primals_1, [2], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt = torch.ops.aten.rsqrt.default(add);  add = None
        sub = torch.ops.aten.sub.Tensor(primals_1, getitem_1)
        mul = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, primals_2);  mul = None
        add_1 = torch.ops.aten.add.Tensor(mul_1, primals_3);  mul_1 = primals_3 = None
        convert_element_type = torch.ops.prims.convert_element_type.default(primals_5, torch.bfloat16);  primals_5 = None
        convert_element_type_1 = torch.ops.prims.convert_element_type.default(primals_4, torch.bfloat16);  primals_4 = None
        convert_element_type_2 = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16)
        view = torch.ops.aten.view.default(convert_element_type_2, [264, 256]);  convert_element_type_2 = None
        permute = torch.ops.aten.permute.default(convert_element_type_1, [1, 0]);  convert_element_type_1 = None
        addmm = torch.ops.aten.addmm.default(convert_element_type, view, permute);  convert_element_type = None
        view_1 = torch.ops.aten.view.default(addmm, [2, 132, 256])
        convert_element_type_6 = torch.ops.prims.convert_element_type.default(view_1, torch.float32);  view_1 = None
        mul_2 = torch.ops.aten.mul.Tensor(convert_element_type_6, 0.5)
        mul_3 = torch.ops.aten.mul.Tensor(convert_element_type_6, 0.7071067811865476);  convert_element_type_6 = None
        erf = torch.ops.aten.erf.default(mul_3);  mul_3 = None
        add_2 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_4 = torch.ops.aten.mul.Tensor(mul_2, add_2);  mul_2 = add_2 = None
        convert_element_type_7 = torch.ops.prims.convert_element_type.default(mul_4, torch.bfloat16);  mul_4 = None
        convert_element_type_8 = torch.ops.prims.convert_element_type.default(primals_7, torch.bfloat16);  primals_7 = None
        convert_element_type_9 = torch.ops.prims.convert_element_type.default(primals_6, torch.bfloat16);  primals_6 = None
        view_2 = torch.ops.aten.view.default(convert_element_type_7, [264, 256]);  convert_element_type_7 = None
        permute_1 = torch.ops.aten.permute.default(convert_element_type_9, [1, 0]);  convert_element_type_9 = None
        addmm_1 = torch.ops.aten.addmm.default(convert_element_type_8, view_2, permute_1);  convert_element_type_8 = None
        view_3 = torch.ops.aten.view.default(addmm_1, [2, 132, 256]);  addmm_1 = None
        inductor_seeds_default = torch.ops.prims.inductor_seeds.default(1, device(type='cuda', index=0))
        inductor_lookup_seed_default = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 0);  inductor_seeds_default = None
        inductor_random_default = torch.ops.prims.inductor_random.default([2, 132, 256], inductor_lookup_seed_default, 'rand');  inductor_lookup_seed_default = None
        convert_element_type_default_2 = torch.ops.prims.convert_element_type.default(inductor_random_default, torch.bfloat16);  inductor_random_default = None
        gt = torch.ops.aten.gt.Scalar(convert_element_type_default_2, 0.1);  convert_element_type_default_2 = None
        mul_5 = torch.ops.aten.mul.Tensor(gt, view_3);  view_3 = None
        mul_6 = torch.ops.aten.mul.Tensor(mul_5, 1.1111111111111112);  mul_5 = None
        convert_element_type_13 = torch.ops.prims.convert_element_type.default(primals_8, torch.bfloat16);  primals_8 = None
        convert_element_type_14 = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16);  add_1 = None
        permute_2 = torch.ops.aten.permute.default(convert_element_type_13, [1, 0]);  convert_element_type_13 = None
        view_4 = torch.ops.aten.view.default(convert_element_type_14, [264, 256]);  convert_element_type_14 = None
        mm = torch.ops.aten.mm.default(view_4, permute_2)
        view_5 = torch.ops.aten.view.default(mm, [2, 132, 256]);  mm = None
        full_default = torch.ops.aten.full.default([2, 1, 1], 1.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_1 = torch.ops.aten.full.default([2, 1, 1], 1.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_2 = torch.ops.aten.full.default([2, 1, 1], 1.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_3 = torch.ops.aten.full.default([2, 1, 1], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_4 = torch.ops.aten.full.default([2, 1, 1], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_5 = torch.ops.aten.permute.default(permute_2, [1, 0]);  permute_2 = None
        permute_7 = torch.ops.aten.permute.default(permute_1, [1, 0]);  permute_1 = None
        permute_11 = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        return (mul_6, view_5, full_default, full_default_1, full_default_2, full_default_3, full_default_4, primals_1, primals_2, getitem_1, rsqrt, view, addmm, view_2, gt, view_4, permute_5, permute_7, permute_11)
        
def load_args(reader):
    buf0 = reader.storage(None, 270336, device=device(type='cuda', index=0))
    reader.tensor(buf0, (2, 132, 256), is_leaf=True)  # primals_1
    buf1 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf1, (256,), is_leaf=True)  # primals_2
    buf2 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf2, (256,), is_leaf=True)  # primals_3
    buf3 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf3, (256, 256), is_leaf=True)  # primals_4
    buf4 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf4, (256,), is_leaf=True)  # primals_5
    buf5 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf5, (256, 256), is_leaf=True)  # primals_6
    buf6 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf6, (256,), is_leaf=True)  # primals_7
    buf7 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf7, (256, 256), is_leaf=True)  # primals_8
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)