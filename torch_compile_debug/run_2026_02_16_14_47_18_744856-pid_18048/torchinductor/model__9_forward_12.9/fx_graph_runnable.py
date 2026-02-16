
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

    
    
    def forward(self, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6):
        var_mean = torch.ops.aten.var_mean.correction(primals_1, [2], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt = torch.ops.aten.rsqrt.default(add);  add = None
        sub = torch.ops.aten.sub.Tensor(primals_1, getitem_1)
        mul = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, primals_2);  mul = None
        add_1 = torch.ops.aten.add.Tensor(mul_1, primals_3);  mul_1 = primals_3 = None
        convert_element_type = torch.ops.prims.convert_element_type.default(primals_4, torch.bfloat16);  primals_4 = None
        convert_element_type_1 = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16)
        permute = torch.ops.aten.permute.default(convert_element_type, [1, 0]);  convert_element_type = None
        view = torch.ops.aten.view.default(convert_element_type_1, [264, 256]);  convert_element_type_1 = None
        mm = torch.ops.aten.mm.default(view, permute)
        view_1 = torch.ops.aten.view.default(mm, [2, 132, 768]);  mm = None
        split = torch.ops.aten.split.Tensor(view_1, 256, -1);  view_1 = None
        getitem_2 = split[0]
        getitem_3 = split[1]
        getitem_4 = split[2];  split = None
        view_2 = torch.ops.aten.view.default(getitem_2, [2, 132, 8, 32]);  getitem_2 = None
        permute_1 = torch.ops.aten.permute.default(view_2, [0, 2, 1, 3]);  view_2 = None
        view_3 = torch.ops.aten.view.default(getitem_3, [2, 132, 8, 32]);  getitem_3 = None
        permute_2 = torch.ops.aten.permute.default(view_3, [0, 2, 1, 3]);  view_3 = None
        view_4 = torch.ops.aten.view.default(getitem_4, [2, 132, 8, 32]);  getitem_4 = None
        permute_3 = torch.ops.aten.permute.default(view_4, [0, 2, 1, 3]);  view_4 = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_1, permute_2, permute_3, None, True, 0.1, True)
        getitem_5 = _scaled_dot_product_efficient_attention[0]
        getitem_6 = _scaled_dot_product_efficient_attention[1]
        getitem_7 = _scaled_dot_product_efficient_attention[2]
        getitem_8 = _scaled_dot_product_efficient_attention[3];  _scaled_dot_product_efficient_attention = None
        permute_4 = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3])
        view_5 = torch.ops.aten.view.default(permute_4, [2, 132, 256]);  permute_4 = None
        convert_element_type_4 = torch.ops.prims.convert_element_type.default(primals_5, torch.bfloat16);  primals_5 = None
        permute_5 = torch.ops.aten.permute.default(convert_element_type_4, [1, 0]);  convert_element_type_4 = None
        view_6 = torch.ops.aten.view.default(view_5, [264, 256]);  view_5 = None
        mm_1 = torch.ops.aten.mm.default(view_6, permute_5);  view_6 = None
        view_7 = torch.ops.aten.view.default(mm_1, [2, 132, 256]);  mm_1 = None
        inductor_seeds_default = torch.ops.prims.inductor_seeds.default(1, device(type='cuda', index=0))
        inductor_lookup_seed_default = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 0);  inductor_seeds_default = None
        inductor_random_default = torch.ops.prims.inductor_random.default([2, 132, 256], inductor_lookup_seed_default, 'rand');  inductor_lookup_seed_default = None
        convert_element_type_default = torch.ops.prims.convert_element_type.default(inductor_random_default, torch.bfloat16);  inductor_random_default = None
        gt = torch.ops.aten.gt.Scalar(convert_element_type_default, 0.1);  convert_element_type_default = None
        mul_2 = torch.ops.aten.mul.Tensor(gt, view_7);  view_7 = None
        mul_3 = torch.ops.aten.mul.Tensor(mul_2, 1.1111111111111112);  mul_2 = None
        convert_element_type_7 = torch.ops.prims.convert_element_type.default(primals_6, torch.bfloat16);  primals_6 = None
        convert_element_type_8 = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16)
        permute_6 = torch.ops.aten.permute.default(convert_element_type_7, [1, 0]);  convert_element_type_7 = None
        view_8 = torch.ops.aten.view.default(convert_element_type_8, [264, 256]);  convert_element_type_8 = None
        mm_2 = torch.ops.aten.mm.default(view_8, permute_6)
        view_9 = torch.ops.aten.view.default(mm_2, [2, 132, 256]);  mm_2 = None
        full_default = torch.ops.aten.full.default([2, 1, 1], 1.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_1 = torch.ops.aten.full.default([2, 1, 1], 1.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_2 = torch.ops.aten.full.default([2, 1, 1], 1.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_3 = torch.ops.aten.full.default([2, 1, 1], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_4 = torch.ops.aten.full.default([2, 1, 1], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_9 = torch.ops.aten.permute.default(permute_6, [1, 0]);  permute_6 = None
        permute_13 = torch.ops.aten.permute.default(permute_5, [1, 0]);  permute_5 = None
        permute_21 = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        return (mul_3, view_9, full_default, full_default_1, full_default_2, full_default_3, full_default_4, add_1, primals_1, primals_2, getitem_1, rsqrt, view, permute_1, permute_2, permute_3, getitem_5, getitem_6, getitem_7, getitem_8, gt, view_8, permute_9, permute_13, permute_21)
        
def load_args(reader):
    buf0 = reader.storage(None, 270336, device=device(type='cuda', index=0))
    reader.tensor(buf0, (2, 132, 256), is_leaf=True)  # primals_1
    buf1 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf1, (256,), is_leaf=True)  # primals_2
    buf2 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf2, (256,), is_leaf=True)  # primals_3
    buf3 = reader.storage(None, 786432, device=device(type='cuda', index=0))
    reader.tensor(buf3, (768, 256), is_leaf=True)  # primals_4
    buf4 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf4, (256, 256), is_leaf=True)  # primals_5
    buf5 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf5, (256, 256), is_leaf=True)  # primals_6
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)