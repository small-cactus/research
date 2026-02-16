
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

    
    
    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1):
        var_mean = torch.ops.aten.var_mean.correction(arg0_1, [2], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt = torch.ops.aten.rsqrt.default(add);  add = None
        sub = torch.ops.aten.sub.Tensor(arg0_1, getitem_1);  arg0_1 = getitem_1 = None
        mul = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, arg1_1);  mul = arg1_1 = None
        add_1 = torch.ops.aten.add.Tensor(mul_1, arg2_1);  mul_1 = arg2_1 = None
        convert_element_type = torch.ops.prims.convert_element_type.default(arg3_1, torch.bfloat16);  arg3_1 = None
        convert_element_type_1 = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16);  add_1 = None
        permute = torch.ops.aten.permute.default(convert_element_type, [1, 0]);  convert_element_type = None
        view = torch.ops.aten.view.default(convert_element_type_1, [264, 256]);  convert_element_type_1 = None
        mm = torch.ops.aten.mm.default(view, permute);  view = permute = None
        view_1 = torch.ops.aten.view.default(mm, [2, 132, 4096]);  mm = None
        convert_element_type_4 = torch.ops.prims.convert_element_type.default(view_1, torch.float32);  view_1 = None
        amax = torch.ops.aten.amax.default(convert_element_type_4, [-1], True)
        sub_1 = torch.ops.aten.sub.Tensor(convert_element_type_4, amax);  convert_element_type_4 = amax = None
        exp = torch.ops.aten.exp.default(sub_1)
        sum_1 = torch.ops.aten.sum.dim_IntList(exp, [-1], True);  exp = None
        log = torch.ops.aten.log.default(sum_1);  sum_1 = None
        sub_2 = torch.ops.aten.sub.Tensor(sub_1, log);  sub_1 = log = None
        slice_2 = torch.ops.aten.slice.Tensor(arg4_1, 1, 1, 9223372036854775807);  arg4_1 = None
        slice_4 = torch.ops.aten.slice.Tensor(sub_2, 1, 0, -1);  sub_2 = None
        unsqueeze = torch.ops.aten.unsqueeze.default(slice_2, -1);  slice_2 = None
        gather = torch.ops.aten.gather.default(slice_4, -1, unsqueeze);  slice_4 = unsqueeze = None
        squeeze = torch.ops.aten.squeeze.dim(gather, -1);  gather = None
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(squeeze, -1);  squeeze = None
        neg = torch.ops.aten.neg.default(unsqueeze_1);  unsqueeze_1 = None
        full = torch.ops.aten.full.default([2, 132, 1], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        slice_7 = torch.ops.aten.slice.Tensor(full, 1, 1, 9223372036854775807)
        copy = torch.ops.aten.copy.default(slice_7, neg);  slice_7 = neg = None
        slice_10 = torch.ops.aten.slice.Tensor(full, 1, 1, 9223372036854775807);  slice_10 = None
        slice_scatter_1 = torch.ops.aten.slice_scatter.default(full, copy, 1, 1, 9223372036854775807);  full = copy = None
        mul_2 = torch.ops.aten.mul.Tensor(slice_scatter_1, 0.05)
        slice_15 = torch.ops.aten.slice.Tensor(mul_2, 1, 1, 9223372036854775807)
        slice_18 = torch.ops.aten.slice.Tensor(mul_2, 1, 0, -1)
        mul_3 = torch.ops.aten.mul.Tensor(slice_18, 0.95);  slice_18 = None
        add_2 = torch.ops.aten.add.Tensor(slice_15, mul_3);  slice_15 = mul_3 = None
        slice_21 = torch.ops.aten.slice.Tensor(mul_2, 1, 1, 9223372036854775807)
        copy_1 = torch.ops.aten.copy.default(slice_21, add_2);  slice_21 = add_2 = None
        slice_24 = torch.ops.aten.slice.Tensor(mul_2, 1, 1, 9223372036854775807);  slice_24 = None
        slice_scatter_4 = torch.ops.aten.slice_scatter.default(mul_2, copy_1, 1, 1, 9223372036854775807);  mul_2 = copy_1 = None
        slice_35 = torch.ops.aten.slice.Tensor(slice_scatter_4, 1, 0, -2)
        mul_4 = torch.ops.aten.mul.Tensor(slice_35, 0.9025);  slice_35 = None
        slice_38 = torch.ops.aten.slice.Tensor(slice_scatter_4, 1, 2, 9223372036854775807)
        add_3 = torch.ops.aten.add.Tensor(slice_38, mul_4);  slice_38 = mul_4 = None
        slice_44 = torch.ops.aten.slice.Tensor(slice_scatter_4, 1, 2, 9223372036854775807)
        copy_2 = torch.ops.aten.copy.default(slice_44, add_3);  slice_44 = add_3 = None
        slice_47 = torch.ops.aten.slice.Tensor(slice_scatter_4, 1, 2, 9223372036854775807);  slice_47 = None
        slice_scatter_7 = torch.ops.aten.slice_scatter.default(slice_scatter_4, copy_2, 1, 2, 9223372036854775807);  slice_scatter_4 = copy_2 = None
        slice_58 = torch.ops.aten.slice.Tensor(slice_scatter_7, 1, 0, -4)
        mul_5 = torch.ops.aten.mul.Tensor(slice_58, 0.81450625);  slice_58 = None
        slice_61 = torch.ops.aten.slice.Tensor(slice_scatter_7, 1, 4, 9223372036854775807)
        add_4 = torch.ops.aten.add.Tensor(slice_61, mul_5);  slice_61 = mul_5 = None
        slice_67 = torch.ops.aten.slice.Tensor(slice_scatter_7, 1, 4, 9223372036854775807)
        copy_3 = torch.ops.aten.copy.default(slice_67, add_4);  slice_67 = add_4 = None
        slice_70 = torch.ops.aten.slice.Tensor(slice_scatter_7, 1, 4, 9223372036854775807);  slice_70 = None
        slice_scatter_10 = torch.ops.aten.slice_scatter.default(slice_scatter_7, copy_3, 1, 4, 9223372036854775807);  slice_scatter_7 = copy_3 = None
        slice_81 = torch.ops.aten.slice.Tensor(slice_scatter_10, 1, 0, -8)
        mul_6 = torch.ops.aten.mul.Tensor(slice_81, 0.6634204312890625);  slice_81 = None
        slice_84 = torch.ops.aten.slice.Tensor(slice_scatter_10, 1, 8, 9223372036854775807)
        add_5 = torch.ops.aten.add.Tensor(slice_84, mul_6);  slice_84 = mul_6 = None
        slice_90 = torch.ops.aten.slice.Tensor(slice_scatter_10, 1, 8, 9223372036854775807)
        copy_4 = torch.ops.aten.copy.default(slice_90, add_5);  slice_90 = add_5 = None
        slice_93 = torch.ops.aten.slice.Tensor(slice_scatter_10, 1, 8, 9223372036854775807);  slice_93 = None
        slice_scatter_13 = torch.ops.aten.slice_scatter.default(slice_scatter_10, copy_4, 1, 8, 9223372036854775807);  slice_scatter_10 = copy_4 = None
        slice_104 = torch.ops.aten.slice.Tensor(slice_scatter_13, 1, 0, -16)
        mul_7 = torch.ops.aten.mul.Tensor(slice_104, 0.44012666865176564);  slice_104 = None
        slice_107 = torch.ops.aten.slice.Tensor(slice_scatter_13, 1, 16, 9223372036854775807)
        add_6 = torch.ops.aten.add.Tensor(slice_107, mul_7);  slice_107 = mul_7 = None
        slice_113 = torch.ops.aten.slice.Tensor(slice_scatter_13, 1, 16, 9223372036854775807)
        copy_5 = torch.ops.aten.copy.default(slice_113, add_6);  slice_113 = add_6 = None
        slice_116 = torch.ops.aten.slice.Tensor(slice_scatter_13, 1, 16, 9223372036854775807);  slice_116 = None
        slice_scatter_16 = torch.ops.aten.slice_scatter.default(slice_scatter_13, copy_5, 1, 16, 9223372036854775807);  slice_scatter_13 = copy_5 = None
        slice_127 = torch.ops.aten.slice.Tensor(slice_scatter_16, 1, 0, -32)
        mul_8 = torch.ops.aten.mul.Tensor(slice_127, 0.19371148445850112);  slice_127 = None
        slice_130 = torch.ops.aten.slice.Tensor(slice_scatter_16, 1, 32, 9223372036854775807)
        add_7 = torch.ops.aten.add.Tensor(slice_130, mul_8);  slice_130 = mul_8 = None
        slice_136 = torch.ops.aten.slice.Tensor(slice_scatter_16, 1, 32, 9223372036854775807)
        copy_6 = torch.ops.aten.copy.default(slice_136, add_7);  slice_136 = add_7 = None
        slice_139 = torch.ops.aten.slice.Tensor(slice_scatter_16, 1, 32, 9223372036854775807);  slice_139 = None
        slice_scatter_19 = torch.ops.aten.slice_scatter.default(slice_scatter_16, copy_6, 1, 32, 9223372036854775807);  slice_scatter_16 = copy_6 = None
        slice_150 = torch.ops.aten.slice.Tensor(slice_scatter_19, 1, 0, -64)
        mul_9 = torch.ops.aten.mul.Tensor(slice_150, 0.037524139211116116);  slice_150 = None
        slice_153 = torch.ops.aten.slice.Tensor(slice_scatter_19, 1, 64, 9223372036854775807)
        add_8 = torch.ops.aten.add.Tensor(slice_153, mul_9);  slice_153 = mul_9 = None
        slice_159 = torch.ops.aten.slice.Tensor(slice_scatter_19, 1, 64, 9223372036854775807)
        copy_7 = torch.ops.aten.copy.default(slice_159, add_8);  slice_159 = add_8 = None
        slice_162 = torch.ops.aten.slice.Tensor(slice_scatter_19, 1, 64, 9223372036854775807);  slice_162 = None
        slice_scatter_22 = torch.ops.aten.slice_scatter.default(slice_scatter_19, copy_7, 1, 64, 9223372036854775807);  slice_scatter_19 = copy_7 = None
        slice_173 = torch.ops.aten.slice.Tensor(slice_scatter_22, 1, 0, -128)
        mul_10 = torch.ops.aten.mul.Tensor(slice_173, 0.001408061023535222);  slice_173 = None
        slice_176 = torch.ops.aten.slice.Tensor(slice_scatter_22, 1, 128, 9223372036854775807)
        add_9 = torch.ops.aten.add.Tensor(slice_176, mul_10);  slice_176 = mul_10 = None
        slice_182 = torch.ops.aten.slice.Tensor(slice_scatter_22, 1, 128, 9223372036854775807)
        copy_8 = torch.ops.aten.copy.default(slice_182, add_9);  slice_182 = add_9 = None
        slice_185 = torch.ops.aten.slice.Tensor(slice_scatter_22, 1, 128, 9223372036854775807);  slice_185 = None
        slice_scatter_25 = torch.ops.aten.slice_scatter.default(slice_scatter_22, copy_8, 1, 128, 9223372036854775807);  slice_scatter_22 = copy_8 = None
        sub_3 = torch.ops.aten.sub.Tensor(slice_scatter_1, slice_scatter_25);  slice_scatter_25 = None
        mul_11 = torch.ops.aten.mul.Tensor(sub_3, 0.5);  sub_3 = None
        sigmoid = torch.ops.aten.sigmoid.default(mul_11);  mul_11 = None
        return (sigmoid, slice_scatter_1)
        
def load_args(reader):
    buf0 = reader.storage(None, 270336, device=device(type='cuda', index=0))
    reader.tensor(buf0, (2, 132, 256), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf1, (256,), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf2, (256,), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf3, (4096, 256), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 2112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf4, (2, 132), dtype=torch.int64, is_leaf=True)  # arg4_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)