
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

    
    
    def forward(self, primals_1, primals_2, getitem_1, rsqrt, view, addmm, view_2, gt, view_4, permute_5, permute_7, permute_11, tangents_1, tangents_2):
        view_6 = torch.ops.aten.view.default(tangents_2, [264, 256]);  tangents_2 = None
        permute_3 = torch.ops.aten.permute.default(view_6, [1, 0])
        mm_1 = torch.ops.aten.mm.default(permute_3, view_4);  permute_3 = view_4 = None
        permute_4 = torch.ops.aten.permute.default(mm_1, [1, 0]);  mm_1 = None
        mm_2 = torch.ops.aten.mm.default(view_6, permute_5);  view_6 = permute_5 = None
        view_7 = torch.ops.aten.view.default(mm_2, [2, 132, 256]);  mm_2 = None
        permute_6 = torch.ops.aten.permute.default(permute_4, [1, 0]);  permute_4 = None
        convert_element_type_21 = torch.ops.prims.convert_element_type.default(view_7, torch.float32);  view_7 = None
        convert_element_type_22 = torch.ops.prims.convert_element_type.default(permute_6, torch.float32);  permute_6 = None
        convert_element_type_23 = torch.ops.prims.convert_element_type.default(gt, torch.bfloat16);  gt = None
        mul_7 = torch.ops.aten.mul.Tensor(convert_element_type_23, 1.1111111111111112);  convert_element_type_23 = None
        mul_8 = torch.ops.aten.mul.Tensor(tangents_1, mul_7);  tangents_1 = mul_7 = None
        view_8 = torch.ops.aten.view.default(mul_8, [264, 256]);  mul_8 = None
        mm_3 = torch.ops.aten.mm.default(view_8, permute_7);  permute_7 = None
        permute_8 = torch.ops.aten.permute.default(view_8, [1, 0])
        mm_4 = torch.ops.aten.mm.default(permute_8, view_2);  permute_8 = view_2 = None
        permute_9 = torch.ops.aten.permute.default(mm_4, [1, 0]);  mm_4 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(view_8, [0], True, dtype = torch.float32);  view_8 = None
        view_9 = torch.ops.aten.view.default(sum_1, [256]);  sum_1 = None
        permute_10 = torch.ops.aten.permute.default(permute_9, [1, 0]);  permute_9 = None
        view_10 = torch.ops.aten.view.default(mm_3, [2, 132, 256]);  mm_3 = None
        convert_element_type_29 = torch.ops.prims.convert_element_type.default(permute_10, torch.float32);  permute_10 = None
        convert_element_type_default_1 = torch.ops.prims.convert_element_type.default(view_9, torch.float32);  view_9 = None
        convert_element_type_31 = torch.ops.prims.convert_element_type.default(view_10, torch.float32);  view_10 = None
        view_1 = torch.ops.aten.view.default(addmm, [2, 132, 256]);  addmm = None
        convert_element_type_32 = torch.ops.prims.convert_element_type.default(view_1, torch.float32);  view_1 = None
        mul_9 = torch.ops.aten.mul.Tensor(convert_element_type_32, 0.7071067811865476)
        erf_1 = torch.ops.aten.erf.default(mul_9);  mul_9 = None
        add_3 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_10 = torch.ops.aten.mul.Tensor(add_3, 0.5);  add_3 = None
        mul_11 = torch.ops.aten.mul.Tensor(convert_element_type_32, convert_element_type_32)
        mul_12 = torch.ops.aten.mul.Tensor(mul_11, -0.5);  mul_11 = None
        exp = torch.ops.aten.exp.default(mul_12);  mul_12 = None
        mul_13 = torch.ops.aten.mul.Tensor(exp, 0.3989422804014327);  exp = None
        mul_14 = torch.ops.aten.mul.Tensor(convert_element_type_32, mul_13);  convert_element_type_32 = mul_13 = None
        add_4 = torch.ops.aten.add.Tensor(mul_10, mul_14);  mul_10 = mul_14 = None
        mul_15 = torch.ops.aten.mul.Tensor(convert_element_type_31, add_4);  convert_element_type_31 = add_4 = None
        convert_element_type_33 = torch.ops.prims.convert_element_type.default(mul_15, torch.bfloat16);  mul_15 = None
        view_11 = torch.ops.aten.view.default(convert_element_type_33, [264, 256]);  convert_element_type_33 = None
        mm_5 = torch.ops.aten.mm.default(view_11, permute_11);  permute_11 = None
        permute_12 = torch.ops.aten.permute.default(view_11, [1, 0])
        mm_6 = torch.ops.aten.mm.default(permute_12, view);  permute_12 = view = None
        permute_13 = torch.ops.aten.permute.default(mm_6, [1, 0]);  mm_6 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(view_11, [0], True, dtype = torch.float32);  view_11 = None
        view_12 = torch.ops.aten.view.default(sum_2, [256]);  sum_2 = None
        permute_14 = torch.ops.aten.permute.default(permute_13, [1, 0]);  permute_13 = None
        view_13 = torch.ops.aten.view.default(mm_5, [2, 132, 256]);  mm_5 = None
        convert_element_type_39 = torch.ops.prims.convert_element_type.default(view_13, torch.float32);  view_13 = None
        add_5 = torch.ops.aten.add.Tensor(convert_element_type_21, convert_element_type_39);  convert_element_type_21 = convert_element_type_39 = None
        convert_element_type_40 = torch.ops.prims.convert_element_type.default(permute_14, torch.float32);  permute_14 = None
        convert_element_type_default = torch.ops.prims.convert_element_type.default(view_12, torch.float32);  view_12 = None
        sub_1 = torch.ops.aten.sub.Tensor(primals_1, getitem_1);  primals_1 = getitem_1 = None
        mul_16 = torch.ops.aten.mul.Tensor(sub_1, rsqrt);  sub_1 = None
        mul_17 = torch.ops.aten.mul.Tensor(add_5, primals_2);  primals_2 = None
        mul_18 = torch.ops.aten.mul.Tensor(mul_17, 256)
        sum_3 = torch.ops.aten.sum.dim_IntList(mul_17, [2], True)
        mul_19 = torch.ops.aten.mul.Tensor(mul_17, mul_16);  mul_17 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(mul_19, [2], True);  mul_19 = None
        mul_20 = torch.ops.aten.mul.Tensor(mul_16, sum_4);  sum_4 = None
        sub_2 = torch.ops.aten.sub.Tensor(mul_18, sum_3);  mul_18 = sum_3 = None
        sub_3 = torch.ops.aten.sub.Tensor(sub_2, mul_20);  sub_2 = mul_20 = None
        div = torch.ops.aten.div.Tensor(rsqrt, 256);  rsqrt = None
        mul_21 = torch.ops.aten.mul.Tensor(div, sub_3);  div = sub_3 = None
        mul_22 = torch.ops.aten.mul.Tensor(add_5, mul_16);  mul_16 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(mul_22, [0, 1]);  mul_22 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(add_5, [0, 1]);  add_5 = None
        return (mul_21, sum_5, sum_6, convert_element_type_40, convert_element_type_default, convert_element_type_29, convert_element_type_default_1, convert_element_type_22)
        
def load_args(reader):
    buf0 = reader.storage(None, 270336, device=device(type='cuda', index=0))
    reader.tensor(buf0, (2, 132, 256), is_leaf=True)  # primals_1
    buf1 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf1, (256,), is_leaf=True)  # primals_2
    buf2 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf2, (2, 132, 1), is_leaf=True)  # getitem_1
    buf3 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf3, (2, 132, 1), is_leaf=True)  # rsqrt
    buf4 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf4, (264, 256), dtype=torch.bfloat16, is_leaf=True)  # view
    buf5 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf5, (264, 256), dtype=torch.bfloat16, is_leaf=True)  # addmm
    buf6 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf6, (264, 256), dtype=torch.bfloat16, is_leaf=True)  # view_2
    buf7 = reader.storage(None, 67584, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf7, (2, 132, 256), dtype=torch.bool, is_leaf=True)  # gt
    buf8 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf8, (264, 256), dtype=torch.bfloat16, is_leaf=True)  # view_4
    buf9 = reader.storage(None, 131072, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf9, (256, 256), dtype=torch.bfloat16, is_leaf=True)  # permute_5
    buf10 = reader.storage(None, 131072, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf10, (256, 256), dtype=torch.bfloat16, is_leaf=True)  # permute_7
    buf11 = reader.storage(None, 131072, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf11, (256, 256), dtype=torch.bfloat16, is_leaf=True)  # permute_11
    buf12 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf12, (2, 132, 256), dtype=torch.bfloat16, is_leaf=True)  # tangents_1
    buf13 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf13, (2, 132, 256), dtype=torch.bfloat16, is_leaf=True)  # tangents_2
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)