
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

    
    
    def forward(self, primals_1, primals_2, getitem_1, rsqrt, view, permute_1, permute_2, permute_3, getitem_5, getitem_6, getitem_7, getitem_8, gt, view_8, permute_9, permute_13, permute_21, tangents_1, tangents_2, tangents_3):
        view_10 = torch.ops.aten.view.default(tangents_2, [264, 256]);  tangents_2 = None
        permute_7 = torch.ops.aten.permute.default(view_10, [1, 0])
        mm_3 = torch.ops.aten.mm.default(permute_7, view_8);  permute_7 = view_8 = None
        permute_8 = torch.ops.aten.permute.default(mm_3, [1, 0]);  mm_3 = None
        mm_4 = torch.ops.aten.mm.default(view_10, permute_9);  view_10 = permute_9 = None
        view_11 = torch.ops.aten.view.default(mm_4, [2, 132, 256]);  mm_4 = None
        permute_10 = torch.ops.aten.permute.default(permute_8, [1, 0]);  permute_8 = None
        convert_element_type_15 = torch.ops.prims.convert_element_type.default(view_11, torch.float32);  view_11 = None
        add_2 = torch.ops.aten.add.Tensor(tangents_3, convert_element_type_15);  tangents_3 = convert_element_type_15 = None
        convert_element_type_16 = torch.ops.prims.convert_element_type.default(permute_10, torch.float32);  permute_10 = None
        convert_element_type_17 = torch.ops.prims.convert_element_type.default(gt, torch.bfloat16);  gt = None
        mul_4 = torch.ops.aten.mul.Tensor(convert_element_type_17, 1.1111111111111112);  convert_element_type_17 = None
        mul_5 = torch.ops.aten.mul.Tensor(tangents_1, mul_4);  tangents_1 = mul_4 = None
        view_12 = torch.ops.aten.view.default(mul_5, [264, 256]);  mul_5 = None
        permute_11 = torch.ops.aten.permute.default(view_12, [1, 0])
        permute_4 = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3])
        view_5 = torch.ops.aten.view.default(permute_4, [2, 132, 256]);  permute_4 = None
        view_6 = torch.ops.aten.view.default(view_5, [264, 256]);  view_5 = None
        mm_5 = torch.ops.aten.mm.default(permute_11, view_6);  permute_11 = view_6 = None
        permute_12 = torch.ops.aten.permute.default(mm_5, [1, 0]);  mm_5 = None
        mm_6 = torch.ops.aten.mm.default(view_12, permute_13);  view_12 = permute_13 = None
        view_13 = torch.ops.aten.view.default(mm_6, [2, 132, 256]);  mm_6 = None
        permute_14 = torch.ops.aten.permute.default(permute_12, [1, 0]);  permute_12 = None
        convert_element_type_22 = torch.ops.prims.convert_element_type.default(permute_14, torch.float32);  permute_14 = None
        view_14 = torch.ops.aten.view.default(view_13, [2, 132, 8, 32]);  view_13 = None
        permute_15 = torch.ops.aten.permute.default(view_14, [0, 2, 1, 3]);  view_14 = None
        _scaled_dot_product_efficient_attention_backward = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_15, permute_1, permute_2, permute_3, None, getitem_5, getitem_6, getitem_7, getitem_8, 0.1, [True, True, True, False], True);  permute_15 = permute_1 = permute_2 = permute_3 = getitem_5 = getitem_6 = getitem_7 = getitem_8 = None
        getitem_9 = _scaled_dot_product_efficient_attention_backward[0]
        getitem_10 = _scaled_dot_product_efficient_attention_backward[1]
        getitem_11 = _scaled_dot_product_efficient_attention_backward[2];  _scaled_dot_product_efficient_attention_backward = None
        permute_16 = torch.ops.aten.permute.default(getitem_11, [0, 2, 1, 3]);  getitem_11 = None
        view_15 = torch.ops.aten.view.default(permute_16, [2, 132, 256]);  permute_16 = None
        permute_17 = torch.ops.aten.permute.default(getitem_10, [0, 2, 1, 3]);  getitem_10 = None
        view_16 = torch.ops.aten.view.default(permute_17, [2, 132, 256]);  permute_17 = None
        permute_18 = torch.ops.aten.permute.default(getitem_9, [0, 2, 1, 3]);  getitem_9 = None
        view_17 = torch.ops.aten.view.default(permute_18, [2, 132, 256]);  permute_18 = None
        cat = torch.ops.aten.cat.default([view_17, view_16, view_15], 2);  view_17 = view_16 = view_15 = None
        view_18 = torch.ops.aten.view.default(cat, [264, 768]);  cat = None
        permute_19 = torch.ops.aten.permute.default(view_18, [1, 0])
        mm_7 = torch.ops.aten.mm.default(permute_19, view);  permute_19 = view = None
        permute_20 = torch.ops.aten.permute.default(mm_7, [1, 0]);  mm_7 = None
        mm_8 = torch.ops.aten.mm.default(view_18, permute_21);  view_18 = permute_21 = None
        view_19 = torch.ops.aten.view.default(mm_8, [2, 132, 256]);  mm_8 = None
        permute_22 = torch.ops.aten.permute.default(permute_20, [1, 0]);  permute_20 = None
        convert_element_type_27 = torch.ops.prims.convert_element_type.default(view_19, torch.float32);  view_19 = None
        add_3 = torch.ops.aten.add.Tensor(add_2, convert_element_type_27);  add_2 = convert_element_type_27 = None
        convert_element_type_28 = torch.ops.prims.convert_element_type.default(permute_22, torch.float32);  permute_22 = None
        sub_1 = torch.ops.aten.sub.Tensor(primals_1, getitem_1);  primals_1 = getitem_1 = None
        mul_6 = torch.ops.aten.mul.Tensor(sub_1, rsqrt);  sub_1 = None
        mul_7 = torch.ops.aten.mul.Tensor(add_3, primals_2);  primals_2 = None
        mul_8 = torch.ops.aten.mul.Tensor(mul_7, 256)
        sum_1 = torch.ops.aten.sum.dim_IntList(mul_7, [2], True)
        mul_9 = torch.ops.aten.mul.Tensor(mul_7, mul_6);  mul_7 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(mul_9, [2], True);  mul_9 = None
        mul_10 = torch.ops.aten.mul.Tensor(mul_6, sum_2);  sum_2 = None
        sub_2 = torch.ops.aten.sub.Tensor(mul_8, sum_1);  mul_8 = sum_1 = None
        sub_3 = torch.ops.aten.sub.Tensor(sub_2, mul_10);  sub_2 = mul_10 = None
        div = torch.ops.aten.div.Tensor(rsqrt, 256);  rsqrt = None
        mul_11 = torch.ops.aten.mul.Tensor(div, sub_3);  div = sub_3 = None
        mul_12 = torch.ops.aten.mul.Tensor(add_3, mul_6);  mul_6 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(mul_12, [0, 1]);  mul_12 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(add_3, [0, 1]);  add_3 = None
        return (mul_11, sum_3, sum_4, convert_element_type_28, convert_element_type_22, convert_element_type_16)
        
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
    buf5 = reader.storage(None, 405504, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf5, (2, 8, 132, 32), (101376, 32, 768, 1), dtype=torch.bfloat16, is_leaf=True)  # permute_1
    reader.tensor(buf5, (2, 8, 132, 32), (101376, 32, 768, 1), dtype=torch.bfloat16, storage_offset=256, is_leaf=True)  # permute_2
    reader.tensor(buf5, (2, 8, 132, 32), (101376, 32, 768, 1), dtype=torch.bfloat16, storage_offset=512, is_leaf=True)  # permute_3
    buf6 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf6, (2, 8, 132, 32), (33792, 32, 256, 1), dtype=torch.bfloat16, is_leaf=True)  # getitem_5
    buf7 = reader.storage(None, 10240, device=device(type='cuda', index=0))
    reader.tensor(buf7, (2, 8, 160), is_leaf=True)  # getitem_6
    buf8 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf8, (), dtype=torch.int64, is_leaf=True)  # getitem_7
    buf9 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf9, (), dtype=torch.int64, is_leaf=True)  # getitem_8
    buf10 = reader.storage(None, 67584, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf10, (2, 132, 256), dtype=torch.bool, is_leaf=True)  # gt
    buf11 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf11, (264, 256), dtype=torch.bfloat16, is_leaf=True)  # view_8
    buf12 = reader.storage(None, 131072, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf12, (256, 256), dtype=torch.bfloat16, is_leaf=True)  # permute_9
    buf13 = reader.storage(None, 131072, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf13, (256, 256), dtype=torch.bfloat16, is_leaf=True)  # permute_13
    buf14 = reader.storage(None, 393216, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf14, (768, 256), dtype=torch.bfloat16, is_leaf=True)  # permute_21
    buf15 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf15, (2, 132, 256), dtype=torch.bfloat16, is_leaf=True)  # tangents_1
    buf16 = reader.storage(None, 135168, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf16, (2, 132, 256), dtype=torch.bfloat16, is_leaf=True)  # tangents_2
    buf17 = reader.storage(None, 270336, device=device(type='cuda', index=0))
    reader.tensor(buf17, (2, 132, 256), is_leaf=True)  # tangents_3
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)