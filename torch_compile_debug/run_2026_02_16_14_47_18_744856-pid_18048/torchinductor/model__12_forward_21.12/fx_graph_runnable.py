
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
        empty = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute = torch.ops.aten.permute.default(empty, [0, 1, 2]);  empty = None
        empty_1 = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_1 = torch.ops.aten.permute.default(empty_1, [0, 1, 2]);  empty_1 = None
        empty_2 = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_2 = torch.ops.aten.permute.default(empty_2, [0, 1, 2]);  empty_2 = None
        empty_3 = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_3 = torch.ops.aten.permute.default(empty_3, [0, 1, 2]);  empty_3 = None
        empty_4 = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_4 = torch.ops.aten.permute.default(empty_4, [0, 1, 2]);  empty_4 = None
        empty_5 = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_5 = torch.ops.aten.permute.default(empty_5, [0, 1, 2]);  empty_5 = None
        empty_6 = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_6 = torch.ops.aten.permute.default(empty_6, [0, 1, 2]);  empty_6 = None
        empty_7 = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_7 = torch.ops.aten.permute.default(empty_7, [0, 1, 2]);  empty_7 = None
        empty_8 = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_8 = torch.ops.aten.permute.default(empty_8, [0, 1, 2]);  empty_8 = None
        exp = torch.ops.aten.exp.default(primals_2)
        clamp_min = torch.ops.aten.clamp_min.default(exp, 1e-06);  exp = None
        slice_2 = torch.ops.aten.slice.Tensor(primals_1, 1, 0, 1)
        slice_5 = torch.ops.aten.slice.Tensor(primals_3, 1, 0, 1)
        slice_8 = torch.ops.aten.slice.Tensor(primals_4, 1, 0, 1)
        div = torch.ops.aten.div.Tensor(slice_2, clamp_min);  slice_2 = None
        mul = torch.ops.aten.mul.Tensor(primals_5, 0.95);  primals_5 = None
        mul_1 = torch.ops.aten.mul.Tensor(slice_5, 0.05);  slice_5 = None
        add = torch.ops.aten.add.Tensor(mul, mul_1);  mul = mul_1 = None
        mul_2 = torch.ops.aten.mul.Tensor(primals_6, 0.95);  primals_6 = None
        mul_3 = torch.ops.aten.mul.Tensor(div, 0.05)
        add_1 = torch.ops.aten.add.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
        sub = torch.ops.aten.sub.Tensor(div, 1.0)
        mul_4 = torch.ops.aten.mul.Tensor(primals_7, 0.95);  primals_7 = None
        mul_5 = torch.ops.aten.mul.Tensor(sub, sub)
        mul_6 = torch.ops.aten.mul.Tensor(mul_5, 0.05);  mul_5 = None
        add_2 = torch.ops.aten.add.Tensor(mul_4, mul_6);  mul_4 = mul_6 = None
        clamp_min_1 = torch.ops.aten.clamp_min.default(add_2, 0.0)
        sub_1 = torch.ops.aten.sub.Tensor(add_1, 1.5)
        mul_7 = torch.ops.aten.mul.Tensor(sub_1, 4.0);  sub_1 = None
        sub_2 = torch.ops.aten.sub.Tensor(clamp_min_1, 0.1)
        mul_8 = torch.ops.aten.mul.Tensor(sub_2, 2.0);  sub_2 = None
        add_3 = torch.ops.aten.add.Tensor(mul_7, mul_8);  mul_7 = mul_8 = None
        sigmoid = torch.ops.aten.sigmoid.default(add_3);  add_3 = None
        mul_9 = torch.ops.aten.mul.Tensor(sigmoid, 0.25)
        add_4 = torch.ops.aten.add.Tensor(mul_9, 0.01);  mul_9 = None
        add_5 = torch.ops.aten.add.Tensor(primals_8, add_4);  add_4 = None
        add_6 = torch.ops.aten.add.Tensor(add_5, clamp_min)
        clamp_min_2 = torch.ops.aten.clamp_min.default(add_6, 1e-06);  add_6 = None
        div_1 = torch.ops.aten.div.Tensor(add_5, clamp_min_2);  clamp_min_2 = None
        mul_10 = torch.ops.aten.mul.Tensor(add, slice_8);  slice_8 = None
        mul_11 = torch.ops.aten.mul.Tensor(mul_10, sub);  mul_10 = sub = None
        mul_12 = torch.ops.aten.mul.Tensor(mul_11, 0.02);  mul_11 = None
        add_7 = torch.ops.aten.add.Tensor(primals_2, mul_12);  mul_12 = None
        clamp_min_3 = torch.ops.aten.clamp_min.default(add_7, -8.0);  add_7 = None
        clamp_max = torch.ops.aten.clamp_max.default(clamp_min_3, 8.0);  clamp_min_3 = None
        exp_1 = torch.ops.aten.exp.default(clamp_max)
        sub_3 = torch.ops.aten.sub.Tensor(1.0, div_1)
        mul_13 = torch.ops.aten.mul.Tensor(sub_3, add_5);  sub_3 = add_5 = None
        clamp_min_4 = torch.ops.aten.clamp_min.default(mul_13, 1e-06);  mul_13 = None
        slice_11 = torch.ops.aten.slice.Tensor(permute, 1, 0, 1)
        copy = torch.ops.aten.copy.default(slice_11, div_1);  slice_11 = div_1 = None
        slice_scatter_1 = torch.ops.aten.slice_scatter.default(permute, copy, 1, 0, 1);  permute = copy = None
        slice_22 = torch.ops.aten.slice.Tensor(permute_1, 1, 0, 1)
        copy_1 = torch.ops.aten.copy.default(slice_22, div);  slice_22 = None
        slice_scatter_4 = torch.ops.aten.slice_scatter.default(permute_1, copy_1, 1, 0, 1);  permute_1 = copy_1 = None
        slice_33 = torch.ops.aten.slice.Tensor(permute_2, 1, 0, 1)
        copy_2 = torch.ops.aten.copy.default(slice_33, sigmoid);  slice_33 = None
        slice_scatter_7 = torch.ops.aten.slice_scatter.default(permute_2, copy_2, 1, 0, 1);  permute_2 = copy_2 = None
        slice_44 = torch.ops.aten.slice.Tensor(permute_3, 1, 0, 1)
        copy_3 = torch.ops.aten.copy.default(slice_44, clamp_min);  slice_44 = clamp_min = None
        slice_scatter_10 = torch.ops.aten.slice_scatter.default(permute_3, copy_3, 1, 0, 1);  permute_3 = copy_3 = None
        slice_55 = torch.ops.aten.slice.Tensor(permute_4, 1, 0, 1)
        copy_4 = torch.ops.aten.copy.default(slice_55, exp_1);  slice_55 = None
        slice_scatter_13 = torch.ops.aten.slice_scatter.default(permute_4, copy_4, 1, 0, 1);  permute_4 = copy_4 = None
        slice_66 = torch.ops.aten.slice.Tensor(permute_5, 1, 0, 1)
        copy_5 = torch.ops.aten.copy.default(slice_66, clamp_min_4);  slice_66 = None
        slice_scatter_16 = torch.ops.aten.slice_scatter.default(permute_5, copy_5, 1, 0, 1);  permute_5 = copy_5 = None
        slice_77 = torch.ops.aten.slice.Tensor(permute_6, 1, 0, 1)
        copy_6 = torch.ops.aten.copy.default(slice_77, add_1);  slice_77 = None
        slice_scatter_19 = torch.ops.aten.slice_scatter.default(permute_6, copy_6, 1, 0, 1);  permute_6 = copy_6 = None
        slice_88 = torch.ops.aten.slice.Tensor(permute_7, 1, 0, 1)
        copy_7 = torch.ops.aten.copy.default(slice_88, clamp_min_1);  slice_88 = None
        slice_scatter_22 = torch.ops.aten.slice_scatter.default(permute_7, copy_7, 1, 0, 1);  permute_7 = copy_7 = None
        slice_99 = torch.ops.aten.slice.Tensor(permute_8, 1, 0, 1)
        copy_8 = torch.ops.aten.copy.default(slice_99, add);  slice_99 = None
        slice_scatter_25 = torch.ops.aten.slice_scatter.default(permute_8, copy_8, 1, 0, 1);  permute_8 = copy_8 = None
        clamp_min_5 = torch.ops.aten.clamp_min.default(exp_1, 1e-06);  exp_1 = None
        slice_110 = torch.ops.aten.slice.Tensor(primals_1, 1, 1, 2)
        slice_113 = torch.ops.aten.slice.Tensor(primals_3, 1, 1, 2)
        slice_116 = torch.ops.aten.slice.Tensor(primals_4, 1, 1, 2)
        div_2 = torch.ops.aten.div.Tensor(slice_110, clamp_min_5);  slice_110 = None
        mul_14 = torch.ops.aten.mul.Tensor(add, 0.95)
        mul_15 = torch.ops.aten.mul.Tensor(slice_113, 0.05);  slice_113 = None
        add_8 = torch.ops.aten.add.Tensor(mul_14, mul_15);  mul_14 = mul_15 = None
        mul_16 = torch.ops.aten.mul.Tensor(add_1, 0.95);  add_1 = None
        mul_17 = torch.ops.aten.mul.Tensor(div_2, 0.05)
        add_9 = torch.ops.aten.add.Tensor(mul_16, mul_17);  mul_16 = mul_17 = None
        sub_4 = torch.ops.aten.sub.Tensor(div_2, 1.0)
        mul_18 = torch.ops.aten.mul.Tensor(clamp_min_1, 0.95);  clamp_min_1 = None
        mul_19 = torch.ops.aten.mul.Tensor(sub_4, sub_4)
        mul_20 = torch.ops.aten.mul.Tensor(mul_19, 0.05);  mul_19 = None
        add_10 = torch.ops.aten.add.Tensor(mul_18, mul_20);  mul_18 = mul_20 = None
        clamp_min_6 = torch.ops.aten.clamp_min.default(add_10, 0.0)
        sub_5 = torch.ops.aten.sub.Tensor(add_9, 1.5)
        mul_21 = torch.ops.aten.mul.Tensor(sub_5, 4.0);  sub_5 = None
        sub_6 = torch.ops.aten.sub.Tensor(clamp_min_6, 0.1)
        mul_22 = torch.ops.aten.mul.Tensor(sub_6, 2.0);  sub_6 = None
        add_11 = torch.ops.aten.add.Tensor(mul_21, mul_22);  mul_21 = mul_22 = None
        sigmoid_1 = torch.ops.aten.sigmoid.default(add_11);  add_11 = None
        mul_23 = torch.ops.aten.mul.Tensor(sigmoid_1, 0.25)
        add_12 = torch.ops.aten.add.Tensor(mul_23, 0.01);  mul_23 = None
        add_13 = torch.ops.aten.add.Tensor(clamp_min_4, add_12);  clamp_min_4 = add_12 = None
        add_14 = torch.ops.aten.add.Tensor(add_13, clamp_min_5)
        clamp_min_7 = torch.ops.aten.clamp_min.default(add_14, 1e-06);  add_14 = None
        div_3 = torch.ops.aten.div.Tensor(add_13, clamp_min_7);  clamp_min_7 = None
        mul_24 = torch.ops.aten.mul.Tensor(add_8, slice_116);  slice_116 = None
        mul_25 = torch.ops.aten.mul.Tensor(mul_24, sub_4);  mul_24 = sub_4 = None
        mul_26 = torch.ops.aten.mul.Tensor(mul_25, 0.02);  mul_25 = None
        add_15 = torch.ops.aten.add.Tensor(clamp_max, mul_26);  clamp_max = mul_26 = None
        clamp_min_8 = torch.ops.aten.clamp_min.default(add_15, -8.0)
        clamp_max_1 = torch.ops.aten.clamp_max.default(clamp_min_8, 8.0);  clamp_min_8 = None
        exp_3 = torch.ops.aten.exp.default(clamp_max_1)
        sub_7 = torch.ops.aten.sub.Tensor(1.0, div_3)
        mul_27 = torch.ops.aten.mul.Tensor(sub_7, add_13);  sub_7 = None
        clamp_min_9 = torch.ops.aten.clamp_min.default(mul_27, 1e-06);  mul_27 = None
        slice_122 = torch.ops.aten.slice.Tensor(slice_scatter_1, 1, 1, 2)
        copy_9 = torch.ops.aten.copy.default(slice_122, div_3);  slice_122 = div_3 = None
        slice_scatter_28 = torch.ops.aten.slice_scatter.default(slice_scatter_1, copy_9, 1, 1, 2);  slice_scatter_1 = copy_9 = None
        slice_136 = torch.ops.aten.slice.Tensor(slice_scatter_4, 1, 1, 2)
        copy_10 = torch.ops.aten.copy.default(slice_136, div_2);  slice_136 = None
        slice_scatter_31 = torch.ops.aten.slice_scatter.default(slice_scatter_4, copy_10, 1, 1, 2);  slice_scatter_4 = copy_10 = None
        slice_150 = torch.ops.aten.slice.Tensor(slice_scatter_7, 1, 1, 2)
        copy_11 = torch.ops.aten.copy.default(slice_150, sigmoid_1);  slice_150 = None
        slice_scatter_34 = torch.ops.aten.slice_scatter.default(slice_scatter_7, copy_11, 1, 1, 2);  slice_scatter_7 = copy_11 = None
        slice_164 = torch.ops.aten.slice.Tensor(slice_scatter_10, 1, 1, 2)
        copy_12 = torch.ops.aten.copy.default(slice_164, clamp_min_5);  slice_164 = None
        slice_scatter_37 = torch.ops.aten.slice_scatter.default(slice_scatter_10, copy_12, 1, 1, 2);  slice_scatter_10 = copy_12 = None
        slice_178 = torch.ops.aten.slice.Tensor(slice_scatter_13, 1, 1, 2)
        copy_13 = torch.ops.aten.copy.default(slice_178, exp_3);  slice_178 = None
        slice_scatter_40 = torch.ops.aten.slice_scatter.default(slice_scatter_13, copy_13, 1, 1, 2);  slice_scatter_13 = copy_13 = None
        slice_192 = torch.ops.aten.slice.Tensor(slice_scatter_16, 1, 1, 2)
        copy_14 = torch.ops.aten.copy.default(slice_192, clamp_min_9);  slice_192 = None
        slice_scatter_43 = torch.ops.aten.slice_scatter.default(slice_scatter_16, copy_14, 1, 1, 2);  slice_scatter_16 = copy_14 = None
        slice_206 = torch.ops.aten.slice.Tensor(slice_scatter_19, 1, 1, 2)
        copy_15 = torch.ops.aten.copy.default(slice_206, add_9);  slice_206 = None
        slice_scatter_46 = torch.ops.aten.slice_scatter.default(slice_scatter_19, copy_15, 1, 1, 2);  slice_scatter_19 = copy_15 = None
        slice_220 = torch.ops.aten.slice.Tensor(slice_scatter_22, 1, 1, 2)
        copy_16 = torch.ops.aten.copy.default(slice_220, clamp_min_6);  slice_220 = None
        slice_scatter_49 = torch.ops.aten.slice_scatter.default(slice_scatter_22, copy_16, 1, 1, 2);  slice_scatter_22 = copy_16 = None
        slice_234 = torch.ops.aten.slice.Tensor(slice_scatter_25, 1, 1, 2)
        copy_17 = torch.ops.aten.copy.default(slice_234, add_8);  slice_234 = None
        slice_scatter_52 = torch.ops.aten.slice_scatter.default(slice_scatter_25, copy_17, 1, 1, 2);  slice_scatter_25 = copy_17 = None
        clamp_min_10 = torch.ops.aten.clamp_min.default(exp_3, 1e-06)
        slice_245 = torch.ops.aten.slice.Tensor(primals_1, 1, 2, 3)
        slice_248 = torch.ops.aten.slice.Tensor(primals_3, 1, 2, 3)
        slice_251 = torch.ops.aten.slice.Tensor(primals_4, 1, 2, 3)
        div_4 = torch.ops.aten.div.Tensor(slice_245, clamp_min_10);  slice_245 = None
        mul_28 = torch.ops.aten.mul.Tensor(add_8, 0.95)
        mul_29 = torch.ops.aten.mul.Tensor(slice_248, 0.05);  slice_248 = None
        add_16 = torch.ops.aten.add.Tensor(mul_28, mul_29);  mul_28 = mul_29 = None
        mul_30 = torch.ops.aten.mul.Tensor(add_9, 0.95);  add_9 = None
        mul_31 = torch.ops.aten.mul.Tensor(div_4, 0.05)
        add_17 = torch.ops.aten.add.Tensor(mul_30, mul_31);  mul_30 = mul_31 = None
        sub_8 = torch.ops.aten.sub.Tensor(div_4, 1.0)
        mul_32 = torch.ops.aten.mul.Tensor(clamp_min_6, 0.95);  clamp_min_6 = None
        mul_33 = torch.ops.aten.mul.Tensor(sub_8, sub_8)
        mul_34 = torch.ops.aten.mul.Tensor(mul_33, 0.05);  mul_33 = None
        add_18 = torch.ops.aten.add.Tensor(mul_32, mul_34);  mul_32 = mul_34 = None
        clamp_min_11 = torch.ops.aten.clamp_min.default(add_18, 0.0)
        sub_9 = torch.ops.aten.sub.Tensor(add_17, 1.5)
        mul_35 = torch.ops.aten.mul.Tensor(sub_9, 4.0);  sub_9 = None
        sub_10 = torch.ops.aten.sub.Tensor(clamp_min_11, 0.1)
        mul_36 = torch.ops.aten.mul.Tensor(sub_10, 2.0);  sub_10 = None
        add_19 = torch.ops.aten.add.Tensor(mul_35, mul_36);  mul_35 = mul_36 = None
        sigmoid_2 = torch.ops.aten.sigmoid.default(add_19);  add_19 = None
        mul_37 = torch.ops.aten.mul.Tensor(sigmoid_2, 0.25)
        add_20 = torch.ops.aten.add.Tensor(mul_37, 0.01);  mul_37 = None
        add_21 = torch.ops.aten.add.Tensor(clamp_min_9, add_20);  clamp_min_9 = add_20 = None
        add_22 = torch.ops.aten.add.Tensor(add_21, clamp_min_10)
        clamp_min_12 = torch.ops.aten.clamp_min.default(add_22, 1e-06);  add_22 = None
        div_5 = torch.ops.aten.div.Tensor(add_21, clamp_min_12);  clamp_min_12 = None
        mul_38 = torch.ops.aten.mul.Tensor(add_16, slice_251);  slice_251 = None
        mul_39 = torch.ops.aten.mul.Tensor(mul_38, sub_8);  mul_38 = sub_8 = None
        mul_40 = torch.ops.aten.mul.Tensor(mul_39, 0.02);  mul_39 = None
        add_23 = torch.ops.aten.add.Tensor(clamp_max_1, mul_40);  clamp_max_1 = mul_40 = None
        clamp_min_13 = torch.ops.aten.clamp_min.default(add_23, -8.0)
        clamp_max_2 = torch.ops.aten.clamp_max.default(clamp_min_13, 8.0);  clamp_min_13 = None
        exp_5 = torch.ops.aten.exp.default(clamp_max_2)
        sub_11 = torch.ops.aten.sub.Tensor(1.0, div_5)
        mul_41 = torch.ops.aten.mul.Tensor(sub_11, add_21);  sub_11 = None
        clamp_min_14 = torch.ops.aten.clamp_min.default(mul_41, 1e-06);  mul_41 = None
        slice_257 = torch.ops.aten.slice.Tensor(slice_scatter_28, 1, 2, 3)
        copy_18 = torch.ops.aten.copy.default(slice_257, div_5);  slice_257 = div_5 = None
        slice_scatter_55 = torch.ops.aten.slice_scatter.default(slice_scatter_28, copy_18, 1, 2, 3);  slice_scatter_28 = copy_18 = None
        slice_271 = torch.ops.aten.slice.Tensor(slice_scatter_31, 1, 2, 3)
        copy_19 = torch.ops.aten.copy.default(slice_271, div_4);  slice_271 = None
        slice_scatter_58 = torch.ops.aten.slice_scatter.default(slice_scatter_31, copy_19, 1, 2, 3);  slice_scatter_31 = copy_19 = None
        slice_285 = torch.ops.aten.slice.Tensor(slice_scatter_34, 1, 2, 3)
        copy_20 = torch.ops.aten.copy.default(slice_285, sigmoid_2);  slice_285 = None
        slice_scatter_61 = torch.ops.aten.slice_scatter.default(slice_scatter_34, copy_20, 1, 2, 3);  slice_scatter_34 = copy_20 = None
        slice_299 = torch.ops.aten.slice.Tensor(slice_scatter_37, 1, 2, 3)
        copy_21 = torch.ops.aten.copy.default(slice_299, clamp_min_10);  slice_299 = None
        slice_scatter_64 = torch.ops.aten.slice_scatter.default(slice_scatter_37, copy_21, 1, 2, 3);  slice_scatter_37 = copy_21 = None
        slice_313 = torch.ops.aten.slice.Tensor(slice_scatter_40, 1, 2, 3)
        copy_22 = torch.ops.aten.copy.default(slice_313, exp_5);  slice_313 = None
        slice_scatter_67 = torch.ops.aten.slice_scatter.default(slice_scatter_40, copy_22, 1, 2, 3);  slice_scatter_40 = copy_22 = None
        slice_327 = torch.ops.aten.slice.Tensor(slice_scatter_43, 1, 2, 3)
        copy_23 = torch.ops.aten.copy.default(slice_327, clamp_min_14);  slice_327 = None
        slice_scatter_70 = torch.ops.aten.slice_scatter.default(slice_scatter_43, copy_23, 1, 2, 3);  slice_scatter_43 = copy_23 = None
        slice_341 = torch.ops.aten.slice.Tensor(slice_scatter_46, 1, 2, 3)
        copy_24 = torch.ops.aten.copy.default(slice_341, add_17);  slice_341 = None
        slice_scatter_73 = torch.ops.aten.slice_scatter.default(slice_scatter_46, copy_24, 1, 2, 3);  slice_scatter_46 = copy_24 = None
        slice_355 = torch.ops.aten.slice.Tensor(slice_scatter_49, 1, 2, 3)
        copy_25 = torch.ops.aten.copy.default(slice_355, clamp_min_11);  slice_355 = None
        slice_scatter_76 = torch.ops.aten.slice_scatter.default(slice_scatter_49, copy_25, 1, 2, 3);  slice_scatter_49 = copy_25 = None
        slice_369 = torch.ops.aten.slice.Tensor(slice_scatter_52, 1, 2, 3)
        copy_26 = torch.ops.aten.copy.default(slice_369, add_16);  slice_369 = None
        slice_scatter_79 = torch.ops.aten.slice_scatter.default(slice_scatter_52, copy_26, 1, 2, 3);  slice_scatter_52 = copy_26 = None
        clamp_min_15 = torch.ops.aten.clamp_min.default(exp_5, 1e-06)
        slice_380 = torch.ops.aten.slice.Tensor(primals_1, 1, 3, 4)
        slice_383 = torch.ops.aten.slice.Tensor(primals_3, 1, 3, 4)
        slice_386 = torch.ops.aten.slice.Tensor(primals_4, 1, 3, 4)
        div_6 = torch.ops.aten.div.Tensor(slice_380, clamp_min_15);  slice_380 = None
        mul_42 = torch.ops.aten.mul.Tensor(add_16, 0.95)
        mul_43 = torch.ops.aten.mul.Tensor(slice_383, 0.05);  slice_383 = None
        add_24 = torch.ops.aten.add.Tensor(mul_42, mul_43);  mul_42 = mul_43 = None
        mul_44 = torch.ops.aten.mul.Tensor(add_17, 0.95);  add_17 = None
        mul_45 = torch.ops.aten.mul.Tensor(div_6, 0.05)
        add_25 = torch.ops.aten.add.Tensor(mul_44, mul_45);  mul_44 = mul_45 = None
        sub_12 = torch.ops.aten.sub.Tensor(div_6, 1.0)
        mul_46 = torch.ops.aten.mul.Tensor(clamp_min_11, 0.95);  clamp_min_11 = None
        mul_47 = torch.ops.aten.mul.Tensor(sub_12, sub_12)
        mul_48 = torch.ops.aten.mul.Tensor(mul_47, 0.05);  mul_47 = None
        add_26 = torch.ops.aten.add.Tensor(mul_46, mul_48);  mul_46 = mul_48 = None
        clamp_min_16 = torch.ops.aten.clamp_min.default(add_26, 0.0)
        sub_13 = torch.ops.aten.sub.Tensor(add_25, 1.5)
        mul_49 = torch.ops.aten.mul.Tensor(sub_13, 4.0);  sub_13 = None
        sub_14 = torch.ops.aten.sub.Tensor(clamp_min_16, 0.1)
        mul_50 = torch.ops.aten.mul.Tensor(sub_14, 2.0);  sub_14 = None
        add_27 = torch.ops.aten.add.Tensor(mul_49, mul_50);  mul_49 = mul_50 = None
        sigmoid_3 = torch.ops.aten.sigmoid.default(add_27);  add_27 = None
        mul_51 = torch.ops.aten.mul.Tensor(sigmoid_3, 0.25)
        add_28 = torch.ops.aten.add.Tensor(mul_51, 0.01);  mul_51 = None
        add_29 = torch.ops.aten.add.Tensor(clamp_min_14, add_28);  clamp_min_14 = add_28 = None
        add_30 = torch.ops.aten.add.Tensor(add_29, clamp_min_15)
        clamp_min_17 = torch.ops.aten.clamp_min.default(add_30, 1e-06);  add_30 = None
        div_7 = torch.ops.aten.div.Tensor(add_29, clamp_min_17);  clamp_min_17 = None
        mul_52 = torch.ops.aten.mul.Tensor(add_24, slice_386);  slice_386 = None
        mul_53 = torch.ops.aten.mul.Tensor(mul_52, sub_12);  mul_52 = sub_12 = None
        mul_54 = torch.ops.aten.mul.Tensor(mul_53, 0.02);  mul_53 = None
        add_31 = torch.ops.aten.add.Tensor(clamp_max_2, mul_54);  clamp_max_2 = mul_54 = None
        clamp_min_18 = torch.ops.aten.clamp_min.default(add_31, -8.0)
        clamp_max_3 = torch.ops.aten.clamp_max.default(clamp_min_18, 8.0);  clamp_min_18 = None
        exp_7 = torch.ops.aten.exp.default(clamp_max_3)
        sub_15 = torch.ops.aten.sub.Tensor(1.0, div_7)
        mul_55 = torch.ops.aten.mul.Tensor(sub_15, add_29);  sub_15 = None
        clamp_min_19 = torch.ops.aten.clamp_min.default(mul_55, 1e-06);  mul_55 = None
        slice_392 = torch.ops.aten.slice.Tensor(slice_scatter_55, 1, 3, 4)
        copy_27 = torch.ops.aten.copy.default(slice_392, div_7);  slice_392 = div_7 = None
        slice_scatter_82 = torch.ops.aten.slice_scatter.default(slice_scatter_55, copy_27, 1, 3, 4);  slice_scatter_55 = copy_27 = None
        slice_406 = torch.ops.aten.slice.Tensor(slice_scatter_58, 1, 3, 4)
        copy_28 = torch.ops.aten.copy.default(slice_406, div_6);  slice_406 = None
        slice_scatter_85 = torch.ops.aten.slice_scatter.default(slice_scatter_58, copy_28, 1, 3, 4);  slice_scatter_58 = copy_28 = None
        slice_420 = torch.ops.aten.slice.Tensor(slice_scatter_61, 1, 3, 4)
        copy_29 = torch.ops.aten.copy.default(slice_420, sigmoid_3);  slice_420 = None
        slice_scatter_88 = torch.ops.aten.slice_scatter.default(slice_scatter_61, copy_29, 1, 3, 4);  slice_scatter_61 = copy_29 = None
        slice_434 = torch.ops.aten.slice.Tensor(slice_scatter_64, 1, 3, 4)
        copy_30 = torch.ops.aten.copy.default(slice_434, clamp_min_15);  slice_434 = None
        slice_scatter_91 = torch.ops.aten.slice_scatter.default(slice_scatter_64, copy_30, 1, 3, 4);  slice_scatter_64 = copy_30 = None
        slice_448 = torch.ops.aten.slice.Tensor(slice_scatter_67, 1, 3, 4)
        copy_31 = torch.ops.aten.copy.default(slice_448, exp_7);  slice_448 = None
        slice_scatter_94 = torch.ops.aten.slice_scatter.default(slice_scatter_67, copy_31, 1, 3, 4);  slice_scatter_67 = copy_31 = None
        slice_462 = torch.ops.aten.slice.Tensor(slice_scatter_70, 1, 3, 4)
        copy_32 = torch.ops.aten.copy.default(slice_462, clamp_min_19);  slice_462 = None
        slice_scatter_97 = torch.ops.aten.slice_scatter.default(slice_scatter_70, copy_32, 1, 3, 4);  slice_scatter_70 = copy_32 = None
        slice_476 = torch.ops.aten.slice.Tensor(slice_scatter_73, 1, 3, 4)
        copy_33 = torch.ops.aten.copy.default(slice_476, add_25);  slice_476 = None
        slice_scatter_100 = torch.ops.aten.slice_scatter.default(slice_scatter_73, copy_33, 1, 3, 4);  slice_scatter_73 = copy_33 = None
        slice_490 = torch.ops.aten.slice.Tensor(slice_scatter_76, 1, 3, 4)
        copy_34 = torch.ops.aten.copy.default(slice_490, clamp_min_16);  slice_490 = None
        slice_scatter_103 = torch.ops.aten.slice_scatter.default(slice_scatter_76, copy_34, 1, 3, 4);  slice_scatter_76 = copy_34 = None
        slice_504 = torch.ops.aten.slice.Tensor(slice_scatter_79, 1, 3, 4)
        copy_35 = torch.ops.aten.copy.default(slice_504, add_24);  slice_504 = None
        slice_scatter_106 = torch.ops.aten.slice_scatter.default(slice_scatter_79, copy_35, 1, 3, 4);  slice_scatter_79 = copy_35 = None
        clamp_min_20 = torch.ops.aten.clamp_min.default(exp_7, 1e-06)
        slice_515 = torch.ops.aten.slice.Tensor(primals_1, 1, 4, 5)
        slice_518 = torch.ops.aten.slice.Tensor(primals_3, 1, 4, 5)
        slice_521 = torch.ops.aten.slice.Tensor(primals_4, 1, 4, 5)
        div_8 = torch.ops.aten.div.Tensor(slice_515, clamp_min_20);  slice_515 = None
        mul_56 = torch.ops.aten.mul.Tensor(add_24, 0.95)
        mul_57 = torch.ops.aten.mul.Tensor(slice_518, 0.05);  slice_518 = None
        add_32 = torch.ops.aten.add.Tensor(mul_56, mul_57);  mul_56 = mul_57 = None
        mul_58 = torch.ops.aten.mul.Tensor(add_25, 0.95);  add_25 = None
        mul_59 = torch.ops.aten.mul.Tensor(div_8, 0.05)
        add_33 = torch.ops.aten.add.Tensor(mul_58, mul_59);  mul_58 = mul_59 = None
        sub_16 = torch.ops.aten.sub.Tensor(div_8, 1.0)
        mul_60 = torch.ops.aten.mul.Tensor(clamp_min_16, 0.95);  clamp_min_16 = None
        mul_61 = torch.ops.aten.mul.Tensor(sub_16, sub_16)
        mul_62 = torch.ops.aten.mul.Tensor(mul_61, 0.05);  mul_61 = None
        add_34 = torch.ops.aten.add.Tensor(mul_60, mul_62);  mul_60 = mul_62 = None
        clamp_min_21 = torch.ops.aten.clamp_min.default(add_34, 0.0)
        sub_17 = torch.ops.aten.sub.Tensor(add_33, 1.5)
        mul_63 = torch.ops.aten.mul.Tensor(sub_17, 4.0);  sub_17 = None
        sub_18 = torch.ops.aten.sub.Tensor(clamp_min_21, 0.1)
        mul_64 = torch.ops.aten.mul.Tensor(sub_18, 2.0);  sub_18 = None
        add_35 = torch.ops.aten.add.Tensor(mul_63, mul_64);  mul_63 = mul_64 = None
        sigmoid_4 = torch.ops.aten.sigmoid.default(add_35);  add_35 = None
        mul_65 = torch.ops.aten.mul.Tensor(sigmoid_4, 0.25)
        add_36 = torch.ops.aten.add.Tensor(mul_65, 0.01);  mul_65 = None
        add_37 = torch.ops.aten.add.Tensor(clamp_min_19, add_36);  clamp_min_19 = add_36 = None
        add_38 = torch.ops.aten.add.Tensor(add_37, clamp_min_20)
        clamp_min_22 = torch.ops.aten.clamp_min.default(add_38, 1e-06);  add_38 = None
        div_9 = torch.ops.aten.div.Tensor(add_37, clamp_min_22);  clamp_min_22 = None
        mul_66 = torch.ops.aten.mul.Tensor(add_32, slice_521);  slice_521 = None
        mul_67 = torch.ops.aten.mul.Tensor(mul_66, sub_16);  mul_66 = sub_16 = None
        mul_68 = torch.ops.aten.mul.Tensor(mul_67, 0.02);  mul_67 = None
        add_39 = torch.ops.aten.add.Tensor(clamp_max_3, mul_68);  clamp_max_3 = mul_68 = None
        clamp_min_23 = torch.ops.aten.clamp_min.default(add_39, -8.0)
        clamp_max_4 = torch.ops.aten.clamp_max.default(clamp_min_23, 8.0);  clamp_min_23 = None
        exp_9 = torch.ops.aten.exp.default(clamp_max_4)
        sub_19 = torch.ops.aten.sub.Tensor(1.0, div_9)
        mul_69 = torch.ops.aten.mul.Tensor(sub_19, add_37);  sub_19 = None
        clamp_min_24 = torch.ops.aten.clamp_min.default(mul_69, 1e-06);  mul_69 = None
        slice_527 = torch.ops.aten.slice.Tensor(slice_scatter_82, 1, 4, 5)
        copy_36 = torch.ops.aten.copy.default(slice_527, div_9);  slice_527 = div_9 = None
        slice_scatter_109 = torch.ops.aten.slice_scatter.default(slice_scatter_82, copy_36, 1, 4, 5);  slice_scatter_82 = copy_36 = None
        slice_541 = torch.ops.aten.slice.Tensor(slice_scatter_85, 1, 4, 5)
        copy_37 = torch.ops.aten.copy.default(slice_541, div_8);  slice_541 = None
        slice_scatter_112 = torch.ops.aten.slice_scatter.default(slice_scatter_85, copy_37, 1, 4, 5);  slice_scatter_85 = copy_37 = None
        slice_555 = torch.ops.aten.slice.Tensor(slice_scatter_88, 1, 4, 5)
        copy_38 = torch.ops.aten.copy.default(slice_555, sigmoid_4);  slice_555 = None
        slice_scatter_115 = torch.ops.aten.slice_scatter.default(slice_scatter_88, copy_38, 1, 4, 5);  slice_scatter_88 = copy_38 = None
        slice_569 = torch.ops.aten.slice.Tensor(slice_scatter_91, 1, 4, 5)
        copy_39 = torch.ops.aten.copy.default(slice_569, clamp_min_20);  slice_569 = None
        slice_scatter_118 = torch.ops.aten.slice_scatter.default(slice_scatter_91, copy_39, 1, 4, 5);  slice_scatter_91 = copy_39 = None
        slice_583 = torch.ops.aten.slice.Tensor(slice_scatter_94, 1, 4, 5)
        copy_40 = torch.ops.aten.copy.default(slice_583, exp_9);  slice_583 = None
        slice_scatter_121 = torch.ops.aten.slice_scatter.default(slice_scatter_94, copy_40, 1, 4, 5);  slice_scatter_94 = copy_40 = None
        slice_597 = torch.ops.aten.slice.Tensor(slice_scatter_97, 1, 4, 5)
        copy_41 = torch.ops.aten.copy.default(slice_597, clamp_min_24);  slice_597 = None
        slice_scatter_124 = torch.ops.aten.slice_scatter.default(slice_scatter_97, copy_41, 1, 4, 5);  slice_scatter_97 = copy_41 = None
        slice_611 = torch.ops.aten.slice.Tensor(slice_scatter_100, 1, 4, 5)
        copy_42 = torch.ops.aten.copy.default(slice_611, add_33);  slice_611 = None
        slice_scatter_127 = torch.ops.aten.slice_scatter.default(slice_scatter_100, copy_42, 1, 4, 5);  slice_scatter_100 = copy_42 = None
        slice_625 = torch.ops.aten.slice.Tensor(slice_scatter_103, 1, 4, 5)
        copy_43 = torch.ops.aten.copy.default(slice_625, clamp_min_21);  slice_625 = None
        slice_scatter_130 = torch.ops.aten.slice_scatter.default(slice_scatter_103, copy_43, 1, 4, 5);  slice_scatter_103 = copy_43 = None
        slice_639 = torch.ops.aten.slice.Tensor(slice_scatter_106, 1, 4, 5)
        copy_44 = torch.ops.aten.copy.default(slice_639, add_32);  slice_639 = None
        slice_scatter_133 = torch.ops.aten.slice_scatter.default(slice_scatter_106, copy_44, 1, 4, 5);  slice_scatter_106 = copy_44 = None
        clamp_min_25 = torch.ops.aten.clamp_min.default(exp_9, 1e-06)
        slice_650 = torch.ops.aten.slice.Tensor(primals_1, 1, 5, 6)
        slice_653 = torch.ops.aten.slice.Tensor(primals_3, 1, 5, 6)
        slice_656 = torch.ops.aten.slice.Tensor(primals_4, 1, 5, 6)
        div_10 = torch.ops.aten.div.Tensor(slice_650, clamp_min_25);  slice_650 = None
        mul_70 = torch.ops.aten.mul.Tensor(add_32, 0.95)
        mul_71 = torch.ops.aten.mul.Tensor(slice_653, 0.05);  slice_653 = None
        add_40 = torch.ops.aten.add.Tensor(mul_70, mul_71);  mul_70 = mul_71 = None
        mul_72 = torch.ops.aten.mul.Tensor(add_33, 0.95);  add_33 = None
        mul_73 = torch.ops.aten.mul.Tensor(div_10, 0.05)
        add_41 = torch.ops.aten.add.Tensor(mul_72, mul_73);  mul_72 = mul_73 = None
        sub_20 = torch.ops.aten.sub.Tensor(div_10, 1.0)
        mul_74 = torch.ops.aten.mul.Tensor(clamp_min_21, 0.95);  clamp_min_21 = None
        mul_75 = torch.ops.aten.mul.Tensor(sub_20, sub_20)
        mul_76 = torch.ops.aten.mul.Tensor(mul_75, 0.05);  mul_75 = None
        add_42 = torch.ops.aten.add.Tensor(mul_74, mul_76);  mul_74 = mul_76 = None
        clamp_min_26 = torch.ops.aten.clamp_min.default(add_42, 0.0)
        sub_21 = torch.ops.aten.sub.Tensor(add_41, 1.5)
        mul_77 = torch.ops.aten.mul.Tensor(sub_21, 4.0);  sub_21 = None
        sub_22 = torch.ops.aten.sub.Tensor(clamp_min_26, 0.1)
        mul_78 = torch.ops.aten.mul.Tensor(sub_22, 2.0);  sub_22 = None
        add_43 = torch.ops.aten.add.Tensor(mul_77, mul_78);  mul_77 = mul_78 = None
        sigmoid_5 = torch.ops.aten.sigmoid.default(add_43);  add_43 = None
        mul_79 = torch.ops.aten.mul.Tensor(sigmoid_5, 0.25)
        add_44 = torch.ops.aten.add.Tensor(mul_79, 0.01);  mul_79 = None
        add_45 = torch.ops.aten.add.Tensor(clamp_min_24, add_44);  clamp_min_24 = add_44 = None
        add_46 = torch.ops.aten.add.Tensor(add_45, clamp_min_25)
        clamp_min_27 = torch.ops.aten.clamp_min.default(add_46, 1e-06);  add_46 = None
        div_11 = torch.ops.aten.div.Tensor(add_45, clamp_min_27);  clamp_min_27 = None
        mul_80 = torch.ops.aten.mul.Tensor(add_40, slice_656);  slice_656 = None
        mul_81 = torch.ops.aten.mul.Tensor(mul_80, sub_20);  mul_80 = sub_20 = None
        mul_82 = torch.ops.aten.mul.Tensor(mul_81, 0.02);  mul_81 = None
        add_47 = torch.ops.aten.add.Tensor(clamp_max_4, mul_82);  clamp_max_4 = mul_82 = None
        clamp_min_28 = torch.ops.aten.clamp_min.default(add_47, -8.0)
        clamp_max_5 = torch.ops.aten.clamp_max.default(clamp_min_28, 8.0);  clamp_min_28 = None
        exp_11 = torch.ops.aten.exp.default(clamp_max_5)
        sub_23 = torch.ops.aten.sub.Tensor(1.0, div_11)
        mul_83 = torch.ops.aten.mul.Tensor(sub_23, add_45);  sub_23 = None
        clamp_min_29 = torch.ops.aten.clamp_min.default(mul_83, 1e-06);  mul_83 = None
        slice_662 = torch.ops.aten.slice.Tensor(slice_scatter_109, 1, 5, 6)
        copy_45 = torch.ops.aten.copy.default(slice_662, div_11);  slice_662 = div_11 = None
        slice_scatter_136 = torch.ops.aten.slice_scatter.default(slice_scatter_109, copy_45, 1, 5, 6);  slice_scatter_109 = copy_45 = None
        slice_676 = torch.ops.aten.slice.Tensor(slice_scatter_112, 1, 5, 6)
        copy_46 = torch.ops.aten.copy.default(slice_676, div_10);  slice_676 = None
        slice_scatter_139 = torch.ops.aten.slice_scatter.default(slice_scatter_112, copy_46, 1, 5, 6);  slice_scatter_112 = copy_46 = None
        slice_690 = torch.ops.aten.slice.Tensor(slice_scatter_115, 1, 5, 6)
        copy_47 = torch.ops.aten.copy.default(slice_690, sigmoid_5);  slice_690 = None
        slice_scatter_142 = torch.ops.aten.slice_scatter.default(slice_scatter_115, copy_47, 1, 5, 6);  slice_scatter_115 = copy_47 = None
        slice_704 = torch.ops.aten.slice.Tensor(slice_scatter_118, 1, 5, 6)
        copy_48 = torch.ops.aten.copy.default(slice_704, clamp_min_25);  slice_704 = None
        slice_scatter_145 = torch.ops.aten.slice_scatter.default(slice_scatter_118, copy_48, 1, 5, 6);  slice_scatter_118 = copy_48 = None
        slice_718 = torch.ops.aten.slice.Tensor(slice_scatter_121, 1, 5, 6)
        copy_49 = torch.ops.aten.copy.default(slice_718, exp_11);  slice_718 = None
        slice_scatter_148 = torch.ops.aten.slice_scatter.default(slice_scatter_121, copy_49, 1, 5, 6);  slice_scatter_121 = copy_49 = None
        slice_732 = torch.ops.aten.slice.Tensor(slice_scatter_124, 1, 5, 6)
        copy_50 = torch.ops.aten.copy.default(slice_732, clamp_min_29);  slice_732 = None
        slice_scatter_151 = torch.ops.aten.slice_scatter.default(slice_scatter_124, copy_50, 1, 5, 6);  slice_scatter_124 = copy_50 = None
        slice_746 = torch.ops.aten.slice.Tensor(slice_scatter_127, 1, 5, 6)
        copy_51 = torch.ops.aten.copy.default(slice_746, add_41);  slice_746 = None
        slice_scatter_154 = torch.ops.aten.slice_scatter.default(slice_scatter_127, copy_51, 1, 5, 6);  slice_scatter_127 = copy_51 = None
        slice_760 = torch.ops.aten.slice.Tensor(slice_scatter_130, 1, 5, 6)
        copy_52 = torch.ops.aten.copy.default(slice_760, clamp_min_26);  slice_760 = None
        slice_scatter_157 = torch.ops.aten.slice_scatter.default(slice_scatter_130, copy_52, 1, 5, 6);  slice_scatter_130 = copy_52 = None
        slice_774 = torch.ops.aten.slice.Tensor(slice_scatter_133, 1, 5, 6)
        copy_53 = torch.ops.aten.copy.default(slice_774, add_40);  slice_774 = None
        slice_scatter_160 = torch.ops.aten.slice_scatter.default(slice_scatter_133, copy_53, 1, 5, 6);  slice_scatter_133 = copy_53 = None
        clamp_min_30 = torch.ops.aten.clamp_min.default(exp_11, 1e-06)
        slice_785 = torch.ops.aten.slice.Tensor(primals_1, 1, 6, 7)
        slice_788 = torch.ops.aten.slice.Tensor(primals_3, 1, 6, 7)
        slice_791 = torch.ops.aten.slice.Tensor(primals_4, 1, 6, 7)
        div_12 = torch.ops.aten.div.Tensor(slice_785, clamp_min_30);  slice_785 = None
        mul_84 = torch.ops.aten.mul.Tensor(add_40, 0.95)
        mul_85 = torch.ops.aten.mul.Tensor(slice_788, 0.05);  slice_788 = None
        add_48 = torch.ops.aten.add.Tensor(mul_84, mul_85);  mul_84 = mul_85 = None
        mul_86 = torch.ops.aten.mul.Tensor(add_41, 0.95);  add_41 = None
        mul_87 = torch.ops.aten.mul.Tensor(div_12, 0.05)
        add_49 = torch.ops.aten.add.Tensor(mul_86, mul_87);  mul_86 = mul_87 = None
        sub_24 = torch.ops.aten.sub.Tensor(div_12, 1.0)
        mul_88 = torch.ops.aten.mul.Tensor(clamp_min_26, 0.95);  clamp_min_26 = None
        mul_89 = torch.ops.aten.mul.Tensor(sub_24, sub_24)
        mul_90 = torch.ops.aten.mul.Tensor(mul_89, 0.05);  mul_89 = None
        add_50 = torch.ops.aten.add.Tensor(mul_88, mul_90);  mul_88 = mul_90 = None
        clamp_min_31 = torch.ops.aten.clamp_min.default(add_50, 0.0)
        sub_25 = torch.ops.aten.sub.Tensor(add_49, 1.5)
        mul_91 = torch.ops.aten.mul.Tensor(sub_25, 4.0);  sub_25 = None
        sub_26 = torch.ops.aten.sub.Tensor(clamp_min_31, 0.1)
        mul_92 = torch.ops.aten.mul.Tensor(sub_26, 2.0);  sub_26 = None
        add_51 = torch.ops.aten.add.Tensor(mul_91, mul_92);  mul_91 = mul_92 = None
        sigmoid_6 = torch.ops.aten.sigmoid.default(add_51);  add_51 = None
        mul_93 = torch.ops.aten.mul.Tensor(sigmoid_6, 0.25)
        add_52 = torch.ops.aten.add.Tensor(mul_93, 0.01);  mul_93 = None
        add_53 = torch.ops.aten.add.Tensor(clamp_min_29, add_52);  clamp_min_29 = add_52 = None
        add_54 = torch.ops.aten.add.Tensor(add_53, clamp_min_30)
        clamp_min_32 = torch.ops.aten.clamp_min.default(add_54, 1e-06);  add_54 = None
        div_13 = torch.ops.aten.div.Tensor(add_53, clamp_min_32);  clamp_min_32 = None
        mul_94 = torch.ops.aten.mul.Tensor(add_48, slice_791);  slice_791 = None
        mul_95 = torch.ops.aten.mul.Tensor(mul_94, sub_24);  mul_94 = sub_24 = None
        mul_96 = torch.ops.aten.mul.Tensor(mul_95, 0.02);  mul_95 = None
        add_55 = torch.ops.aten.add.Tensor(clamp_max_5, mul_96);  clamp_max_5 = mul_96 = None
        clamp_min_33 = torch.ops.aten.clamp_min.default(add_55, -8.0)
        clamp_max_6 = torch.ops.aten.clamp_max.default(clamp_min_33, 8.0);  clamp_min_33 = None
        exp_13 = torch.ops.aten.exp.default(clamp_max_6)
        sub_27 = torch.ops.aten.sub.Tensor(1.0, div_13)
        mul_97 = torch.ops.aten.mul.Tensor(sub_27, add_53);  sub_27 = None
        clamp_min_34 = torch.ops.aten.clamp_min.default(mul_97, 1e-06);  mul_97 = None
        slice_797 = torch.ops.aten.slice.Tensor(slice_scatter_136, 1, 6, 7)
        copy_54 = torch.ops.aten.copy.default(slice_797, div_13);  slice_797 = div_13 = None
        slice_scatter_163 = torch.ops.aten.slice_scatter.default(slice_scatter_136, copy_54, 1, 6, 7);  slice_scatter_136 = copy_54 = None
        slice_811 = torch.ops.aten.slice.Tensor(slice_scatter_139, 1, 6, 7)
        copy_55 = torch.ops.aten.copy.default(slice_811, div_12);  slice_811 = None
        slice_scatter_166 = torch.ops.aten.slice_scatter.default(slice_scatter_139, copy_55, 1, 6, 7);  slice_scatter_139 = copy_55 = None
        slice_825 = torch.ops.aten.slice.Tensor(slice_scatter_142, 1, 6, 7)
        copy_56 = torch.ops.aten.copy.default(slice_825, sigmoid_6);  slice_825 = None
        slice_scatter_169 = torch.ops.aten.slice_scatter.default(slice_scatter_142, copy_56, 1, 6, 7);  slice_scatter_142 = copy_56 = None
        slice_839 = torch.ops.aten.slice.Tensor(slice_scatter_145, 1, 6, 7)
        copy_57 = torch.ops.aten.copy.default(slice_839, clamp_min_30);  slice_839 = None
        slice_scatter_172 = torch.ops.aten.slice_scatter.default(slice_scatter_145, copy_57, 1, 6, 7);  slice_scatter_145 = copy_57 = None
        slice_853 = torch.ops.aten.slice.Tensor(slice_scatter_148, 1, 6, 7)
        copy_58 = torch.ops.aten.copy.default(slice_853, exp_13);  slice_853 = None
        slice_scatter_175 = torch.ops.aten.slice_scatter.default(slice_scatter_148, copy_58, 1, 6, 7);  slice_scatter_148 = copy_58 = None
        slice_867 = torch.ops.aten.slice.Tensor(slice_scatter_151, 1, 6, 7)
        copy_59 = torch.ops.aten.copy.default(slice_867, clamp_min_34);  slice_867 = None
        slice_scatter_178 = torch.ops.aten.slice_scatter.default(slice_scatter_151, copy_59, 1, 6, 7);  slice_scatter_151 = copy_59 = None
        slice_881 = torch.ops.aten.slice.Tensor(slice_scatter_154, 1, 6, 7)
        copy_60 = torch.ops.aten.copy.default(slice_881, add_49);  slice_881 = None
        slice_scatter_181 = torch.ops.aten.slice_scatter.default(slice_scatter_154, copy_60, 1, 6, 7);  slice_scatter_154 = copy_60 = None
        slice_895 = torch.ops.aten.slice.Tensor(slice_scatter_157, 1, 6, 7)
        copy_61 = torch.ops.aten.copy.default(slice_895, clamp_min_31);  slice_895 = None
        slice_scatter_184 = torch.ops.aten.slice_scatter.default(slice_scatter_157, copy_61, 1, 6, 7);  slice_scatter_157 = copy_61 = None
        slice_909 = torch.ops.aten.slice.Tensor(slice_scatter_160, 1, 6, 7)
        copy_62 = torch.ops.aten.copy.default(slice_909, add_48);  slice_909 = None
        slice_scatter_187 = torch.ops.aten.slice_scatter.default(slice_scatter_160, copy_62, 1, 6, 7);  slice_scatter_160 = copy_62 = None
        clamp_min_35 = torch.ops.aten.clamp_min.default(exp_13, 1e-06)
        slice_920 = torch.ops.aten.slice.Tensor(primals_1, 1, 7, 8)
        slice_923 = torch.ops.aten.slice.Tensor(primals_3, 1, 7, 8)
        slice_926 = torch.ops.aten.slice.Tensor(primals_4, 1, 7, 8)
        div_14 = torch.ops.aten.div.Tensor(slice_920, clamp_min_35);  slice_920 = None
        mul_98 = torch.ops.aten.mul.Tensor(add_48, 0.95)
        mul_99 = torch.ops.aten.mul.Tensor(slice_923, 0.05);  slice_923 = None
        add_56 = torch.ops.aten.add.Tensor(mul_98, mul_99);  mul_98 = mul_99 = None
        mul_100 = torch.ops.aten.mul.Tensor(add_49, 0.95);  add_49 = None
        mul_101 = torch.ops.aten.mul.Tensor(div_14, 0.05)
        add_57 = torch.ops.aten.add.Tensor(mul_100, mul_101);  mul_100 = mul_101 = None
        sub_28 = torch.ops.aten.sub.Tensor(div_14, 1.0)
        mul_102 = torch.ops.aten.mul.Tensor(clamp_min_31, 0.95);  clamp_min_31 = None
        mul_103 = torch.ops.aten.mul.Tensor(sub_28, sub_28)
        mul_104 = torch.ops.aten.mul.Tensor(mul_103, 0.05);  mul_103 = None
        add_58 = torch.ops.aten.add.Tensor(mul_102, mul_104);  mul_102 = mul_104 = None
        clamp_min_36 = torch.ops.aten.clamp_min.default(add_58, 0.0)
        sub_29 = torch.ops.aten.sub.Tensor(add_57, 1.5)
        mul_105 = torch.ops.aten.mul.Tensor(sub_29, 4.0);  sub_29 = None
        sub_30 = torch.ops.aten.sub.Tensor(clamp_min_36, 0.1)
        mul_106 = torch.ops.aten.mul.Tensor(sub_30, 2.0);  sub_30 = None
        add_59 = torch.ops.aten.add.Tensor(mul_105, mul_106);  mul_105 = mul_106 = None
        sigmoid_7 = torch.ops.aten.sigmoid.default(add_59);  add_59 = None
        mul_107 = torch.ops.aten.mul.Tensor(sigmoid_7, 0.25)
        add_60 = torch.ops.aten.add.Tensor(mul_107, 0.01);  mul_107 = None
        add_61 = torch.ops.aten.add.Tensor(clamp_min_34, add_60);  clamp_min_34 = add_60 = None
        add_62 = torch.ops.aten.add.Tensor(add_61, clamp_min_35)
        clamp_min_37 = torch.ops.aten.clamp_min.default(add_62, 1e-06);  add_62 = None
        div_15 = torch.ops.aten.div.Tensor(add_61, clamp_min_37);  clamp_min_37 = None
        mul_108 = torch.ops.aten.mul.Tensor(add_56, slice_926);  slice_926 = None
        mul_109 = torch.ops.aten.mul.Tensor(mul_108, sub_28);  mul_108 = sub_28 = None
        mul_110 = torch.ops.aten.mul.Tensor(mul_109, 0.02);  mul_109 = None
        add_63 = torch.ops.aten.add.Tensor(clamp_max_6, mul_110);  clamp_max_6 = mul_110 = None
        clamp_min_38 = torch.ops.aten.clamp_min.default(add_63, -8.0)
        clamp_max_7 = torch.ops.aten.clamp_max.default(clamp_min_38, 8.0);  clamp_min_38 = None
        exp_15 = torch.ops.aten.exp.default(clamp_max_7)
        sub_31 = torch.ops.aten.sub.Tensor(1.0, div_15)
        mul_111 = torch.ops.aten.mul.Tensor(sub_31, add_61);  sub_31 = None
        clamp_min_39 = torch.ops.aten.clamp_min.default(mul_111, 1e-06);  mul_111 = None
        slice_932 = torch.ops.aten.slice.Tensor(slice_scatter_163, 1, 7, 8)
        copy_63 = torch.ops.aten.copy.default(slice_932, div_15);  slice_932 = div_15 = None
        slice_scatter_190 = torch.ops.aten.slice_scatter.default(slice_scatter_163, copy_63, 1, 7, 8);  slice_scatter_163 = copy_63 = None
        slice_946 = torch.ops.aten.slice.Tensor(slice_scatter_166, 1, 7, 8)
        copy_64 = torch.ops.aten.copy.default(slice_946, div_14);  slice_946 = None
        slice_scatter_193 = torch.ops.aten.slice_scatter.default(slice_scatter_166, copy_64, 1, 7, 8);  slice_scatter_166 = copy_64 = None
        slice_960 = torch.ops.aten.slice.Tensor(slice_scatter_169, 1, 7, 8)
        copy_65 = torch.ops.aten.copy.default(slice_960, sigmoid_7);  slice_960 = None
        slice_scatter_196 = torch.ops.aten.slice_scatter.default(slice_scatter_169, copy_65, 1, 7, 8);  slice_scatter_169 = copy_65 = None
        slice_974 = torch.ops.aten.slice.Tensor(slice_scatter_172, 1, 7, 8)
        copy_66 = torch.ops.aten.copy.default(slice_974, clamp_min_35);  slice_974 = None
        slice_scatter_199 = torch.ops.aten.slice_scatter.default(slice_scatter_172, copy_66, 1, 7, 8);  slice_scatter_172 = copy_66 = None
        slice_988 = torch.ops.aten.slice.Tensor(slice_scatter_175, 1, 7, 8)
        copy_67 = torch.ops.aten.copy.default(slice_988, exp_15);  slice_988 = None
        slice_scatter_202 = torch.ops.aten.slice_scatter.default(slice_scatter_175, copy_67, 1, 7, 8);  slice_scatter_175 = copy_67 = None
        slice_1002 = torch.ops.aten.slice.Tensor(slice_scatter_178, 1, 7, 8)
        copy_68 = torch.ops.aten.copy.default(slice_1002, clamp_min_39);  slice_1002 = None
        slice_scatter_205 = torch.ops.aten.slice_scatter.default(slice_scatter_178, copy_68, 1, 7, 8);  slice_scatter_178 = copy_68 = None
        slice_1016 = torch.ops.aten.slice.Tensor(slice_scatter_181, 1, 7, 8)
        copy_69 = torch.ops.aten.copy.default(slice_1016, add_57);  slice_1016 = None
        slice_scatter_208 = torch.ops.aten.slice_scatter.default(slice_scatter_181, copy_69, 1, 7, 8);  slice_scatter_181 = copy_69 = None
        slice_1030 = torch.ops.aten.slice.Tensor(slice_scatter_184, 1, 7, 8)
        copy_70 = torch.ops.aten.copy.default(slice_1030, clamp_min_36);  slice_1030 = None
        slice_scatter_211 = torch.ops.aten.slice_scatter.default(slice_scatter_184, copy_70, 1, 7, 8);  slice_scatter_184 = copy_70 = None
        slice_1044 = torch.ops.aten.slice.Tensor(slice_scatter_187, 1, 7, 8)
        copy_71 = torch.ops.aten.copy.default(slice_1044, add_56);  slice_1044 = None
        slice_scatter_214 = torch.ops.aten.slice_scatter.default(slice_scatter_187, copy_71, 1, 7, 8);  slice_scatter_187 = copy_71 = None
        clamp_min_40 = torch.ops.aten.clamp_min.default(exp_15, 1e-06)
        slice_1055 = torch.ops.aten.slice.Tensor(primals_1, 1, 8, 9)
        slice_1058 = torch.ops.aten.slice.Tensor(primals_3, 1, 8, 9)
        slice_1061 = torch.ops.aten.slice.Tensor(primals_4, 1, 8, 9)
        div_16 = torch.ops.aten.div.Tensor(slice_1055, clamp_min_40);  slice_1055 = None
        mul_112 = torch.ops.aten.mul.Tensor(add_56, 0.95)
        mul_113 = torch.ops.aten.mul.Tensor(slice_1058, 0.05);  slice_1058 = None
        add_64 = torch.ops.aten.add.Tensor(mul_112, mul_113);  mul_112 = mul_113 = None
        mul_114 = torch.ops.aten.mul.Tensor(add_57, 0.95);  add_57 = None
        mul_115 = torch.ops.aten.mul.Tensor(div_16, 0.05)
        add_65 = torch.ops.aten.add.Tensor(mul_114, mul_115);  mul_114 = mul_115 = None
        sub_32 = torch.ops.aten.sub.Tensor(div_16, 1.0)
        mul_116 = torch.ops.aten.mul.Tensor(clamp_min_36, 0.95);  clamp_min_36 = None
        mul_117 = torch.ops.aten.mul.Tensor(sub_32, sub_32)
        mul_118 = torch.ops.aten.mul.Tensor(mul_117, 0.05);  mul_117 = None
        add_66 = torch.ops.aten.add.Tensor(mul_116, mul_118);  mul_116 = mul_118 = None
        clamp_min_41 = torch.ops.aten.clamp_min.default(add_66, 0.0)
        sub_33 = torch.ops.aten.sub.Tensor(add_65, 1.5)
        mul_119 = torch.ops.aten.mul.Tensor(sub_33, 4.0);  sub_33 = None
        sub_34 = torch.ops.aten.sub.Tensor(clamp_min_41, 0.1)
        mul_120 = torch.ops.aten.mul.Tensor(sub_34, 2.0);  sub_34 = None
        add_67 = torch.ops.aten.add.Tensor(mul_119, mul_120);  mul_119 = mul_120 = None
        sigmoid_8 = torch.ops.aten.sigmoid.default(add_67);  add_67 = None
        mul_121 = torch.ops.aten.mul.Tensor(sigmoid_8, 0.25)
        add_68 = torch.ops.aten.add.Tensor(mul_121, 0.01);  mul_121 = None
        add_69 = torch.ops.aten.add.Tensor(clamp_min_39, add_68);  clamp_min_39 = add_68 = None
        add_70 = torch.ops.aten.add.Tensor(add_69, clamp_min_40)
        clamp_min_42 = torch.ops.aten.clamp_min.default(add_70, 1e-06);  add_70 = None
        div_17 = torch.ops.aten.div.Tensor(add_69, clamp_min_42);  clamp_min_42 = None
        mul_122 = torch.ops.aten.mul.Tensor(add_64, slice_1061);  slice_1061 = None
        mul_123 = torch.ops.aten.mul.Tensor(mul_122, sub_32);  mul_122 = sub_32 = None
        mul_124 = torch.ops.aten.mul.Tensor(mul_123, 0.02);  mul_123 = None
        add_71 = torch.ops.aten.add.Tensor(clamp_max_7, mul_124);  clamp_max_7 = mul_124 = None
        clamp_min_43 = torch.ops.aten.clamp_min.default(add_71, -8.0)
        clamp_max_8 = torch.ops.aten.clamp_max.default(clamp_min_43, 8.0);  clamp_min_43 = None
        exp_17 = torch.ops.aten.exp.default(clamp_max_8)
        sub_35 = torch.ops.aten.sub.Tensor(1.0, div_17)
        mul_125 = torch.ops.aten.mul.Tensor(sub_35, add_69);  sub_35 = None
        clamp_min_44 = torch.ops.aten.clamp_min.default(mul_125, 1e-06);  mul_125 = None
        slice_1067 = torch.ops.aten.slice.Tensor(slice_scatter_190, 1, 8, 9)
        copy_72 = torch.ops.aten.copy.default(slice_1067, div_17);  slice_1067 = div_17 = None
        slice_scatter_217 = torch.ops.aten.slice_scatter.default(slice_scatter_190, copy_72, 1, 8, 9);  slice_scatter_190 = copy_72 = None
        slice_1081 = torch.ops.aten.slice.Tensor(slice_scatter_193, 1, 8, 9)
        copy_73 = torch.ops.aten.copy.default(slice_1081, div_16);  slice_1081 = None
        slice_scatter_220 = torch.ops.aten.slice_scatter.default(slice_scatter_193, copy_73, 1, 8, 9);  slice_scatter_193 = copy_73 = None
        slice_1095 = torch.ops.aten.slice.Tensor(slice_scatter_196, 1, 8, 9)
        copy_74 = torch.ops.aten.copy.default(slice_1095, sigmoid_8);  slice_1095 = None
        slice_scatter_223 = torch.ops.aten.slice_scatter.default(slice_scatter_196, copy_74, 1, 8, 9);  slice_scatter_196 = copy_74 = None
        slice_1109 = torch.ops.aten.slice.Tensor(slice_scatter_199, 1, 8, 9)
        copy_75 = torch.ops.aten.copy.default(slice_1109, clamp_min_40);  slice_1109 = None
        slice_scatter_226 = torch.ops.aten.slice_scatter.default(slice_scatter_199, copy_75, 1, 8, 9);  slice_scatter_199 = copy_75 = None
        slice_1123 = torch.ops.aten.slice.Tensor(slice_scatter_202, 1, 8, 9)
        copy_76 = torch.ops.aten.copy.default(slice_1123, exp_17);  slice_1123 = None
        slice_scatter_229 = torch.ops.aten.slice_scatter.default(slice_scatter_202, copy_76, 1, 8, 9);  slice_scatter_202 = copy_76 = None
        slice_1137 = torch.ops.aten.slice.Tensor(slice_scatter_205, 1, 8, 9)
        copy_77 = torch.ops.aten.copy.default(slice_1137, clamp_min_44);  slice_1137 = None
        slice_scatter_232 = torch.ops.aten.slice_scatter.default(slice_scatter_205, copy_77, 1, 8, 9);  slice_scatter_205 = copy_77 = None
        slice_1151 = torch.ops.aten.slice.Tensor(slice_scatter_208, 1, 8, 9)
        copy_78 = torch.ops.aten.copy.default(slice_1151, add_65);  slice_1151 = None
        slice_scatter_235 = torch.ops.aten.slice_scatter.default(slice_scatter_208, copy_78, 1, 8, 9);  slice_scatter_208 = copy_78 = None
        slice_1165 = torch.ops.aten.slice.Tensor(slice_scatter_211, 1, 8, 9)
        copy_79 = torch.ops.aten.copy.default(slice_1165, clamp_min_41);  slice_1165 = None
        slice_scatter_238 = torch.ops.aten.slice_scatter.default(slice_scatter_211, copy_79, 1, 8, 9);  slice_scatter_211 = copy_79 = None
        slice_1179 = torch.ops.aten.slice.Tensor(slice_scatter_214, 1, 8, 9)
        copy_80 = torch.ops.aten.copy.default(slice_1179, add_64);  slice_1179 = None
        slice_scatter_241 = torch.ops.aten.slice_scatter.default(slice_scatter_214, copy_80, 1, 8, 9);  slice_scatter_214 = copy_80 = None
        clamp_min_45 = torch.ops.aten.clamp_min.default(exp_17, 1e-06)
        slice_1190 = torch.ops.aten.slice.Tensor(primals_1, 1, 9, 10)
        slice_1193 = torch.ops.aten.slice.Tensor(primals_3, 1, 9, 10)
        slice_1196 = torch.ops.aten.slice.Tensor(primals_4, 1, 9, 10)
        div_18 = torch.ops.aten.div.Tensor(slice_1190, clamp_min_45);  slice_1190 = None
        mul_126 = torch.ops.aten.mul.Tensor(add_64, 0.95)
        mul_127 = torch.ops.aten.mul.Tensor(slice_1193, 0.05);  slice_1193 = None
        add_72 = torch.ops.aten.add.Tensor(mul_126, mul_127);  mul_126 = mul_127 = None
        mul_128 = torch.ops.aten.mul.Tensor(add_65, 0.95);  add_65 = None
        mul_129 = torch.ops.aten.mul.Tensor(div_18, 0.05)
        add_73 = torch.ops.aten.add.Tensor(mul_128, mul_129);  mul_128 = mul_129 = None
        sub_36 = torch.ops.aten.sub.Tensor(div_18, 1.0)
        mul_130 = torch.ops.aten.mul.Tensor(clamp_min_41, 0.95);  clamp_min_41 = None
        mul_131 = torch.ops.aten.mul.Tensor(sub_36, sub_36)
        mul_132 = torch.ops.aten.mul.Tensor(mul_131, 0.05);  mul_131 = None
        add_74 = torch.ops.aten.add.Tensor(mul_130, mul_132);  mul_130 = mul_132 = None
        clamp_min_46 = torch.ops.aten.clamp_min.default(add_74, 0.0)
        sub_37 = torch.ops.aten.sub.Tensor(add_73, 1.5)
        mul_133 = torch.ops.aten.mul.Tensor(sub_37, 4.0);  sub_37 = None
        sub_38 = torch.ops.aten.sub.Tensor(clamp_min_46, 0.1)
        mul_134 = torch.ops.aten.mul.Tensor(sub_38, 2.0);  sub_38 = None
        add_75 = torch.ops.aten.add.Tensor(mul_133, mul_134);  mul_133 = mul_134 = None
        sigmoid_9 = torch.ops.aten.sigmoid.default(add_75);  add_75 = None
        mul_135 = torch.ops.aten.mul.Tensor(sigmoid_9, 0.25)
        add_76 = torch.ops.aten.add.Tensor(mul_135, 0.01);  mul_135 = None
        add_77 = torch.ops.aten.add.Tensor(clamp_min_44, add_76);  clamp_min_44 = add_76 = None
        add_78 = torch.ops.aten.add.Tensor(add_77, clamp_min_45)
        clamp_min_47 = torch.ops.aten.clamp_min.default(add_78, 1e-06);  add_78 = None
        div_19 = torch.ops.aten.div.Tensor(add_77, clamp_min_47);  clamp_min_47 = None
        mul_136 = torch.ops.aten.mul.Tensor(add_72, slice_1196);  slice_1196 = None
        mul_137 = torch.ops.aten.mul.Tensor(mul_136, sub_36);  mul_136 = sub_36 = None
        mul_138 = torch.ops.aten.mul.Tensor(mul_137, 0.02);  mul_137 = None
        add_79 = torch.ops.aten.add.Tensor(clamp_max_8, mul_138);  clamp_max_8 = mul_138 = None
        clamp_min_48 = torch.ops.aten.clamp_min.default(add_79, -8.0)
        clamp_max_9 = torch.ops.aten.clamp_max.default(clamp_min_48, 8.0);  clamp_min_48 = None
        exp_19 = torch.ops.aten.exp.default(clamp_max_9)
        sub_39 = torch.ops.aten.sub.Tensor(1.0, div_19)
        mul_139 = torch.ops.aten.mul.Tensor(sub_39, add_77);  sub_39 = None
        clamp_min_49 = torch.ops.aten.clamp_min.default(mul_139, 1e-06);  mul_139 = None
        slice_1202 = torch.ops.aten.slice.Tensor(slice_scatter_217, 1, 9, 10)
        copy_81 = torch.ops.aten.copy.default(slice_1202, div_19);  slice_1202 = div_19 = None
        slice_scatter_244 = torch.ops.aten.slice_scatter.default(slice_scatter_217, copy_81, 1, 9, 10);  slice_scatter_217 = copy_81 = None
        slice_1216 = torch.ops.aten.slice.Tensor(slice_scatter_220, 1, 9, 10)
        copy_82 = torch.ops.aten.copy.default(slice_1216, div_18);  slice_1216 = None
        slice_scatter_247 = torch.ops.aten.slice_scatter.default(slice_scatter_220, copy_82, 1, 9, 10);  slice_scatter_220 = copy_82 = None
        slice_1230 = torch.ops.aten.slice.Tensor(slice_scatter_223, 1, 9, 10)
        copy_83 = torch.ops.aten.copy.default(slice_1230, sigmoid_9);  slice_1230 = None
        slice_scatter_250 = torch.ops.aten.slice_scatter.default(slice_scatter_223, copy_83, 1, 9, 10);  slice_scatter_223 = copy_83 = None
        slice_1244 = torch.ops.aten.slice.Tensor(slice_scatter_226, 1, 9, 10)
        copy_84 = torch.ops.aten.copy.default(slice_1244, clamp_min_45);  slice_1244 = None
        slice_scatter_253 = torch.ops.aten.slice_scatter.default(slice_scatter_226, copy_84, 1, 9, 10);  slice_scatter_226 = copy_84 = None
        slice_1258 = torch.ops.aten.slice.Tensor(slice_scatter_229, 1, 9, 10)
        copy_85 = torch.ops.aten.copy.default(slice_1258, exp_19);  slice_1258 = None
        slice_scatter_256 = torch.ops.aten.slice_scatter.default(slice_scatter_229, copy_85, 1, 9, 10);  slice_scatter_229 = copy_85 = None
        slice_1272 = torch.ops.aten.slice.Tensor(slice_scatter_232, 1, 9, 10)
        copy_86 = torch.ops.aten.copy.default(slice_1272, clamp_min_49);  slice_1272 = None
        slice_scatter_259 = torch.ops.aten.slice_scatter.default(slice_scatter_232, copy_86, 1, 9, 10);  slice_scatter_232 = copy_86 = None
        slice_1286 = torch.ops.aten.slice.Tensor(slice_scatter_235, 1, 9, 10)
        copy_87 = torch.ops.aten.copy.default(slice_1286, add_73);  slice_1286 = None
        slice_scatter_262 = torch.ops.aten.slice_scatter.default(slice_scatter_235, copy_87, 1, 9, 10);  slice_scatter_235 = copy_87 = None
        slice_1300 = torch.ops.aten.slice.Tensor(slice_scatter_238, 1, 9, 10)
        copy_88 = torch.ops.aten.copy.default(slice_1300, clamp_min_46);  slice_1300 = None
        slice_scatter_265 = torch.ops.aten.slice_scatter.default(slice_scatter_238, copy_88, 1, 9, 10);  slice_scatter_238 = copy_88 = None
        slice_1314 = torch.ops.aten.slice.Tensor(slice_scatter_241, 1, 9, 10)
        copy_89 = torch.ops.aten.copy.default(slice_1314, add_72);  slice_1314 = None
        slice_scatter_268 = torch.ops.aten.slice_scatter.default(slice_scatter_241, copy_89, 1, 9, 10);  slice_scatter_241 = copy_89 = None
        clamp_min_50 = torch.ops.aten.clamp_min.default(exp_19, 1e-06)
        slice_1325 = torch.ops.aten.slice.Tensor(primals_1, 1, 10, 11)
        slice_1328 = torch.ops.aten.slice.Tensor(primals_3, 1, 10, 11)
        slice_1331 = torch.ops.aten.slice.Tensor(primals_4, 1, 10, 11)
        div_20 = torch.ops.aten.div.Tensor(slice_1325, clamp_min_50);  slice_1325 = None
        mul_140 = torch.ops.aten.mul.Tensor(add_72, 0.95)
        mul_141 = torch.ops.aten.mul.Tensor(slice_1328, 0.05);  slice_1328 = None
        add_80 = torch.ops.aten.add.Tensor(mul_140, mul_141);  mul_140 = mul_141 = None
        mul_142 = torch.ops.aten.mul.Tensor(add_73, 0.95);  add_73 = None
        mul_143 = torch.ops.aten.mul.Tensor(div_20, 0.05)
        add_81 = torch.ops.aten.add.Tensor(mul_142, mul_143);  mul_142 = mul_143 = None
        sub_40 = torch.ops.aten.sub.Tensor(div_20, 1.0)
        mul_144 = torch.ops.aten.mul.Tensor(clamp_min_46, 0.95);  clamp_min_46 = None
        mul_145 = torch.ops.aten.mul.Tensor(sub_40, sub_40)
        mul_146 = torch.ops.aten.mul.Tensor(mul_145, 0.05);  mul_145 = None
        add_82 = torch.ops.aten.add.Tensor(mul_144, mul_146);  mul_144 = mul_146 = None
        clamp_min_51 = torch.ops.aten.clamp_min.default(add_82, 0.0)
        sub_41 = torch.ops.aten.sub.Tensor(add_81, 1.5)
        mul_147 = torch.ops.aten.mul.Tensor(sub_41, 4.0);  sub_41 = None
        sub_42 = torch.ops.aten.sub.Tensor(clamp_min_51, 0.1)
        mul_148 = torch.ops.aten.mul.Tensor(sub_42, 2.0);  sub_42 = None
        add_83 = torch.ops.aten.add.Tensor(mul_147, mul_148);  mul_147 = mul_148 = None
        sigmoid_10 = torch.ops.aten.sigmoid.default(add_83);  add_83 = None
        mul_149 = torch.ops.aten.mul.Tensor(sigmoid_10, 0.25)
        add_84 = torch.ops.aten.add.Tensor(mul_149, 0.01);  mul_149 = None
        add_85 = torch.ops.aten.add.Tensor(clamp_min_49, add_84);  clamp_min_49 = add_84 = None
        add_86 = torch.ops.aten.add.Tensor(add_85, clamp_min_50)
        clamp_min_52 = torch.ops.aten.clamp_min.default(add_86, 1e-06);  add_86 = None
        div_21 = torch.ops.aten.div.Tensor(add_85, clamp_min_52);  clamp_min_52 = None
        mul_150 = torch.ops.aten.mul.Tensor(add_80, slice_1331);  slice_1331 = None
        mul_151 = torch.ops.aten.mul.Tensor(mul_150, sub_40);  mul_150 = sub_40 = None
        mul_152 = torch.ops.aten.mul.Tensor(mul_151, 0.02);  mul_151 = None
        add_87 = torch.ops.aten.add.Tensor(clamp_max_9, mul_152);  clamp_max_9 = mul_152 = None
        clamp_min_53 = torch.ops.aten.clamp_min.default(add_87, -8.0)
        clamp_max_10 = torch.ops.aten.clamp_max.default(clamp_min_53, 8.0);  clamp_min_53 = None
        exp_21 = torch.ops.aten.exp.default(clamp_max_10)
        sub_43 = torch.ops.aten.sub.Tensor(1.0, div_21)
        mul_153 = torch.ops.aten.mul.Tensor(sub_43, add_85);  sub_43 = None
        clamp_min_54 = torch.ops.aten.clamp_min.default(mul_153, 1e-06);  mul_153 = None
        slice_1337 = torch.ops.aten.slice.Tensor(slice_scatter_244, 1, 10, 11)
        copy_90 = torch.ops.aten.copy.default(slice_1337, div_21);  slice_1337 = div_21 = None
        slice_scatter_271 = torch.ops.aten.slice_scatter.default(slice_scatter_244, copy_90, 1, 10, 11);  slice_scatter_244 = copy_90 = None
        slice_1351 = torch.ops.aten.slice.Tensor(slice_scatter_247, 1, 10, 11)
        copy_91 = torch.ops.aten.copy.default(slice_1351, div_20);  slice_1351 = None
        slice_scatter_274 = torch.ops.aten.slice_scatter.default(slice_scatter_247, copy_91, 1, 10, 11);  slice_scatter_247 = copy_91 = None
        slice_1365 = torch.ops.aten.slice.Tensor(slice_scatter_250, 1, 10, 11)
        copy_92 = torch.ops.aten.copy.default(slice_1365, sigmoid_10);  slice_1365 = None
        slice_scatter_277 = torch.ops.aten.slice_scatter.default(slice_scatter_250, copy_92, 1, 10, 11);  slice_scatter_250 = copy_92 = None
        slice_1379 = torch.ops.aten.slice.Tensor(slice_scatter_253, 1, 10, 11)
        copy_93 = torch.ops.aten.copy.default(slice_1379, clamp_min_50);  slice_1379 = None
        slice_scatter_280 = torch.ops.aten.slice_scatter.default(slice_scatter_253, copy_93, 1, 10, 11);  slice_scatter_253 = copy_93 = None
        slice_1393 = torch.ops.aten.slice.Tensor(slice_scatter_256, 1, 10, 11)
        copy_94 = torch.ops.aten.copy.default(slice_1393, exp_21);  slice_1393 = None
        slice_scatter_283 = torch.ops.aten.slice_scatter.default(slice_scatter_256, copy_94, 1, 10, 11);  slice_scatter_256 = copy_94 = None
        slice_1407 = torch.ops.aten.slice.Tensor(slice_scatter_259, 1, 10, 11)
        copy_95 = torch.ops.aten.copy.default(slice_1407, clamp_min_54);  slice_1407 = None
        slice_scatter_286 = torch.ops.aten.slice_scatter.default(slice_scatter_259, copy_95, 1, 10, 11);  slice_scatter_259 = copy_95 = None
        slice_1421 = torch.ops.aten.slice.Tensor(slice_scatter_262, 1, 10, 11)
        copy_96 = torch.ops.aten.copy.default(slice_1421, add_81);  slice_1421 = None
        slice_scatter_289 = torch.ops.aten.slice_scatter.default(slice_scatter_262, copy_96, 1, 10, 11);  slice_scatter_262 = copy_96 = None
        slice_1435 = torch.ops.aten.slice.Tensor(slice_scatter_265, 1, 10, 11)
        copy_97 = torch.ops.aten.copy.default(slice_1435, clamp_min_51);  slice_1435 = None
        slice_scatter_292 = torch.ops.aten.slice_scatter.default(slice_scatter_265, copy_97, 1, 10, 11);  slice_scatter_265 = copy_97 = None
        slice_1449 = torch.ops.aten.slice.Tensor(slice_scatter_268, 1, 10, 11)
        copy_98 = torch.ops.aten.copy.default(slice_1449, add_80);  slice_1449 = None
        slice_scatter_295 = torch.ops.aten.slice_scatter.default(slice_scatter_268, copy_98, 1, 10, 11);  slice_scatter_268 = copy_98 = None
        clamp_min_55 = torch.ops.aten.clamp_min.default(exp_21, 1e-06)
        slice_1460 = torch.ops.aten.slice.Tensor(primals_1, 1, 11, 12)
        slice_1463 = torch.ops.aten.slice.Tensor(primals_3, 1, 11, 12)
        slice_1466 = torch.ops.aten.slice.Tensor(primals_4, 1, 11, 12)
        div_22 = torch.ops.aten.div.Tensor(slice_1460, clamp_min_55);  slice_1460 = None
        mul_154 = torch.ops.aten.mul.Tensor(add_80, 0.95)
        mul_155 = torch.ops.aten.mul.Tensor(slice_1463, 0.05);  slice_1463 = None
        add_88 = torch.ops.aten.add.Tensor(mul_154, mul_155);  mul_154 = mul_155 = None
        mul_156 = torch.ops.aten.mul.Tensor(add_81, 0.95);  add_81 = None
        mul_157 = torch.ops.aten.mul.Tensor(div_22, 0.05)
        add_89 = torch.ops.aten.add.Tensor(mul_156, mul_157);  mul_156 = mul_157 = None
        sub_44 = torch.ops.aten.sub.Tensor(div_22, 1.0)
        mul_158 = torch.ops.aten.mul.Tensor(clamp_min_51, 0.95);  clamp_min_51 = None
        mul_159 = torch.ops.aten.mul.Tensor(sub_44, sub_44)
        mul_160 = torch.ops.aten.mul.Tensor(mul_159, 0.05);  mul_159 = None
        add_90 = torch.ops.aten.add.Tensor(mul_158, mul_160);  mul_158 = mul_160 = None
        clamp_min_56 = torch.ops.aten.clamp_min.default(add_90, 0.0)
        sub_45 = torch.ops.aten.sub.Tensor(add_89, 1.5)
        mul_161 = torch.ops.aten.mul.Tensor(sub_45, 4.0);  sub_45 = None
        sub_46 = torch.ops.aten.sub.Tensor(clamp_min_56, 0.1)
        mul_162 = torch.ops.aten.mul.Tensor(sub_46, 2.0);  sub_46 = None
        add_91 = torch.ops.aten.add.Tensor(mul_161, mul_162);  mul_161 = mul_162 = None
        sigmoid_11 = torch.ops.aten.sigmoid.default(add_91);  add_91 = None
        mul_163 = torch.ops.aten.mul.Tensor(sigmoid_11, 0.25)
        add_92 = torch.ops.aten.add.Tensor(mul_163, 0.01);  mul_163 = None
        add_93 = torch.ops.aten.add.Tensor(clamp_min_54, add_92);  clamp_min_54 = add_92 = None
        add_94 = torch.ops.aten.add.Tensor(add_93, clamp_min_55)
        clamp_min_57 = torch.ops.aten.clamp_min.default(add_94, 1e-06);  add_94 = None
        div_23 = torch.ops.aten.div.Tensor(add_93, clamp_min_57);  clamp_min_57 = None
        mul_164 = torch.ops.aten.mul.Tensor(add_88, slice_1466);  slice_1466 = None
        mul_165 = torch.ops.aten.mul.Tensor(mul_164, sub_44);  mul_164 = sub_44 = None
        mul_166 = torch.ops.aten.mul.Tensor(mul_165, 0.02);  mul_165 = None
        add_95 = torch.ops.aten.add.Tensor(clamp_max_10, mul_166);  clamp_max_10 = mul_166 = None
        clamp_min_58 = torch.ops.aten.clamp_min.default(add_95, -8.0)
        clamp_max_11 = torch.ops.aten.clamp_max.default(clamp_min_58, 8.0);  clamp_min_58 = None
        exp_23 = torch.ops.aten.exp.default(clamp_max_11)
        sub_47 = torch.ops.aten.sub.Tensor(1.0, div_23)
        mul_167 = torch.ops.aten.mul.Tensor(sub_47, add_93);  sub_47 = None
        clamp_min_59 = torch.ops.aten.clamp_min.default(mul_167, 1e-06);  mul_167 = None
        slice_1472 = torch.ops.aten.slice.Tensor(slice_scatter_271, 1, 11, 12)
        copy_99 = torch.ops.aten.copy.default(slice_1472, div_23);  slice_1472 = div_23 = None
        slice_scatter_298 = torch.ops.aten.slice_scatter.default(slice_scatter_271, copy_99, 1, 11, 12);  slice_scatter_271 = copy_99 = None
        slice_1486 = torch.ops.aten.slice.Tensor(slice_scatter_274, 1, 11, 12)
        copy_100 = torch.ops.aten.copy.default(slice_1486, div_22);  slice_1486 = None
        slice_scatter_301 = torch.ops.aten.slice_scatter.default(slice_scatter_274, copy_100, 1, 11, 12);  slice_scatter_274 = copy_100 = None
        slice_1500 = torch.ops.aten.slice.Tensor(slice_scatter_277, 1, 11, 12)
        copy_101 = torch.ops.aten.copy.default(slice_1500, sigmoid_11);  slice_1500 = None
        slice_scatter_304 = torch.ops.aten.slice_scatter.default(slice_scatter_277, copy_101, 1, 11, 12);  slice_scatter_277 = copy_101 = None
        slice_1514 = torch.ops.aten.slice.Tensor(slice_scatter_280, 1, 11, 12)
        copy_102 = torch.ops.aten.copy.default(slice_1514, clamp_min_55);  slice_1514 = None
        slice_scatter_307 = torch.ops.aten.slice_scatter.default(slice_scatter_280, copy_102, 1, 11, 12);  slice_scatter_280 = copy_102 = None
        slice_1528 = torch.ops.aten.slice.Tensor(slice_scatter_283, 1, 11, 12)
        copy_103 = torch.ops.aten.copy.default(slice_1528, exp_23);  slice_1528 = None
        slice_scatter_310 = torch.ops.aten.slice_scatter.default(slice_scatter_283, copy_103, 1, 11, 12);  slice_scatter_283 = copy_103 = None
        slice_1542 = torch.ops.aten.slice.Tensor(slice_scatter_286, 1, 11, 12)
        copy_104 = torch.ops.aten.copy.default(slice_1542, clamp_min_59);  slice_1542 = None
        slice_scatter_313 = torch.ops.aten.slice_scatter.default(slice_scatter_286, copy_104, 1, 11, 12);  slice_scatter_286 = copy_104 = None
        slice_1556 = torch.ops.aten.slice.Tensor(slice_scatter_289, 1, 11, 12)
        copy_105 = torch.ops.aten.copy.default(slice_1556, add_89);  slice_1556 = None
        slice_scatter_316 = torch.ops.aten.slice_scatter.default(slice_scatter_289, copy_105, 1, 11, 12);  slice_scatter_289 = copy_105 = None
        slice_1570 = torch.ops.aten.slice.Tensor(slice_scatter_292, 1, 11, 12)
        copy_106 = torch.ops.aten.copy.default(slice_1570, clamp_min_56);  slice_1570 = None
        slice_scatter_319 = torch.ops.aten.slice_scatter.default(slice_scatter_292, copy_106, 1, 11, 12);  slice_scatter_292 = copy_106 = None
        slice_1584 = torch.ops.aten.slice.Tensor(slice_scatter_295, 1, 11, 12)
        copy_107 = torch.ops.aten.copy.default(slice_1584, add_88);  slice_1584 = None
        slice_scatter_322 = torch.ops.aten.slice_scatter.default(slice_scatter_295, copy_107, 1, 11, 12);  slice_scatter_295 = copy_107 = None
        clamp_min_60 = torch.ops.aten.clamp_min.default(exp_23, 1e-06)
        slice_1595 = torch.ops.aten.slice.Tensor(primals_1, 1, 12, 13)
        slice_1598 = torch.ops.aten.slice.Tensor(primals_3, 1, 12, 13)
        slice_1601 = torch.ops.aten.slice.Tensor(primals_4, 1, 12, 13)
        div_24 = torch.ops.aten.div.Tensor(slice_1595, clamp_min_60);  slice_1595 = None
        mul_168 = torch.ops.aten.mul.Tensor(add_88, 0.95)
        mul_169 = torch.ops.aten.mul.Tensor(slice_1598, 0.05);  slice_1598 = None
        add_96 = torch.ops.aten.add.Tensor(mul_168, mul_169);  mul_168 = mul_169 = None
        mul_170 = torch.ops.aten.mul.Tensor(add_89, 0.95);  add_89 = None
        mul_171 = torch.ops.aten.mul.Tensor(div_24, 0.05)
        add_97 = torch.ops.aten.add.Tensor(mul_170, mul_171);  mul_170 = mul_171 = None
        sub_48 = torch.ops.aten.sub.Tensor(div_24, 1.0)
        mul_172 = torch.ops.aten.mul.Tensor(clamp_min_56, 0.95);  clamp_min_56 = None
        mul_173 = torch.ops.aten.mul.Tensor(sub_48, sub_48)
        mul_174 = torch.ops.aten.mul.Tensor(mul_173, 0.05);  mul_173 = None
        add_98 = torch.ops.aten.add.Tensor(mul_172, mul_174);  mul_172 = mul_174 = None
        clamp_min_61 = torch.ops.aten.clamp_min.default(add_98, 0.0)
        sub_49 = torch.ops.aten.sub.Tensor(add_97, 1.5)
        mul_175 = torch.ops.aten.mul.Tensor(sub_49, 4.0);  sub_49 = None
        sub_50 = torch.ops.aten.sub.Tensor(clamp_min_61, 0.1)
        mul_176 = torch.ops.aten.mul.Tensor(sub_50, 2.0);  sub_50 = None
        add_99 = torch.ops.aten.add.Tensor(mul_175, mul_176);  mul_175 = mul_176 = None
        sigmoid_12 = torch.ops.aten.sigmoid.default(add_99);  add_99 = None
        mul_177 = torch.ops.aten.mul.Tensor(sigmoid_12, 0.25)
        add_100 = torch.ops.aten.add.Tensor(mul_177, 0.01);  mul_177 = None
        add_101 = torch.ops.aten.add.Tensor(clamp_min_59, add_100);  clamp_min_59 = add_100 = None
        add_102 = torch.ops.aten.add.Tensor(add_101, clamp_min_60)
        clamp_min_62 = torch.ops.aten.clamp_min.default(add_102, 1e-06);  add_102 = None
        div_25 = torch.ops.aten.div.Tensor(add_101, clamp_min_62);  clamp_min_62 = None
        mul_178 = torch.ops.aten.mul.Tensor(add_96, slice_1601);  slice_1601 = None
        mul_179 = torch.ops.aten.mul.Tensor(mul_178, sub_48);  mul_178 = sub_48 = None
        mul_180 = torch.ops.aten.mul.Tensor(mul_179, 0.02);  mul_179 = None
        add_103 = torch.ops.aten.add.Tensor(clamp_max_11, mul_180);  clamp_max_11 = mul_180 = None
        clamp_min_63 = torch.ops.aten.clamp_min.default(add_103, -8.0)
        clamp_max_12 = torch.ops.aten.clamp_max.default(clamp_min_63, 8.0);  clamp_min_63 = None
        exp_25 = torch.ops.aten.exp.default(clamp_max_12)
        sub_51 = torch.ops.aten.sub.Tensor(1.0, div_25)
        mul_181 = torch.ops.aten.mul.Tensor(sub_51, add_101);  sub_51 = None
        clamp_min_64 = torch.ops.aten.clamp_min.default(mul_181, 1e-06);  mul_181 = None
        slice_1607 = torch.ops.aten.slice.Tensor(slice_scatter_298, 1, 12, 13)
        copy_108 = torch.ops.aten.copy.default(slice_1607, div_25);  slice_1607 = div_25 = None
        slice_scatter_325 = torch.ops.aten.slice_scatter.default(slice_scatter_298, copy_108, 1, 12, 13);  slice_scatter_298 = copy_108 = None
        slice_1621 = torch.ops.aten.slice.Tensor(slice_scatter_301, 1, 12, 13)
        copy_109 = torch.ops.aten.copy.default(slice_1621, div_24);  slice_1621 = None
        slice_scatter_328 = torch.ops.aten.slice_scatter.default(slice_scatter_301, copy_109, 1, 12, 13);  slice_scatter_301 = copy_109 = None
        slice_1635 = torch.ops.aten.slice.Tensor(slice_scatter_304, 1, 12, 13)
        copy_110 = torch.ops.aten.copy.default(slice_1635, sigmoid_12);  slice_1635 = None
        slice_scatter_331 = torch.ops.aten.slice_scatter.default(slice_scatter_304, copy_110, 1, 12, 13);  slice_scatter_304 = copy_110 = None
        slice_1649 = torch.ops.aten.slice.Tensor(slice_scatter_307, 1, 12, 13)
        copy_111 = torch.ops.aten.copy.default(slice_1649, clamp_min_60);  slice_1649 = None
        slice_scatter_334 = torch.ops.aten.slice_scatter.default(slice_scatter_307, copy_111, 1, 12, 13);  slice_scatter_307 = copy_111 = None
        slice_1663 = torch.ops.aten.slice.Tensor(slice_scatter_310, 1, 12, 13)
        copy_112 = torch.ops.aten.copy.default(slice_1663, exp_25);  slice_1663 = None
        slice_scatter_337 = torch.ops.aten.slice_scatter.default(slice_scatter_310, copy_112, 1, 12, 13);  slice_scatter_310 = copy_112 = None
        slice_1677 = torch.ops.aten.slice.Tensor(slice_scatter_313, 1, 12, 13)
        copy_113 = torch.ops.aten.copy.default(slice_1677, clamp_min_64);  slice_1677 = None
        slice_scatter_340 = torch.ops.aten.slice_scatter.default(slice_scatter_313, copy_113, 1, 12, 13);  slice_scatter_313 = copy_113 = None
        slice_1691 = torch.ops.aten.slice.Tensor(slice_scatter_316, 1, 12, 13)
        copy_114 = torch.ops.aten.copy.default(slice_1691, add_97);  slice_1691 = None
        slice_scatter_343 = torch.ops.aten.slice_scatter.default(slice_scatter_316, copy_114, 1, 12, 13);  slice_scatter_316 = copy_114 = None
        slice_1705 = torch.ops.aten.slice.Tensor(slice_scatter_319, 1, 12, 13)
        copy_115 = torch.ops.aten.copy.default(slice_1705, clamp_min_61);  slice_1705 = None
        slice_scatter_346 = torch.ops.aten.slice_scatter.default(slice_scatter_319, copy_115, 1, 12, 13);  slice_scatter_319 = copy_115 = None
        slice_1719 = torch.ops.aten.slice.Tensor(slice_scatter_322, 1, 12, 13)
        copy_116 = torch.ops.aten.copy.default(slice_1719, add_96);  slice_1719 = None
        slice_scatter_349 = torch.ops.aten.slice_scatter.default(slice_scatter_322, copy_116, 1, 12, 13);  slice_scatter_322 = copy_116 = None
        clamp_min_65 = torch.ops.aten.clamp_min.default(exp_25, 1e-06)
        slice_1730 = torch.ops.aten.slice.Tensor(primals_1, 1, 13, 14)
        slice_1733 = torch.ops.aten.slice.Tensor(primals_3, 1, 13, 14)
        slice_1736 = torch.ops.aten.slice.Tensor(primals_4, 1, 13, 14)
        div_26 = torch.ops.aten.div.Tensor(slice_1730, clamp_min_65);  slice_1730 = None
        mul_182 = torch.ops.aten.mul.Tensor(add_96, 0.95)
        mul_183 = torch.ops.aten.mul.Tensor(slice_1733, 0.05);  slice_1733 = None
        add_104 = torch.ops.aten.add.Tensor(mul_182, mul_183);  mul_182 = mul_183 = None
        mul_184 = torch.ops.aten.mul.Tensor(add_97, 0.95);  add_97 = None
        mul_185 = torch.ops.aten.mul.Tensor(div_26, 0.05)
        add_105 = torch.ops.aten.add.Tensor(mul_184, mul_185);  mul_184 = mul_185 = None
        sub_52 = torch.ops.aten.sub.Tensor(div_26, 1.0)
        mul_186 = torch.ops.aten.mul.Tensor(clamp_min_61, 0.95);  clamp_min_61 = None
        mul_187 = torch.ops.aten.mul.Tensor(sub_52, sub_52)
        mul_188 = torch.ops.aten.mul.Tensor(mul_187, 0.05);  mul_187 = None
        add_106 = torch.ops.aten.add.Tensor(mul_186, mul_188);  mul_186 = mul_188 = None
        clamp_min_66 = torch.ops.aten.clamp_min.default(add_106, 0.0)
        sub_53 = torch.ops.aten.sub.Tensor(add_105, 1.5)
        mul_189 = torch.ops.aten.mul.Tensor(sub_53, 4.0);  sub_53 = None
        sub_54 = torch.ops.aten.sub.Tensor(clamp_min_66, 0.1)
        mul_190 = torch.ops.aten.mul.Tensor(sub_54, 2.0);  sub_54 = None
        add_107 = torch.ops.aten.add.Tensor(mul_189, mul_190);  mul_189 = mul_190 = None
        sigmoid_13 = torch.ops.aten.sigmoid.default(add_107);  add_107 = None
        mul_191 = torch.ops.aten.mul.Tensor(sigmoid_13, 0.25)
        add_108 = torch.ops.aten.add.Tensor(mul_191, 0.01);  mul_191 = None
        add_109 = torch.ops.aten.add.Tensor(clamp_min_64, add_108);  clamp_min_64 = add_108 = None
        add_110 = torch.ops.aten.add.Tensor(add_109, clamp_min_65)
        clamp_min_67 = torch.ops.aten.clamp_min.default(add_110, 1e-06);  add_110 = None
        div_27 = torch.ops.aten.div.Tensor(add_109, clamp_min_67);  clamp_min_67 = None
        mul_192 = torch.ops.aten.mul.Tensor(add_104, slice_1736);  slice_1736 = None
        mul_193 = torch.ops.aten.mul.Tensor(mul_192, sub_52);  mul_192 = sub_52 = None
        mul_194 = torch.ops.aten.mul.Tensor(mul_193, 0.02);  mul_193 = None
        add_111 = torch.ops.aten.add.Tensor(clamp_max_12, mul_194);  clamp_max_12 = mul_194 = None
        clamp_min_68 = torch.ops.aten.clamp_min.default(add_111, -8.0)
        clamp_max_13 = torch.ops.aten.clamp_max.default(clamp_min_68, 8.0);  clamp_min_68 = None
        exp_27 = torch.ops.aten.exp.default(clamp_max_13)
        sub_55 = torch.ops.aten.sub.Tensor(1.0, div_27)
        mul_195 = torch.ops.aten.mul.Tensor(sub_55, add_109);  sub_55 = None
        clamp_min_69 = torch.ops.aten.clamp_min.default(mul_195, 1e-06);  mul_195 = None
        slice_1742 = torch.ops.aten.slice.Tensor(slice_scatter_325, 1, 13, 14)
        copy_117 = torch.ops.aten.copy.default(slice_1742, div_27);  slice_1742 = div_27 = None
        slice_scatter_352 = torch.ops.aten.slice_scatter.default(slice_scatter_325, copy_117, 1, 13, 14);  slice_scatter_325 = copy_117 = None
        slice_1756 = torch.ops.aten.slice.Tensor(slice_scatter_328, 1, 13, 14)
        copy_118 = torch.ops.aten.copy.default(slice_1756, div_26);  slice_1756 = None
        slice_scatter_355 = torch.ops.aten.slice_scatter.default(slice_scatter_328, copy_118, 1, 13, 14);  slice_scatter_328 = copy_118 = None
        slice_1770 = torch.ops.aten.slice.Tensor(slice_scatter_331, 1, 13, 14)
        copy_119 = torch.ops.aten.copy.default(slice_1770, sigmoid_13);  slice_1770 = None
        slice_scatter_358 = torch.ops.aten.slice_scatter.default(slice_scatter_331, copy_119, 1, 13, 14);  slice_scatter_331 = copy_119 = None
        slice_1784 = torch.ops.aten.slice.Tensor(slice_scatter_334, 1, 13, 14)
        copy_120 = torch.ops.aten.copy.default(slice_1784, clamp_min_65);  slice_1784 = None
        slice_scatter_361 = torch.ops.aten.slice_scatter.default(slice_scatter_334, copy_120, 1, 13, 14);  slice_scatter_334 = copy_120 = None
        slice_1798 = torch.ops.aten.slice.Tensor(slice_scatter_337, 1, 13, 14)
        copy_121 = torch.ops.aten.copy.default(slice_1798, exp_27);  slice_1798 = None
        slice_scatter_364 = torch.ops.aten.slice_scatter.default(slice_scatter_337, copy_121, 1, 13, 14);  slice_scatter_337 = copy_121 = None
        slice_1812 = torch.ops.aten.slice.Tensor(slice_scatter_340, 1, 13, 14)
        copy_122 = torch.ops.aten.copy.default(slice_1812, clamp_min_69);  slice_1812 = None
        slice_scatter_367 = torch.ops.aten.slice_scatter.default(slice_scatter_340, copy_122, 1, 13, 14);  slice_scatter_340 = copy_122 = None
        slice_1826 = torch.ops.aten.slice.Tensor(slice_scatter_343, 1, 13, 14)
        copy_123 = torch.ops.aten.copy.default(slice_1826, add_105);  slice_1826 = None
        slice_scatter_370 = torch.ops.aten.slice_scatter.default(slice_scatter_343, copy_123, 1, 13, 14);  slice_scatter_343 = copy_123 = None
        slice_1840 = torch.ops.aten.slice.Tensor(slice_scatter_346, 1, 13, 14)
        copy_124 = torch.ops.aten.copy.default(slice_1840, clamp_min_66);  slice_1840 = None
        slice_scatter_373 = torch.ops.aten.slice_scatter.default(slice_scatter_346, copy_124, 1, 13, 14);  slice_scatter_346 = copy_124 = None
        slice_1854 = torch.ops.aten.slice.Tensor(slice_scatter_349, 1, 13, 14)
        copy_125 = torch.ops.aten.copy.default(slice_1854, add_104);  slice_1854 = None
        slice_scatter_376 = torch.ops.aten.slice_scatter.default(slice_scatter_349, copy_125, 1, 13, 14);  slice_scatter_349 = copy_125 = None
        clamp_min_70 = torch.ops.aten.clamp_min.default(exp_27, 1e-06)
        slice_1865 = torch.ops.aten.slice.Tensor(primals_1, 1, 14, 15)
        slice_1868 = torch.ops.aten.slice.Tensor(primals_3, 1, 14, 15)
        slice_1871 = torch.ops.aten.slice.Tensor(primals_4, 1, 14, 15)
        div_28 = torch.ops.aten.div.Tensor(slice_1865, clamp_min_70);  slice_1865 = None
        mul_196 = torch.ops.aten.mul.Tensor(add_104, 0.95)
        mul_197 = torch.ops.aten.mul.Tensor(slice_1868, 0.05);  slice_1868 = None
        add_112 = torch.ops.aten.add.Tensor(mul_196, mul_197);  mul_196 = mul_197 = None
        mul_198 = torch.ops.aten.mul.Tensor(add_105, 0.95);  add_105 = None
        mul_199 = torch.ops.aten.mul.Tensor(div_28, 0.05)
        add_113 = torch.ops.aten.add.Tensor(mul_198, mul_199);  mul_198 = mul_199 = None
        sub_56 = torch.ops.aten.sub.Tensor(div_28, 1.0)
        mul_200 = torch.ops.aten.mul.Tensor(clamp_min_66, 0.95);  clamp_min_66 = None
        mul_201 = torch.ops.aten.mul.Tensor(sub_56, sub_56)
        mul_202 = torch.ops.aten.mul.Tensor(mul_201, 0.05);  mul_201 = None
        add_114 = torch.ops.aten.add.Tensor(mul_200, mul_202);  mul_200 = mul_202 = None
        clamp_min_71 = torch.ops.aten.clamp_min.default(add_114, 0.0)
        sub_57 = torch.ops.aten.sub.Tensor(add_113, 1.5)
        mul_203 = torch.ops.aten.mul.Tensor(sub_57, 4.0);  sub_57 = None
        sub_58 = torch.ops.aten.sub.Tensor(clamp_min_71, 0.1)
        mul_204 = torch.ops.aten.mul.Tensor(sub_58, 2.0);  sub_58 = None
        add_115 = torch.ops.aten.add.Tensor(mul_203, mul_204);  mul_203 = mul_204 = None
        sigmoid_14 = torch.ops.aten.sigmoid.default(add_115);  add_115 = None
        mul_205 = torch.ops.aten.mul.Tensor(sigmoid_14, 0.25)
        add_116 = torch.ops.aten.add.Tensor(mul_205, 0.01);  mul_205 = None
        add_117 = torch.ops.aten.add.Tensor(clamp_min_69, add_116);  clamp_min_69 = add_116 = None
        add_118 = torch.ops.aten.add.Tensor(add_117, clamp_min_70)
        clamp_min_72 = torch.ops.aten.clamp_min.default(add_118, 1e-06);  add_118 = None
        div_29 = torch.ops.aten.div.Tensor(add_117, clamp_min_72);  clamp_min_72 = None
        mul_206 = torch.ops.aten.mul.Tensor(add_112, slice_1871);  slice_1871 = None
        mul_207 = torch.ops.aten.mul.Tensor(mul_206, sub_56);  mul_206 = sub_56 = None
        mul_208 = torch.ops.aten.mul.Tensor(mul_207, 0.02);  mul_207 = None
        add_119 = torch.ops.aten.add.Tensor(clamp_max_13, mul_208);  clamp_max_13 = mul_208 = None
        clamp_min_73 = torch.ops.aten.clamp_min.default(add_119, -8.0)
        clamp_max_14 = torch.ops.aten.clamp_max.default(clamp_min_73, 8.0);  clamp_min_73 = None
        exp_29 = torch.ops.aten.exp.default(clamp_max_14)
        sub_59 = torch.ops.aten.sub.Tensor(1.0, div_29)
        mul_209 = torch.ops.aten.mul.Tensor(sub_59, add_117);  sub_59 = None
        clamp_min_74 = torch.ops.aten.clamp_min.default(mul_209, 1e-06);  mul_209 = None
        slice_1877 = torch.ops.aten.slice.Tensor(slice_scatter_352, 1, 14, 15)
        copy_126 = torch.ops.aten.copy.default(slice_1877, div_29);  slice_1877 = div_29 = None
        slice_scatter_379 = torch.ops.aten.slice_scatter.default(slice_scatter_352, copy_126, 1, 14, 15);  slice_scatter_352 = copy_126 = None
        slice_1891 = torch.ops.aten.slice.Tensor(slice_scatter_355, 1, 14, 15)
        copy_127 = torch.ops.aten.copy.default(slice_1891, div_28);  slice_1891 = None
        slice_scatter_382 = torch.ops.aten.slice_scatter.default(slice_scatter_355, copy_127, 1, 14, 15);  slice_scatter_355 = copy_127 = None
        slice_1905 = torch.ops.aten.slice.Tensor(slice_scatter_358, 1, 14, 15)
        copy_128 = torch.ops.aten.copy.default(slice_1905, sigmoid_14);  slice_1905 = None
        slice_scatter_385 = torch.ops.aten.slice_scatter.default(slice_scatter_358, copy_128, 1, 14, 15);  slice_scatter_358 = copy_128 = None
        slice_1919 = torch.ops.aten.slice.Tensor(slice_scatter_361, 1, 14, 15)
        copy_129 = torch.ops.aten.copy.default(slice_1919, clamp_min_70);  slice_1919 = None
        slice_scatter_388 = torch.ops.aten.slice_scatter.default(slice_scatter_361, copy_129, 1, 14, 15);  slice_scatter_361 = copy_129 = None
        slice_1933 = torch.ops.aten.slice.Tensor(slice_scatter_364, 1, 14, 15)
        copy_130 = torch.ops.aten.copy.default(slice_1933, exp_29);  slice_1933 = None
        slice_scatter_391 = torch.ops.aten.slice_scatter.default(slice_scatter_364, copy_130, 1, 14, 15);  slice_scatter_364 = copy_130 = None
        slice_1947 = torch.ops.aten.slice.Tensor(slice_scatter_367, 1, 14, 15)
        copy_131 = torch.ops.aten.copy.default(slice_1947, clamp_min_74);  slice_1947 = None
        slice_scatter_394 = torch.ops.aten.slice_scatter.default(slice_scatter_367, copy_131, 1, 14, 15);  slice_scatter_367 = copy_131 = None
        slice_1961 = torch.ops.aten.slice.Tensor(slice_scatter_370, 1, 14, 15)
        copy_132 = torch.ops.aten.copy.default(slice_1961, add_113);  slice_1961 = None
        slice_scatter_397 = torch.ops.aten.slice_scatter.default(slice_scatter_370, copy_132, 1, 14, 15);  slice_scatter_370 = copy_132 = None
        slice_1975 = torch.ops.aten.slice.Tensor(slice_scatter_373, 1, 14, 15)
        copy_133 = torch.ops.aten.copy.default(slice_1975, clamp_min_71);  slice_1975 = None
        slice_scatter_400 = torch.ops.aten.slice_scatter.default(slice_scatter_373, copy_133, 1, 14, 15);  slice_scatter_373 = copy_133 = None
        slice_1989 = torch.ops.aten.slice.Tensor(slice_scatter_376, 1, 14, 15)
        copy_134 = torch.ops.aten.copy.default(slice_1989, add_112);  slice_1989 = None
        slice_scatter_403 = torch.ops.aten.slice_scatter.default(slice_scatter_376, copy_134, 1, 14, 15);  slice_scatter_376 = copy_134 = None
        clamp_min_75 = torch.ops.aten.clamp_min.default(exp_29, 1e-06)
        slice_2000 = torch.ops.aten.slice.Tensor(primals_1, 1, 15, 16)
        slice_2003 = torch.ops.aten.slice.Tensor(primals_3, 1, 15, 16)
        slice_2006 = torch.ops.aten.slice.Tensor(primals_4, 1, 15, 16)
        div_30 = torch.ops.aten.div.Tensor(slice_2000, clamp_min_75);  slice_2000 = None
        mul_210 = torch.ops.aten.mul.Tensor(add_112, 0.95)
        mul_211 = torch.ops.aten.mul.Tensor(slice_2003, 0.05);  slice_2003 = None
        add_120 = torch.ops.aten.add.Tensor(mul_210, mul_211);  mul_210 = mul_211 = None
        mul_212 = torch.ops.aten.mul.Tensor(add_113, 0.95);  add_113 = None
        mul_213 = torch.ops.aten.mul.Tensor(div_30, 0.05)
        add_121 = torch.ops.aten.add.Tensor(mul_212, mul_213);  mul_212 = mul_213 = None
        sub_60 = torch.ops.aten.sub.Tensor(div_30, 1.0)
        mul_214 = torch.ops.aten.mul.Tensor(clamp_min_71, 0.95);  clamp_min_71 = None
        mul_215 = torch.ops.aten.mul.Tensor(sub_60, sub_60)
        mul_216 = torch.ops.aten.mul.Tensor(mul_215, 0.05);  mul_215 = None
        add_122 = torch.ops.aten.add.Tensor(mul_214, mul_216);  mul_214 = mul_216 = None
        clamp_min_76 = torch.ops.aten.clamp_min.default(add_122, 0.0)
        sub_61 = torch.ops.aten.sub.Tensor(add_121, 1.5)
        mul_217 = torch.ops.aten.mul.Tensor(sub_61, 4.0);  sub_61 = None
        sub_62 = torch.ops.aten.sub.Tensor(clamp_min_76, 0.1)
        mul_218 = torch.ops.aten.mul.Tensor(sub_62, 2.0);  sub_62 = None
        add_123 = torch.ops.aten.add.Tensor(mul_217, mul_218);  mul_217 = mul_218 = None
        sigmoid_15 = torch.ops.aten.sigmoid.default(add_123);  add_123 = None
        mul_219 = torch.ops.aten.mul.Tensor(sigmoid_15, 0.25)
        add_124 = torch.ops.aten.add.Tensor(mul_219, 0.01);  mul_219 = None
        add_125 = torch.ops.aten.add.Tensor(clamp_min_74, add_124);  clamp_min_74 = add_124 = None
        add_126 = torch.ops.aten.add.Tensor(add_125, clamp_min_75)
        clamp_min_77 = torch.ops.aten.clamp_min.default(add_126, 1e-06);  add_126 = None
        div_31 = torch.ops.aten.div.Tensor(add_125, clamp_min_77);  clamp_min_77 = None
        mul_220 = torch.ops.aten.mul.Tensor(add_120, slice_2006);  slice_2006 = None
        mul_221 = torch.ops.aten.mul.Tensor(mul_220, sub_60);  mul_220 = sub_60 = None
        mul_222 = torch.ops.aten.mul.Tensor(mul_221, 0.02);  mul_221 = None
        add_127 = torch.ops.aten.add.Tensor(clamp_max_14, mul_222);  clamp_max_14 = mul_222 = None
        clamp_min_78 = torch.ops.aten.clamp_min.default(add_127, -8.0)
        clamp_max_15 = torch.ops.aten.clamp_max.default(clamp_min_78, 8.0);  clamp_min_78 = None
        exp_31 = torch.ops.aten.exp.default(clamp_max_15)
        sub_63 = torch.ops.aten.sub.Tensor(1.0, div_31)
        mul_223 = torch.ops.aten.mul.Tensor(sub_63, add_125);  sub_63 = None
        clamp_min_79 = torch.ops.aten.clamp_min.default(mul_223, 1e-06);  mul_223 = None
        slice_2012 = torch.ops.aten.slice.Tensor(slice_scatter_379, 1, 15, 16)
        copy_135 = torch.ops.aten.copy.default(slice_2012, div_31);  slice_2012 = div_31 = None
        slice_scatter_406 = torch.ops.aten.slice_scatter.default(slice_scatter_379, copy_135, 1, 15, 16);  slice_scatter_379 = copy_135 = None
        slice_2026 = torch.ops.aten.slice.Tensor(slice_scatter_382, 1, 15, 16)
        copy_136 = torch.ops.aten.copy.default(slice_2026, div_30);  slice_2026 = None
        slice_scatter_409 = torch.ops.aten.slice_scatter.default(slice_scatter_382, copy_136, 1, 15, 16);  slice_scatter_382 = copy_136 = None
        slice_2040 = torch.ops.aten.slice.Tensor(slice_scatter_385, 1, 15, 16)
        copy_137 = torch.ops.aten.copy.default(slice_2040, sigmoid_15);  slice_2040 = None
        slice_scatter_412 = torch.ops.aten.slice_scatter.default(slice_scatter_385, copy_137, 1, 15, 16);  slice_scatter_385 = copy_137 = None
        slice_2054 = torch.ops.aten.slice.Tensor(slice_scatter_388, 1, 15, 16)
        copy_138 = torch.ops.aten.copy.default(slice_2054, clamp_min_75);  slice_2054 = None
        slice_scatter_415 = torch.ops.aten.slice_scatter.default(slice_scatter_388, copy_138, 1, 15, 16);  slice_scatter_388 = copy_138 = None
        slice_2068 = torch.ops.aten.slice.Tensor(slice_scatter_391, 1, 15, 16)
        copy_139 = torch.ops.aten.copy.default(slice_2068, exp_31);  slice_2068 = None
        slice_scatter_418 = torch.ops.aten.slice_scatter.default(slice_scatter_391, copy_139, 1, 15, 16);  slice_scatter_391 = copy_139 = None
        slice_2082 = torch.ops.aten.slice.Tensor(slice_scatter_394, 1, 15, 16)
        copy_140 = torch.ops.aten.copy.default(slice_2082, clamp_min_79);  slice_2082 = None
        slice_scatter_421 = torch.ops.aten.slice_scatter.default(slice_scatter_394, copy_140, 1, 15, 16);  slice_scatter_394 = copy_140 = None
        slice_2096 = torch.ops.aten.slice.Tensor(slice_scatter_397, 1, 15, 16)
        copy_141 = torch.ops.aten.copy.default(slice_2096, add_121);  slice_2096 = None
        slice_scatter_424 = torch.ops.aten.slice_scatter.default(slice_scatter_397, copy_141, 1, 15, 16);  slice_scatter_397 = copy_141 = None
        slice_2110 = torch.ops.aten.slice.Tensor(slice_scatter_400, 1, 15, 16)
        copy_142 = torch.ops.aten.copy.default(slice_2110, clamp_min_76);  slice_2110 = None
        slice_scatter_427 = torch.ops.aten.slice_scatter.default(slice_scatter_400, copy_142, 1, 15, 16);  slice_scatter_400 = copy_142 = None
        slice_2124 = torch.ops.aten.slice.Tensor(slice_scatter_403, 1, 15, 16)
        copy_143 = torch.ops.aten.copy.default(slice_2124, add_120);  slice_2124 = None
        slice_scatter_430 = torch.ops.aten.slice_scatter.default(slice_scatter_403, copy_143, 1, 15, 16);  slice_scatter_403 = copy_143 = None
        clamp_min_80 = torch.ops.aten.clamp_min.default(exp_31, 1e-06)
        slice_2135 = torch.ops.aten.slice.Tensor(primals_1, 1, 16, 17)
        slice_2138 = torch.ops.aten.slice.Tensor(primals_3, 1, 16, 17)
        slice_2141 = torch.ops.aten.slice.Tensor(primals_4, 1, 16, 17)
        div_32 = torch.ops.aten.div.Tensor(slice_2135, clamp_min_80);  slice_2135 = None
        mul_224 = torch.ops.aten.mul.Tensor(add_120, 0.95)
        mul_225 = torch.ops.aten.mul.Tensor(slice_2138, 0.05);  slice_2138 = None
        add_128 = torch.ops.aten.add.Tensor(mul_224, mul_225);  mul_224 = mul_225 = None
        mul_226 = torch.ops.aten.mul.Tensor(add_121, 0.95);  add_121 = None
        mul_227 = torch.ops.aten.mul.Tensor(div_32, 0.05)
        add_129 = torch.ops.aten.add.Tensor(mul_226, mul_227);  mul_226 = mul_227 = None
        sub_64 = torch.ops.aten.sub.Tensor(div_32, 1.0)
        mul_228 = torch.ops.aten.mul.Tensor(clamp_min_76, 0.95);  clamp_min_76 = None
        mul_229 = torch.ops.aten.mul.Tensor(sub_64, sub_64)
        mul_230 = torch.ops.aten.mul.Tensor(mul_229, 0.05);  mul_229 = None
        add_130 = torch.ops.aten.add.Tensor(mul_228, mul_230);  mul_228 = mul_230 = None
        clamp_min_81 = torch.ops.aten.clamp_min.default(add_130, 0.0)
        sub_65 = torch.ops.aten.sub.Tensor(add_129, 1.5)
        mul_231 = torch.ops.aten.mul.Tensor(sub_65, 4.0);  sub_65 = None
        sub_66 = torch.ops.aten.sub.Tensor(clamp_min_81, 0.1)
        mul_232 = torch.ops.aten.mul.Tensor(sub_66, 2.0);  sub_66 = None
        add_131 = torch.ops.aten.add.Tensor(mul_231, mul_232);  mul_231 = mul_232 = None
        sigmoid_16 = torch.ops.aten.sigmoid.default(add_131);  add_131 = None
        mul_233 = torch.ops.aten.mul.Tensor(sigmoid_16, 0.25)
        add_132 = torch.ops.aten.add.Tensor(mul_233, 0.01);  mul_233 = None
        add_133 = torch.ops.aten.add.Tensor(clamp_min_79, add_132);  clamp_min_79 = add_132 = None
        add_134 = torch.ops.aten.add.Tensor(add_133, clamp_min_80)
        clamp_min_82 = torch.ops.aten.clamp_min.default(add_134, 1e-06);  add_134 = None
        div_33 = torch.ops.aten.div.Tensor(add_133, clamp_min_82);  clamp_min_82 = None
        mul_234 = torch.ops.aten.mul.Tensor(add_128, slice_2141);  slice_2141 = None
        mul_235 = torch.ops.aten.mul.Tensor(mul_234, sub_64);  mul_234 = sub_64 = None
        mul_236 = torch.ops.aten.mul.Tensor(mul_235, 0.02);  mul_235 = None
        add_135 = torch.ops.aten.add.Tensor(clamp_max_15, mul_236);  clamp_max_15 = mul_236 = None
        clamp_min_83 = torch.ops.aten.clamp_min.default(add_135, -8.0)
        clamp_max_16 = torch.ops.aten.clamp_max.default(clamp_min_83, 8.0);  clamp_min_83 = None
        exp_33 = torch.ops.aten.exp.default(clamp_max_16)
        sub_67 = torch.ops.aten.sub.Tensor(1.0, div_33)
        mul_237 = torch.ops.aten.mul.Tensor(sub_67, add_133);  sub_67 = None
        clamp_min_84 = torch.ops.aten.clamp_min.default(mul_237, 1e-06);  mul_237 = None
        slice_2147 = torch.ops.aten.slice.Tensor(slice_scatter_406, 1, 16, 17)
        copy_144 = torch.ops.aten.copy.default(slice_2147, div_33);  slice_2147 = div_33 = None
        slice_scatter_433 = torch.ops.aten.slice_scatter.default(slice_scatter_406, copy_144, 1, 16, 17);  slice_scatter_406 = copy_144 = None
        slice_2161 = torch.ops.aten.slice.Tensor(slice_scatter_409, 1, 16, 17)
        copy_145 = torch.ops.aten.copy.default(slice_2161, div_32);  slice_2161 = None
        slice_scatter_436 = torch.ops.aten.slice_scatter.default(slice_scatter_409, copy_145, 1, 16, 17);  slice_scatter_409 = copy_145 = None
        slice_2175 = torch.ops.aten.slice.Tensor(slice_scatter_412, 1, 16, 17)
        copy_146 = torch.ops.aten.copy.default(slice_2175, sigmoid_16);  slice_2175 = None
        slice_scatter_439 = torch.ops.aten.slice_scatter.default(slice_scatter_412, copy_146, 1, 16, 17);  slice_scatter_412 = copy_146 = None
        slice_2189 = torch.ops.aten.slice.Tensor(slice_scatter_415, 1, 16, 17)
        copy_147 = torch.ops.aten.copy.default(slice_2189, clamp_min_80);  slice_2189 = None
        slice_scatter_442 = torch.ops.aten.slice_scatter.default(slice_scatter_415, copy_147, 1, 16, 17);  slice_scatter_415 = copy_147 = None
        slice_2203 = torch.ops.aten.slice.Tensor(slice_scatter_418, 1, 16, 17)
        copy_148 = torch.ops.aten.copy.default(slice_2203, exp_33);  slice_2203 = None
        slice_scatter_445 = torch.ops.aten.slice_scatter.default(slice_scatter_418, copy_148, 1, 16, 17);  slice_scatter_418 = copy_148 = None
        slice_2217 = torch.ops.aten.slice.Tensor(slice_scatter_421, 1, 16, 17)
        copy_149 = torch.ops.aten.copy.default(slice_2217, clamp_min_84);  slice_2217 = None
        slice_scatter_448 = torch.ops.aten.slice_scatter.default(slice_scatter_421, copy_149, 1, 16, 17);  slice_scatter_421 = copy_149 = None
        slice_2231 = torch.ops.aten.slice.Tensor(slice_scatter_424, 1, 16, 17)
        copy_150 = torch.ops.aten.copy.default(slice_2231, add_129);  slice_2231 = None
        slice_scatter_451 = torch.ops.aten.slice_scatter.default(slice_scatter_424, copy_150, 1, 16, 17);  slice_scatter_424 = copy_150 = None
        slice_2245 = torch.ops.aten.slice.Tensor(slice_scatter_427, 1, 16, 17)
        copy_151 = torch.ops.aten.copy.default(slice_2245, clamp_min_81);  slice_2245 = None
        slice_scatter_454 = torch.ops.aten.slice_scatter.default(slice_scatter_427, copy_151, 1, 16, 17);  slice_scatter_427 = copy_151 = None
        slice_2259 = torch.ops.aten.slice.Tensor(slice_scatter_430, 1, 16, 17)
        copy_152 = torch.ops.aten.copy.default(slice_2259, add_128);  slice_2259 = None
        slice_scatter_457 = torch.ops.aten.slice_scatter.default(slice_scatter_430, copy_152, 1, 16, 17);  slice_scatter_430 = copy_152 = None
        clamp_min_85 = torch.ops.aten.clamp_min.default(exp_33, 1e-06)
        slice_2270 = torch.ops.aten.slice.Tensor(primals_1, 1, 17, 18)
        slice_2273 = torch.ops.aten.slice.Tensor(primals_3, 1, 17, 18)
        slice_2276 = torch.ops.aten.slice.Tensor(primals_4, 1, 17, 18)
        div_34 = torch.ops.aten.div.Tensor(slice_2270, clamp_min_85);  slice_2270 = None
        mul_238 = torch.ops.aten.mul.Tensor(add_128, 0.95)
        mul_239 = torch.ops.aten.mul.Tensor(slice_2273, 0.05);  slice_2273 = None
        add_136 = torch.ops.aten.add.Tensor(mul_238, mul_239);  mul_238 = mul_239 = None
        mul_240 = torch.ops.aten.mul.Tensor(add_129, 0.95);  add_129 = None
        mul_241 = torch.ops.aten.mul.Tensor(div_34, 0.05)
        add_137 = torch.ops.aten.add.Tensor(mul_240, mul_241);  mul_240 = mul_241 = None
        sub_68 = torch.ops.aten.sub.Tensor(div_34, 1.0)
        mul_242 = torch.ops.aten.mul.Tensor(clamp_min_81, 0.95);  clamp_min_81 = None
        mul_243 = torch.ops.aten.mul.Tensor(sub_68, sub_68)
        mul_244 = torch.ops.aten.mul.Tensor(mul_243, 0.05);  mul_243 = None
        add_138 = torch.ops.aten.add.Tensor(mul_242, mul_244);  mul_242 = mul_244 = None
        clamp_min_86 = torch.ops.aten.clamp_min.default(add_138, 0.0)
        sub_69 = torch.ops.aten.sub.Tensor(add_137, 1.5)
        mul_245 = torch.ops.aten.mul.Tensor(sub_69, 4.0);  sub_69 = None
        sub_70 = torch.ops.aten.sub.Tensor(clamp_min_86, 0.1)
        mul_246 = torch.ops.aten.mul.Tensor(sub_70, 2.0);  sub_70 = None
        add_139 = torch.ops.aten.add.Tensor(mul_245, mul_246);  mul_245 = mul_246 = None
        sigmoid_17 = torch.ops.aten.sigmoid.default(add_139);  add_139 = None
        mul_247 = torch.ops.aten.mul.Tensor(sigmoid_17, 0.25)
        add_140 = torch.ops.aten.add.Tensor(mul_247, 0.01);  mul_247 = None
        add_141 = torch.ops.aten.add.Tensor(clamp_min_84, add_140);  clamp_min_84 = add_140 = None
        add_142 = torch.ops.aten.add.Tensor(add_141, clamp_min_85)
        clamp_min_87 = torch.ops.aten.clamp_min.default(add_142, 1e-06);  add_142 = None
        div_35 = torch.ops.aten.div.Tensor(add_141, clamp_min_87);  clamp_min_87 = None
        mul_248 = torch.ops.aten.mul.Tensor(add_136, slice_2276);  slice_2276 = None
        mul_249 = torch.ops.aten.mul.Tensor(mul_248, sub_68);  mul_248 = sub_68 = None
        mul_250 = torch.ops.aten.mul.Tensor(mul_249, 0.02);  mul_249 = None
        add_143 = torch.ops.aten.add.Tensor(clamp_max_16, mul_250);  clamp_max_16 = mul_250 = None
        clamp_min_88 = torch.ops.aten.clamp_min.default(add_143, -8.0)
        clamp_max_17 = torch.ops.aten.clamp_max.default(clamp_min_88, 8.0);  clamp_min_88 = None
        exp_35 = torch.ops.aten.exp.default(clamp_max_17)
        sub_71 = torch.ops.aten.sub.Tensor(1.0, div_35)
        mul_251 = torch.ops.aten.mul.Tensor(sub_71, add_141);  sub_71 = None
        clamp_min_89 = torch.ops.aten.clamp_min.default(mul_251, 1e-06);  mul_251 = None
        slice_2282 = torch.ops.aten.slice.Tensor(slice_scatter_433, 1, 17, 18)
        copy_153 = torch.ops.aten.copy.default(slice_2282, div_35);  slice_2282 = div_35 = None
        slice_scatter_460 = torch.ops.aten.slice_scatter.default(slice_scatter_433, copy_153, 1, 17, 18);  slice_scatter_433 = copy_153 = None
        slice_2296 = torch.ops.aten.slice.Tensor(slice_scatter_436, 1, 17, 18)
        copy_154 = torch.ops.aten.copy.default(slice_2296, div_34);  slice_2296 = None
        slice_scatter_463 = torch.ops.aten.slice_scatter.default(slice_scatter_436, copy_154, 1, 17, 18);  slice_scatter_436 = copy_154 = None
        slice_2310 = torch.ops.aten.slice.Tensor(slice_scatter_439, 1, 17, 18)
        copy_155 = torch.ops.aten.copy.default(slice_2310, sigmoid_17);  slice_2310 = None
        slice_scatter_466 = torch.ops.aten.slice_scatter.default(slice_scatter_439, copy_155, 1, 17, 18);  slice_scatter_439 = copy_155 = None
        slice_2324 = torch.ops.aten.slice.Tensor(slice_scatter_442, 1, 17, 18)
        copy_156 = torch.ops.aten.copy.default(slice_2324, clamp_min_85);  slice_2324 = None
        slice_scatter_469 = torch.ops.aten.slice_scatter.default(slice_scatter_442, copy_156, 1, 17, 18);  slice_scatter_442 = copy_156 = None
        slice_2338 = torch.ops.aten.slice.Tensor(slice_scatter_445, 1, 17, 18)
        copy_157 = torch.ops.aten.copy.default(slice_2338, exp_35);  slice_2338 = None
        slice_scatter_472 = torch.ops.aten.slice_scatter.default(slice_scatter_445, copy_157, 1, 17, 18);  slice_scatter_445 = copy_157 = None
        slice_2352 = torch.ops.aten.slice.Tensor(slice_scatter_448, 1, 17, 18)
        copy_158 = torch.ops.aten.copy.default(slice_2352, clamp_min_89);  slice_2352 = None
        slice_scatter_475 = torch.ops.aten.slice_scatter.default(slice_scatter_448, copy_158, 1, 17, 18);  slice_scatter_448 = copy_158 = None
        slice_2366 = torch.ops.aten.slice.Tensor(slice_scatter_451, 1, 17, 18)
        copy_159 = torch.ops.aten.copy.default(slice_2366, add_137);  slice_2366 = None
        slice_scatter_478 = torch.ops.aten.slice_scatter.default(slice_scatter_451, copy_159, 1, 17, 18);  slice_scatter_451 = copy_159 = None
        slice_2380 = torch.ops.aten.slice.Tensor(slice_scatter_454, 1, 17, 18)
        copy_160 = torch.ops.aten.copy.default(slice_2380, clamp_min_86);  slice_2380 = None
        slice_scatter_481 = torch.ops.aten.slice_scatter.default(slice_scatter_454, copy_160, 1, 17, 18);  slice_scatter_454 = copy_160 = None
        slice_2394 = torch.ops.aten.slice.Tensor(slice_scatter_457, 1, 17, 18)
        copy_161 = torch.ops.aten.copy.default(slice_2394, add_136);  slice_2394 = None
        slice_scatter_484 = torch.ops.aten.slice_scatter.default(slice_scatter_457, copy_161, 1, 17, 18);  slice_scatter_457 = copy_161 = None
        clamp_min_90 = torch.ops.aten.clamp_min.default(exp_35, 1e-06)
        slice_2405 = torch.ops.aten.slice.Tensor(primals_1, 1, 18, 19)
        slice_2408 = torch.ops.aten.slice.Tensor(primals_3, 1, 18, 19)
        slice_2411 = torch.ops.aten.slice.Tensor(primals_4, 1, 18, 19)
        div_36 = torch.ops.aten.div.Tensor(slice_2405, clamp_min_90);  slice_2405 = None
        mul_252 = torch.ops.aten.mul.Tensor(add_136, 0.95)
        mul_253 = torch.ops.aten.mul.Tensor(slice_2408, 0.05);  slice_2408 = None
        add_144 = torch.ops.aten.add.Tensor(mul_252, mul_253);  mul_252 = mul_253 = None
        mul_254 = torch.ops.aten.mul.Tensor(add_137, 0.95);  add_137 = None
        mul_255 = torch.ops.aten.mul.Tensor(div_36, 0.05)
        add_145 = torch.ops.aten.add.Tensor(mul_254, mul_255);  mul_254 = mul_255 = None
        sub_72 = torch.ops.aten.sub.Tensor(div_36, 1.0)
        mul_256 = torch.ops.aten.mul.Tensor(clamp_min_86, 0.95);  clamp_min_86 = None
        mul_257 = torch.ops.aten.mul.Tensor(sub_72, sub_72)
        mul_258 = torch.ops.aten.mul.Tensor(mul_257, 0.05);  mul_257 = None
        add_146 = torch.ops.aten.add.Tensor(mul_256, mul_258);  mul_256 = mul_258 = None
        clamp_min_91 = torch.ops.aten.clamp_min.default(add_146, 0.0)
        sub_73 = torch.ops.aten.sub.Tensor(add_145, 1.5)
        mul_259 = torch.ops.aten.mul.Tensor(sub_73, 4.0);  sub_73 = None
        sub_74 = torch.ops.aten.sub.Tensor(clamp_min_91, 0.1)
        mul_260 = torch.ops.aten.mul.Tensor(sub_74, 2.0);  sub_74 = None
        add_147 = torch.ops.aten.add.Tensor(mul_259, mul_260);  mul_259 = mul_260 = None
        sigmoid_18 = torch.ops.aten.sigmoid.default(add_147);  add_147 = None
        mul_261 = torch.ops.aten.mul.Tensor(sigmoid_18, 0.25)
        add_148 = torch.ops.aten.add.Tensor(mul_261, 0.01);  mul_261 = None
        add_149 = torch.ops.aten.add.Tensor(clamp_min_89, add_148);  clamp_min_89 = add_148 = None
        add_150 = torch.ops.aten.add.Tensor(add_149, clamp_min_90)
        clamp_min_92 = torch.ops.aten.clamp_min.default(add_150, 1e-06);  add_150 = None
        div_37 = torch.ops.aten.div.Tensor(add_149, clamp_min_92);  clamp_min_92 = None
        mul_262 = torch.ops.aten.mul.Tensor(add_144, slice_2411);  slice_2411 = None
        mul_263 = torch.ops.aten.mul.Tensor(mul_262, sub_72);  mul_262 = sub_72 = None
        mul_264 = torch.ops.aten.mul.Tensor(mul_263, 0.02);  mul_263 = None
        add_151 = torch.ops.aten.add.Tensor(clamp_max_17, mul_264);  clamp_max_17 = mul_264 = None
        clamp_min_93 = torch.ops.aten.clamp_min.default(add_151, -8.0)
        clamp_max_18 = torch.ops.aten.clamp_max.default(clamp_min_93, 8.0);  clamp_min_93 = None
        exp_37 = torch.ops.aten.exp.default(clamp_max_18)
        sub_75 = torch.ops.aten.sub.Tensor(1.0, div_37)
        mul_265 = torch.ops.aten.mul.Tensor(sub_75, add_149);  sub_75 = None
        clamp_min_94 = torch.ops.aten.clamp_min.default(mul_265, 1e-06);  mul_265 = None
        slice_2417 = torch.ops.aten.slice.Tensor(slice_scatter_460, 1, 18, 19)
        copy_162 = torch.ops.aten.copy.default(slice_2417, div_37);  slice_2417 = div_37 = None
        slice_scatter_487 = torch.ops.aten.slice_scatter.default(slice_scatter_460, copy_162, 1, 18, 19);  slice_scatter_460 = copy_162 = None
        slice_2431 = torch.ops.aten.slice.Tensor(slice_scatter_463, 1, 18, 19)
        copy_163 = torch.ops.aten.copy.default(slice_2431, div_36);  slice_2431 = None
        slice_scatter_490 = torch.ops.aten.slice_scatter.default(slice_scatter_463, copy_163, 1, 18, 19);  slice_scatter_463 = copy_163 = None
        slice_2445 = torch.ops.aten.slice.Tensor(slice_scatter_466, 1, 18, 19)
        copy_164 = torch.ops.aten.copy.default(slice_2445, sigmoid_18);  slice_2445 = None
        slice_scatter_493 = torch.ops.aten.slice_scatter.default(slice_scatter_466, copy_164, 1, 18, 19);  slice_scatter_466 = copy_164 = None
        slice_2459 = torch.ops.aten.slice.Tensor(slice_scatter_469, 1, 18, 19)
        copy_165 = torch.ops.aten.copy.default(slice_2459, clamp_min_90);  slice_2459 = None
        slice_scatter_496 = torch.ops.aten.slice_scatter.default(slice_scatter_469, copy_165, 1, 18, 19);  slice_scatter_469 = copy_165 = None
        slice_2473 = torch.ops.aten.slice.Tensor(slice_scatter_472, 1, 18, 19)
        copy_166 = torch.ops.aten.copy.default(slice_2473, exp_37);  slice_2473 = None
        slice_scatter_499 = torch.ops.aten.slice_scatter.default(slice_scatter_472, copy_166, 1, 18, 19);  slice_scatter_472 = copy_166 = None
        slice_2487 = torch.ops.aten.slice.Tensor(slice_scatter_475, 1, 18, 19)
        copy_167 = torch.ops.aten.copy.default(slice_2487, clamp_min_94);  slice_2487 = None
        slice_scatter_502 = torch.ops.aten.slice_scatter.default(slice_scatter_475, copy_167, 1, 18, 19);  slice_scatter_475 = copy_167 = None
        slice_2501 = torch.ops.aten.slice.Tensor(slice_scatter_478, 1, 18, 19)
        copy_168 = torch.ops.aten.copy.default(slice_2501, add_145);  slice_2501 = None
        slice_scatter_505 = torch.ops.aten.slice_scatter.default(slice_scatter_478, copy_168, 1, 18, 19);  slice_scatter_478 = copy_168 = None
        slice_2515 = torch.ops.aten.slice.Tensor(slice_scatter_481, 1, 18, 19)
        copy_169 = torch.ops.aten.copy.default(slice_2515, clamp_min_91);  slice_2515 = None
        slice_scatter_508 = torch.ops.aten.slice_scatter.default(slice_scatter_481, copy_169, 1, 18, 19);  slice_scatter_481 = copy_169 = None
        slice_2529 = torch.ops.aten.slice.Tensor(slice_scatter_484, 1, 18, 19)
        copy_170 = torch.ops.aten.copy.default(slice_2529, add_144);  slice_2529 = None
        slice_scatter_511 = torch.ops.aten.slice_scatter.default(slice_scatter_484, copy_170, 1, 18, 19);  slice_scatter_484 = copy_170 = None
        clamp_min_95 = torch.ops.aten.clamp_min.default(exp_37, 1e-06)
        slice_2540 = torch.ops.aten.slice.Tensor(primals_1, 1, 19, 20)
        slice_2543 = torch.ops.aten.slice.Tensor(primals_3, 1, 19, 20)
        slice_2546 = torch.ops.aten.slice.Tensor(primals_4, 1, 19, 20)
        div_38 = torch.ops.aten.div.Tensor(slice_2540, clamp_min_95);  slice_2540 = None
        mul_266 = torch.ops.aten.mul.Tensor(add_144, 0.95)
        mul_267 = torch.ops.aten.mul.Tensor(slice_2543, 0.05);  slice_2543 = None
        add_152 = torch.ops.aten.add.Tensor(mul_266, mul_267);  mul_266 = mul_267 = None
        mul_268 = torch.ops.aten.mul.Tensor(add_145, 0.95);  add_145 = None
        mul_269 = torch.ops.aten.mul.Tensor(div_38, 0.05)
        add_153 = torch.ops.aten.add.Tensor(mul_268, mul_269);  mul_268 = mul_269 = None
        sub_76 = torch.ops.aten.sub.Tensor(div_38, 1.0)
        mul_270 = torch.ops.aten.mul.Tensor(clamp_min_91, 0.95);  clamp_min_91 = None
        mul_271 = torch.ops.aten.mul.Tensor(sub_76, sub_76)
        mul_272 = torch.ops.aten.mul.Tensor(mul_271, 0.05);  mul_271 = None
        add_154 = torch.ops.aten.add.Tensor(mul_270, mul_272);  mul_270 = mul_272 = None
        clamp_min_96 = torch.ops.aten.clamp_min.default(add_154, 0.0)
        sub_77 = torch.ops.aten.sub.Tensor(add_153, 1.5)
        mul_273 = torch.ops.aten.mul.Tensor(sub_77, 4.0);  sub_77 = None
        sub_78 = torch.ops.aten.sub.Tensor(clamp_min_96, 0.1)
        mul_274 = torch.ops.aten.mul.Tensor(sub_78, 2.0);  sub_78 = None
        add_155 = torch.ops.aten.add.Tensor(mul_273, mul_274);  mul_273 = mul_274 = None
        sigmoid_19 = torch.ops.aten.sigmoid.default(add_155);  add_155 = None
        mul_275 = torch.ops.aten.mul.Tensor(sigmoid_19, 0.25)
        add_156 = torch.ops.aten.add.Tensor(mul_275, 0.01);  mul_275 = None
        add_157 = torch.ops.aten.add.Tensor(clamp_min_94, add_156);  clamp_min_94 = add_156 = None
        add_158 = torch.ops.aten.add.Tensor(add_157, clamp_min_95)
        clamp_min_97 = torch.ops.aten.clamp_min.default(add_158, 1e-06);  add_158 = None
        div_39 = torch.ops.aten.div.Tensor(add_157, clamp_min_97);  clamp_min_97 = None
        mul_276 = torch.ops.aten.mul.Tensor(add_152, slice_2546);  slice_2546 = None
        mul_277 = torch.ops.aten.mul.Tensor(mul_276, sub_76);  mul_276 = sub_76 = None
        mul_278 = torch.ops.aten.mul.Tensor(mul_277, 0.02);  mul_277 = None
        add_159 = torch.ops.aten.add.Tensor(clamp_max_18, mul_278);  clamp_max_18 = mul_278 = None
        clamp_min_98 = torch.ops.aten.clamp_min.default(add_159, -8.0)
        clamp_max_19 = torch.ops.aten.clamp_max.default(clamp_min_98, 8.0);  clamp_min_98 = None
        exp_39 = torch.ops.aten.exp.default(clamp_max_19)
        sub_79 = torch.ops.aten.sub.Tensor(1.0, div_39)
        mul_279 = torch.ops.aten.mul.Tensor(sub_79, add_157);  sub_79 = None
        clamp_min_99 = torch.ops.aten.clamp_min.default(mul_279, 1e-06);  mul_279 = None
        slice_2552 = torch.ops.aten.slice.Tensor(slice_scatter_487, 1, 19, 20)
        copy_171 = torch.ops.aten.copy.default(slice_2552, div_39);  slice_2552 = div_39 = None
        slice_scatter_514 = torch.ops.aten.slice_scatter.default(slice_scatter_487, copy_171, 1, 19, 20);  slice_scatter_487 = copy_171 = None
        slice_2566 = torch.ops.aten.slice.Tensor(slice_scatter_490, 1, 19, 20)
        copy_172 = torch.ops.aten.copy.default(slice_2566, div_38);  slice_2566 = None
        slice_scatter_517 = torch.ops.aten.slice_scatter.default(slice_scatter_490, copy_172, 1, 19, 20);  slice_scatter_490 = copy_172 = None
        slice_2580 = torch.ops.aten.slice.Tensor(slice_scatter_493, 1, 19, 20)
        copy_173 = torch.ops.aten.copy.default(slice_2580, sigmoid_19);  slice_2580 = None
        slice_scatter_520 = torch.ops.aten.slice_scatter.default(slice_scatter_493, copy_173, 1, 19, 20);  slice_scatter_493 = copy_173 = None
        slice_2594 = torch.ops.aten.slice.Tensor(slice_scatter_496, 1, 19, 20)
        copy_174 = torch.ops.aten.copy.default(slice_2594, clamp_min_95);  slice_2594 = None
        slice_scatter_523 = torch.ops.aten.slice_scatter.default(slice_scatter_496, copy_174, 1, 19, 20);  slice_scatter_496 = copy_174 = None
        slice_2608 = torch.ops.aten.slice.Tensor(slice_scatter_499, 1, 19, 20)
        copy_175 = torch.ops.aten.copy.default(slice_2608, exp_39);  slice_2608 = None
        slice_scatter_526 = torch.ops.aten.slice_scatter.default(slice_scatter_499, copy_175, 1, 19, 20);  slice_scatter_499 = copy_175 = None
        slice_2622 = torch.ops.aten.slice.Tensor(slice_scatter_502, 1, 19, 20)
        copy_176 = torch.ops.aten.copy.default(slice_2622, clamp_min_99);  slice_2622 = None
        slice_scatter_529 = torch.ops.aten.slice_scatter.default(slice_scatter_502, copy_176, 1, 19, 20);  slice_scatter_502 = copy_176 = None
        slice_2636 = torch.ops.aten.slice.Tensor(slice_scatter_505, 1, 19, 20)
        copy_177 = torch.ops.aten.copy.default(slice_2636, add_153);  slice_2636 = None
        slice_scatter_532 = torch.ops.aten.slice_scatter.default(slice_scatter_505, copy_177, 1, 19, 20);  slice_scatter_505 = copy_177 = None
        slice_2650 = torch.ops.aten.slice.Tensor(slice_scatter_508, 1, 19, 20)
        copy_178 = torch.ops.aten.copy.default(slice_2650, clamp_min_96);  slice_2650 = None
        slice_scatter_535 = torch.ops.aten.slice_scatter.default(slice_scatter_508, copy_178, 1, 19, 20);  slice_scatter_508 = copy_178 = None
        slice_2664 = torch.ops.aten.slice.Tensor(slice_scatter_511, 1, 19, 20)
        copy_179 = torch.ops.aten.copy.default(slice_2664, add_152);  slice_2664 = None
        slice_scatter_538 = torch.ops.aten.slice_scatter.default(slice_scatter_511, copy_179, 1, 19, 20);  slice_scatter_511 = copy_179 = None
        clamp_min_100 = torch.ops.aten.clamp_min.default(exp_39, 1e-06)
        slice_2675 = torch.ops.aten.slice.Tensor(primals_1, 1, 20, 21)
        slice_2678 = torch.ops.aten.slice.Tensor(primals_3, 1, 20, 21)
        slice_2681 = torch.ops.aten.slice.Tensor(primals_4, 1, 20, 21)
        div_40 = torch.ops.aten.div.Tensor(slice_2675, clamp_min_100);  slice_2675 = None
        mul_280 = torch.ops.aten.mul.Tensor(add_152, 0.95)
        mul_281 = torch.ops.aten.mul.Tensor(slice_2678, 0.05);  slice_2678 = None
        add_160 = torch.ops.aten.add.Tensor(mul_280, mul_281);  mul_280 = mul_281 = None
        mul_282 = torch.ops.aten.mul.Tensor(add_153, 0.95);  add_153 = None
        mul_283 = torch.ops.aten.mul.Tensor(div_40, 0.05)
        add_161 = torch.ops.aten.add.Tensor(mul_282, mul_283);  mul_282 = mul_283 = None
        sub_80 = torch.ops.aten.sub.Tensor(div_40, 1.0)
        mul_284 = torch.ops.aten.mul.Tensor(clamp_min_96, 0.95);  clamp_min_96 = None
        mul_285 = torch.ops.aten.mul.Tensor(sub_80, sub_80)
        mul_286 = torch.ops.aten.mul.Tensor(mul_285, 0.05);  mul_285 = None
        add_162 = torch.ops.aten.add.Tensor(mul_284, mul_286);  mul_284 = mul_286 = None
        clamp_min_101 = torch.ops.aten.clamp_min.default(add_162, 0.0)
        sub_81 = torch.ops.aten.sub.Tensor(add_161, 1.5)
        mul_287 = torch.ops.aten.mul.Tensor(sub_81, 4.0);  sub_81 = None
        sub_82 = torch.ops.aten.sub.Tensor(clamp_min_101, 0.1)
        mul_288 = torch.ops.aten.mul.Tensor(sub_82, 2.0);  sub_82 = None
        add_163 = torch.ops.aten.add.Tensor(mul_287, mul_288);  mul_287 = mul_288 = None
        sigmoid_20 = torch.ops.aten.sigmoid.default(add_163);  add_163 = None
        mul_289 = torch.ops.aten.mul.Tensor(sigmoid_20, 0.25)
        add_164 = torch.ops.aten.add.Tensor(mul_289, 0.01);  mul_289 = None
        add_165 = torch.ops.aten.add.Tensor(clamp_min_99, add_164);  clamp_min_99 = add_164 = None
        add_166 = torch.ops.aten.add.Tensor(add_165, clamp_min_100)
        clamp_min_102 = torch.ops.aten.clamp_min.default(add_166, 1e-06);  add_166 = None
        div_41 = torch.ops.aten.div.Tensor(add_165, clamp_min_102);  clamp_min_102 = None
        mul_290 = torch.ops.aten.mul.Tensor(add_160, slice_2681);  slice_2681 = None
        mul_291 = torch.ops.aten.mul.Tensor(mul_290, sub_80);  mul_290 = sub_80 = None
        mul_292 = torch.ops.aten.mul.Tensor(mul_291, 0.02);  mul_291 = None
        add_167 = torch.ops.aten.add.Tensor(clamp_max_19, mul_292);  clamp_max_19 = mul_292 = None
        clamp_min_103 = torch.ops.aten.clamp_min.default(add_167, -8.0)
        clamp_max_20 = torch.ops.aten.clamp_max.default(clamp_min_103, 8.0);  clamp_min_103 = None
        exp_41 = torch.ops.aten.exp.default(clamp_max_20)
        sub_83 = torch.ops.aten.sub.Tensor(1.0, div_41)
        mul_293 = torch.ops.aten.mul.Tensor(sub_83, add_165);  sub_83 = None
        clamp_min_104 = torch.ops.aten.clamp_min.default(mul_293, 1e-06);  mul_293 = None
        slice_2687 = torch.ops.aten.slice.Tensor(slice_scatter_514, 1, 20, 21)
        copy_180 = torch.ops.aten.copy.default(slice_2687, div_41);  slice_2687 = div_41 = None
        slice_scatter_541 = torch.ops.aten.slice_scatter.default(slice_scatter_514, copy_180, 1, 20, 21);  slice_scatter_514 = copy_180 = None
        slice_2701 = torch.ops.aten.slice.Tensor(slice_scatter_517, 1, 20, 21)
        copy_181 = torch.ops.aten.copy.default(slice_2701, div_40);  slice_2701 = None
        slice_scatter_544 = torch.ops.aten.slice_scatter.default(slice_scatter_517, copy_181, 1, 20, 21);  slice_scatter_517 = copy_181 = None
        slice_2715 = torch.ops.aten.slice.Tensor(slice_scatter_520, 1, 20, 21)
        copy_182 = torch.ops.aten.copy.default(slice_2715, sigmoid_20);  slice_2715 = None
        slice_scatter_547 = torch.ops.aten.slice_scatter.default(slice_scatter_520, copy_182, 1, 20, 21);  slice_scatter_520 = copy_182 = None
        slice_2729 = torch.ops.aten.slice.Tensor(slice_scatter_523, 1, 20, 21)
        copy_183 = torch.ops.aten.copy.default(slice_2729, clamp_min_100);  slice_2729 = None
        slice_scatter_550 = torch.ops.aten.slice_scatter.default(slice_scatter_523, copy_183, 1, 20, 21);  slice_scatter_523 = copy_183 = None
        slice_2743 = torch.ops.aten.slice.Tensor(slice_scatter_526, 1, 20, 21)
        copy_184 = torch.ops.aten.copy.default(slice_2743, exp_41);  slice_2743 = None
        slice_scatter_553 = torch.ops.aten.slice_scatter.default(slice_scatter_526, copy_184, 1, 20, 21);  slice_scatter_526 = copy_184 = None
        slice_2757 = torch.ops.aten.slice.Tensor(slice_scatter_529, 1, 20, 21)
        copy_185 = torch.ops.aten.copy.default(slice_2757, clamp_min_104);  slice_2757 = None
        slice_scatter_556 = torch.ops.aten.slice_scatter.default(slice_scatter_529, copy_185, 1, 20, 21);  slice_scatter_529 = copy_185 = None
        slice_2771 = torch.ops.aten.slice.Tensor(slice_scatter_532, 1, 20, 21)
        copy_186 = torch.ops.aten.copy.default(slice_2771, add_161);  slice_2771 = None
        slice_scatter_559 = torch.ops.aten.slice_scatter.default(slice_scatter_532, copy_186, 1, 20, 21);  slice_scatter_532 = copy_186 = None
        slice_2785 = torch.ops.aten.slice.Tensor(slice_scatter_535, 1, 20, 21)
        copy_187 = torch.ops.aten.copy.default(slice_2785, clamp_min_101);  slice_2785 = None
        slice_scatter_562 = torch.ops.aten.slice_scatter.default(slice_scatter_535, copy_187, 1, 20, 21);  slice_scatter_535 = copy_187 = None
        slice_2799 = torch.ops.aten.slice.Tensor(slice_scatter_538, 1, 20, 21)
        copy_188 = torch.ops.aten.copy.default(slice_2799, add_160);  slice_2799 = None
        slice_scatter_565 = torch.ops.aten.slice_scatter.default(slice_scatter_538, copy_188, 1, 20, 21);  slice_scatter_538 = copy_188 = None
        clamp_min_105 = torch.ops.aten.clamp_min.default(exp_41, 1e-06)
        slice_2810 = torch.ops.aten.slice.Tensor(primals_1, 1, 21, 22)
        slice_2813 = torch.ops.aten.slice.Tensor(primals_3, 1, 21, 22)
        slice_2816 = torch.ops.aten.slice.Tensor(primals_4, 1, 21, 22)
        div_42 = torch.ops.aten.div.Tensor(slice_2810, clamp_min_105);  slice_2810 = None
        mul_294 = torch.ops.aten.mul.Tensor(add_160, 0.95)
        mul_295 = torch.ops.aten.mul.Tensor(slice_2813, 0.05);  slice_2813 = None
        add_168 = torch.ops.aten.add.Tensor(mul_294, mul_295);  mul_294 = mul_295 = None
        mul_296 = torch.ops.aten.mul.Tensor(add_161, 0.95);  add_161 = None
        mul_297 = torch.ops.aten.mul.Tensor(div_42, 0.05)
        add_169 = torch.ops.aten.add.Tensor(mul_296, mul_297);  mul_296 = mul_297 = None
        sub_84 = torch.ops.aten.sub.Tensor(div_42, 1.0)
        mul_298 = torch.ops.aten.mul.Tensor(clamp_min_101, 0.95);  clamp_min_101 = None
        mul_299 = torch.ops.aten.mul.Tensor(sub_84, sub_84)
        mul_300 = torch.ops.aten.mul.Tensor(mul_299, 0.05);  mul_299 = None
        add_170 = torch.ops.aten.add.Tensor(mul_298, mul_300);  mul_298 = mul_300 = None
        clamp_min_106 = torch.ops.aten.clamp_min.default(add_170, 0.0)
        sub_85 = torch.ops.aten.sub.Tensor(add_169, 1.5)
        mul_301 = torch.ops.aten.mul.Tensor(sub_85, 4.0);  sub_85 = None
        sub_86 = torch.ops.aten.sub.Tensor(clamp_min_106, 0.1)
        mul_302 = torch.ops.aten.mul.Tensor(sub_86, 2.0);  sub_86 = None
        add_171 = torch.ops.aten.add.Tensor(mul_301, mul_302);  mul_301 = mul_302 = None
        sigmoid_21 = torch.ops.aten.sigmoid.default(add_171);  add_171 = None
        mul_303 = torch.ops.aten.mul.Tensor(sigmoid_21, 0.25)
        add_172 = torch.ops.aten.add.Tensor(mul_303, 0.01);  mul_303 = None
        add_173 = torch.ops.aten.add.Tensor(clamp_min_104, add_172);  clamp_min_104 = add_172 = None
        add_174 = torch.ops.aten.add.Tensor(add_173, clamp_min_105)
        clamp_min_107 = torch.ops.aten.clamp_min.default(add_174, 1e-06);  add_174 = None
        div_43 = torch.ops.aten.div.Tensor(add_173, clamp_min_107);  clamp_min_107 = None
        mul_304 = torch.ops.aten.mul.Tensor(add_168, slice_2816);  slice_2816 = None
        mul_305 = torch.ops.aten.mul.Tensor(mul_304, sub_84);  mul_304 = sub_84 = None
        mul_306 = torch.ops.aten.mul.Tensor(mul_305, 0.02);  mul_305 = None
        add_175 = torch.ops.aten.add.Tensor(clamp_max_20, mul_306);  clamp_max_20 = mul_306 = None
        clamp_min_108 = torch.ops.aten.clamp_min.default(add_175, -8.0)
        clamp_max_21 = torch.ops.aten.clamp_max.default(clamp_min_108, 8.0);  clamp_min_108 = None
        exp_43 = torch.ops.aten.exp.default(clamp_max_21)
        sub_87 = torch.ops.aten.sub.Tensor(1.0, div_43)
        mul_307 = torch.ops.aten.mul.Tensor(sub_87, add_173);  sub_87 = None
        clamp_min_109 = torch.ops.aten.clamp_min.default(mul_307, 1e-06);  mul_307 = None
        slice_2822 = torch.ops.aten.slice.Tensor(slice_scatter_541, 1, 21, 22)
        copy_189 = torch.ops.aten.copy.default(slice_2822, div_43);  slice_2822 = div_43 = None
        slice_scatter_568 = torch.ops.aten.slice_scatter.default(slice_scatter_541, copy_189, 1, 21, 22);  slice_scatter_541 = copy_189 = None
        slice_2836 = torch.ops.aten.slice.Tensor(slice_scatter_544, 1, 21, 22)
        copy_190 = torch.ops.aten.copy.default(slice_2836, div_42);  slice_2836 = None
        slice_scatter_571 = torch.ops.aten.slice_scatter.default(slice_scatter_544, copy_190, 1, 21, 22);  slice_scatter_544 = copy_190 = None
        slice_2850 = torch.ops.aten.slice.Tensor(slice_scatter_547, 1, 21, 22)
        copy_191 = torch.ops.aten.copy.default(slice_2850, sigmoid_21);  slice_2850 = None
        slice_scatter_574 = torch.ops.aten.slice_scatter.default(slice_scatter_547, copy_191, 1, 21, 22);  slice_scatter_547 = copy_191 = None
        slice_2864 = torch.ops.aten.slice.Tensor(slice_scatter_550, 1, 21, 22)
        copy_192 = torch.ops.aten.copy.default(slice_2864, clamp_min_105);  slice_2864 = None
        slice_scatter_577 = torch.ops.aten.slice_scatter.default(slice_scatter_550, copy_192, 1, 21, 22);  slice_scatter_550 = copy_192 = None
        slice_2878 = torch.ops.aten.slice.Tensor(slice_scatter_553, 1, 21, 22)
        copy_193 = torch.ops.aten.copy.default(slice_2878, exp_43);  slice_2878 = None
        slice_scatter_580 = torch.ops.aten.slice_scatter.default(slice_scatter_553, copy_193, 1, 21, 22);  slice_scatter_553 = copy_193 = None
        slice_2892 = torch.ops.aten.slice.Tensor(slice_scatter_556, 1, 21, 22)
        copy_194 = torch.ops.aten.copy.default(slice_2892, clamp_min_109);  slice_2892 = None
        slice_scatter_583 = torch.ops.aten.slice_scatter.default(slice_scatter_556, copy_194, 1, 21, 22);  slice_scatter_556 = copy_194 = None
        slice_2906 = torch.ops.aten.slice.Tensor(slice_scatter_559, 1, 21, 22)
        copy_195 = torch.ops.aten.copy.default(slice_2906, add_169);  slice_2906 = None
        slice_scatter_586 = torch.ops.aten.slice_scatter.default(slice_scatter_559, copy_195, 1, 21, 22);  slice_scatter_559 = copy_195 = None
        slice_2920 = torch.ops.aten.slice.Tensor(slice_scatter_562, 1, 21, 22)
        copy_196 = torch.ops.aten.copy.default(slice_2920, clamp_min_106);  slice_2920 = None
        slice_scatter_589 = torch.ops.aten.slice_scatter.default(slice_scatter_562, copy_196, 1, 21, 22);  slice_scatter_562 = copy_196 = None
        slice_2934 = torch.ops.aten.slice.Tensor(slice_scatter_565, 1, 21, 22)
        copy_197 = torch.ops.aten.copy.default(slice_2934, add_168);  slice_2934 = None
        slice_scatter_592 = torch.ops.aten.slice_scatter.default(slice_scatter_565, copy_197, 1, 21, 22);  slice_scatter_565 = copy_197 = None
        clamp_min_110 = torch.ops.aten.clamp_min.default(exp_43, 1e-06)
        slice_2945 = torch.ops.aten.slice.Tensor(primals_1, 1, 22, 23)
        slice_2948 = torch.ops.aten.slice.Tensor(primals_3, 1, 22, 23)
        slice_2951 = torch.ops.aten.slice.Tensor(primals_4, 1, 22, 23)
        div_44 = torch.ops.aten.div.Tensor(slice_2945, clamp_min_110);  slice_2945 = None
        mul_308 = torch.ops.aten.mul.Tensor(add_168, 0.95)
        mul_309 = torch.ops.aten.mul.Tensor(slice_2948, 0.05);  slice_2948 = None
        add_176 = torch.ops.aten.add.Tensor(mul_308, mul_309);  mul_308 = mul_309 = None
        mul_310 = torch.ops.aten.mul.Tensor(add_169, 0.95);  add_169 = None
        mul_311 = torch.ops.aten.mul.Tensor(div_44, 0.05)
        add_177 = torch.ops.aten.add.Tensor(mul_310, mul_311);  mul_310 = mul_311 = None
        sub_88 = torch.ops.aten.sub.Tensor(div_44, 1.0)
        mul_312 = torch.ops.aten.mul.Tensor(clamp_min_106, 0.95);  clamp_min_106 = None
        mul_313 = torch.ops.aten.mul.Tensor(sub_88, sub_88)
        mul_314 = torch.ops.aten.mul.Tensor(mul_313, 0.05);  mul_313 = None
        add_178 = torch.ops.aten.add.Tensor(mul_312, mul_314);  mul_312 = mul_314 = None
        clamp_min_111 = torch.ops.aten.clamp_min.default(add_178, 0.0)
        sub_89 = torch.ops.aten.sub.Tensor(add_177, 1.5)
        mul_315 = torch.ops.aten.mul.Tensor(sub_89, 4.0);  sub_89 = None
        sub_90 = torch.ops.aten.sub.Tensor(clamp_min_111, 0.1)
        mul_316 = torch.ops.aten.mul.Tensor(sub_90, 2.0);  sub_90 = None
        add_179 = torch.ops.aten.add.Tensor(mul_315, mul_316);  mul_315 = mul_316 = None
        sigmoid_22 = torch.ops.aten.sigmoid.default(add_179);  add_179 = None
        mul_317 = torch.ops.aten.mul.Tensor(sigmoid_22, 0.25)
        add_180 = torch.ops.aten.add.Tensor(mul_317, 0.01);  mul_317 = None
        add_181 = torch.ops.aten.add.Tensor(clamp_min_109, add_180);  clamp_min_109 = add_180 = None
        add_182 = torch.ops.aten.add.Tensor(add_181, clamp_min_110)
        clamp_min_112 = torch.ops.aten.clamp_min.default(add_182, 1e-06);  add_182 = None
        div_45 = torch.ops.aten.div.Tensor(add_181, clamp_min_112);  clamp_min_112 = None
        mul_318 = torch.ops.aten.mul.Tensor(add_176, slice_2951);  slice_2951 = None
        mul_319 = torch.ops.aten.mul.Tensor(mul_318, sub_88);  mul_318 = sub_88 = None
        mul_320 = torch.ops.aten.mul.Tensor(mul_319, 0.02);  mul_319 = None
        add_183 = torch.ops.aten.add.Tensor(clamp_max_21, mul_320);  clamp_max_21 = mul_320 = None
        clamp_min_113 = torch.ops.aten.clamp_min.default(add_183, -8.0)
        clamp_max_22 = torch.ops.aten.clamp_max.default(clamp_min_113, 8.0);  clamp_min_113 = None
        exp_45 = torch.ops.aten.exp.default(clamp_max_22)
        sub_91 = torch.ops.aten.sub.Tensor(1.0, div_45)
        mul_321 = torch.ops.aten.mul.Tensor(sub_91, add_181);  sub_91 = None
        clamp_min_114 = torch.ops.aten.clamp_min.default(mul_321, 1e-06);  mul_321 = None
        slice_2957 = torch.ops.aten.slice.Tensor(slice_scatter_568, 1, 22, 23)
        copy_198 = torch.ops.aten.copy.default(slice_2957, div_45);  slice_2957 = div_45 = None
        slice_scatter_595 = torch.ops.aten.slice_scatter.default(slice_scatter_568, copy_198, 1, 22, 23);  slice_scatter_568 = copy_198 = None
        slice_2971 = torch.ops.aten.slice.Tensor(slice_scatter_571, 1, 22, 23)
        copy_199 = torch.ops.aten.copy.default(slice_2971, div_44);  slice_2971 = None
        slice_scatter_598 = torch.ops.aten.slice_scatter.default(slice_scatter_571, copy_199, 1, 22, 23);  slice_scatter_571 = copy_199 = None
        slice_2985 = torch.ops.aten.slice.Tensor(slice_scatter_574, 1, 22, 23)
        copy_200 = torch.ops.aten.copy.default(slice_2985, sigmoid_22);  slice_2985 = None
        slice_scatter_601 = torch.ops.aten.slice_scatter.default(slice_scatter_574, copy_200, 1, 22, 23);  slice_scatter_574 = copy_200 = None
        slice_2999 = torch.ops.aten.slice.Tensor(slice_scatter_577, 1, 22, 23)
        copy_201 = torch.ops.aten.copy.default(slice_2999, clamp_min_110);  slice_2999 = None
        slice_scatter_604 = torch.ops.aten.slice_scatter.default(slice_scatter_577, copy_201, 1, 22, 23);  slice_scatter_577 = copy_201 = None
        slice_3013 = torch.ops.aten.slice.Tensor(slice_scatter_580, 1, 22, 23)
        copy_202 = torch.ops.aten.copy.default(slice_3013, exp_45);  slice_3013 = None
        slice_scatter_607 = torch.ops.aten.slice_scatter.default(slice_scatter_580, copy_202, 1, 22, 23);  slice_scatter_580 = copy_202 = None
        slice_3027 = torch.ops.aten.slice.Tensor(slice_scatter_583, 1, 22, 23)
        copy_203 = torch.ops.aten.copy.default(slice_3027, clamp_min_114);  slice_3027 = None
        slice_scatter_610 = torch.ops.aten.slice_scatter.default(slice_scatter_583, copy_203, 1, 22, 23);  slice_scatter_583 = copy_203 = None
        slice_3041 = torch.ops.aten.slice.Tensor(slice_scatter_586, 1, 22, 23)
        copy_204 = torch.ops.aten.copy.default(slice_3041, add_177);  slice_3041 = None
        slice_scatter_613 = torch.ops.aten.slice_scatter.default(slice_scatter_586, copy_204, 1, 22, 23);  slice_scatter_586 = copy_204 = None
        slice_3055 = torch.ops.aten.slice.Tensor(slice_scatter_589, 1, 22, 23)
        copy_205 = torch.ops.aten.copy.default(slice_3055, clamp_min_111);  slice_3055 = None
        slice_scatter_616 = torch.ops.aten.slice_scatter.default(slice_scatter_589, copy_205, 1, 22, 23);  slice_scatter_589 = copy_205 = None
        slice_3069 = torch.ops.aten.slice.Tensor(slice_scatter_592, 1, 22, 23)
        copy_206 = torch.ops.aten.copy.default(slice_3069, add_176);  slice_3069 = None
        slice_scatter_619 = torch.ops.aten.slice_scatter.default(slice_scatter_592, copy_206, 1, 22, 23);  slice_scatter_592 = copy_206 = None
        clamp_min_115 = torch.ops.aten.clamp_min.default(exp_45, 1e-06)
        slice_3080 = torch.ops.aten.slice.Tensor(primals_1, 1, 23, 24)
        slice_3083 = torch.ops.aten.slice.Tensor(primals_3, 1, 23, 24)
        slice_3086 = torch.ops.aten.slice.Tensor(primals_4, 1, 23, 24)
        div_46 = torch.ops.aten.div.Tensor(slice_3080, clamp_min_115);  slice_3080 = None
        mul_322 = torch.ops.aten.mul.Tensor(add_176, 0.95)
        mul_323 = torch.ops.aten.mul.Tensor(slice_3083, 0.05);  slice_3083 = None
        add_184 = torch.ops.aten.add.Tensor(mul_322, mul_323);  mul_322 = mul_323 = None
        mul_324 = torch.ops.aten.mul.Tensor(add_177, 0.95);  add_177 = None
        mul_325 = torch.ops.aten.mul.Tensor(div_46, 0.05)
        add_185 = torch.ops.aten.add.Tensor(mul_324, mul_325);  mul_324 = mul_325 = None
        sub_92 = torch.ops.aten.sub.Tensor(div_46, 1.0)
        mul_326 = torch.ops.aten.mul.Tensor(clamp_min_111, 0.95);  clamp_min_111 = None
        mul_327 = torch.ops.aten.mul.Tensor(sub_92, sub_92)
        mul_328 = torch.ops.aten.mul.Tensor(mul_327, 0.05);  mul_327 = None
        add_186 = torch.ops.aten.add.Tensor(mul_326, mul_328);  mul_326 = mul_328 = None
        clamp_min_116 = torch.ops.aten.clamp_min.default(add_186, 0.0)
        sub_93 = torch.ops.aten.sub.Tensor(add_185, 1.5)
        mul_329 = torch.ops.aten.mul.Tensor(sub_93, 4.0);  sub_93 = None
        sub_94 = torch.ops.aten.sub.Tensor(clamp_min_116, 0.1)
        mul_330 = torch.ops.aten.mul.Tensor(sub_94, 2.0);  sub_94 = None
        add_187 = torch.ops.aten.add.Tensor(mul_329, mul_330);  mul_329 = mul_330 = None
        sigmoid_23 = torch.ops.aten.sigmoid.default(add_187);  add_187 = None
        mul_331 = torch.ops.aten.mul.Tensor(sigmoid_23, 0.25)
        add_188 = torch.ops.aten.add.Tensor(mul_331, 0.01);  mul_331 = None
        add_189 = torch.ops.aten.add.Tensor(clamp_min_114, add_188);  clamp_min_114 = add_188 = None
        add_190 = torch.ops.aten.add.Tensor(add_189, clamp_min_115)
        clamp_min_117 = torch.ops.aten.clamp_min.default(add_190, 1e-06);  add_190 = None
        div_47 = torch.ops.aten.div.Tensor(add_189, clamp_min_117);  clamp_min_117 = None
        mul_332 = torch.ops.aten.mul.Tensor(add_184, slice_3086);  slice_3086 = None
        mul_333 = torch.ops.aten.mul.Tensor(mul_332, sub_92);  mul_332 = sub_92 = None
        mul_334 = torch.ops.aten.mul.Tensor(mul_333, 0.02);  mul_333 = None
        add_191 = torch.ops.aten.add.Tensor(clamp_max_22, mul_334);  clamp_max_22 = mul_334 = None
        clamp_min_118 = torch.ops.aten.clamp_min.default(add_191, -8.0)
        clamp_max_23 = torch.ops.aten.clamp_max.default(clamp_min_118, 8.0);  clamp_min_118 = None
        exp_47 = torch.ops.aten.exp.default(clamp_max_23)
        sub_95 = torch.ops.aten.sub.Tensor(1.0, div_47)
        mul_335 = torch.ops.aten.mul.Tensor(sub_95, add_189);  sub_95 = None
        clamp_min_119 = torch.ops.aten.clamp_min.default(mul_335, 1e-06);  mul_335 = None
        slice_3092 = torch.ops.aten.slice.Tensor(slice_scatter_595, 1, 23, 24)
        copy_207 = torch.ops.aten.copy.default(slice_3092, div_47);  slice_3092 = div_47 = None
        slice_scatter_622 = torch.ops.aten.slice_scatter.default(slice_scatter_595, copy_207, 1, 23, 24);  slice_scatter_595 = copy_207 = None
        slice_3106 = torch.ops.aten.slice.Tensor(slice_scatter_598, 1, 23, 24)
        copy_208 = torch.ops.aten.copy.default(slice_3106, div_46);  slice_3106 = None
        slice_scatter_625 = torch.ops.aten.slice_scatter.default(slice_scatter_598, copy_208, 1, 23, 24);  slice_scatter_598 = copy_208 = None
        slice_3120 = torch.ops.aten.slice.Tensor(slice_scatter_601, 1, 23, 24)
        copy_209 = torch.ops.aten.copy.default(slice_3120, sigmoid_23);  slice_3120 = None
        slice_scatter_628 = torch.ops.aten.slice_scatter.default(slice_scatter_601, copy_209, 1, 23, 24);  slice_scatter_601 = copy_209 = None
        slice_3134 = torch.ops.aten.slice.Tensor(slice_scatter_604, 1, 23, 24)
        copy_210 = torch.ops.aten.copy.default(slice_3134, clamp_min_115);  slice_3134 = None
        slice_scatter_631 = torch.ops.aten.slice_scatter.default(slice_scatter_604, copy_210, 1, 23, 24);  slice_scatter_604 = copy_210 = None
        slice_3148 = torch.ops.aten.slice.Tensor(slice_scatter_607, 1, 23, 24)
        copy_211 = torch.ops.aten.copy.default(slice_3148, exp_47);  slice_3148 = None
        slice_scatter_634 = torch.ops.aten.slice_scatter.default(slice_scatter_607, copy_211, 1, 23, 24);  slice_scatter_607 = copy_211 = None
        slice_3162 = torch.ops.aten.slice.Tensor(slice_scatter_610, 1, 23, 24)
        copy_212 = torch.ops.aten.copy.default(slice_3162, clamp_min_119);  slice_3162 = None
        slice_scatter_637 = torch.ops.aten.slice_scatter.default(slice_scatter_610, copy_212, 1, 23, 24);  slice_scatter_610 = copy_212 = None
        slice_3176 = torch.ops.aten.slice.Tensor(slice_scatter_613, 1, 23, 24)
        copy_213 = torch.ops.aten.copy.default(slice_3176, add_185);  slice_3176 = None
        slice_scatter_640 = torch.ops.aten.slice_scatter.default(slice_scatter_613, copy_213, 1, 23, 24);  slice_scatter_613 = copy_213 = None
        slice_3190 = torch.ops.aten.slice.Tensor(slice_scatter_616, 1, 23, 24)
        copy_214 = torch.ops.aten.copy.default(slice_3190, clamp_min_116);  slice_3190 = None
        slice_scatter_643 = torch.ops.aten.slice_scatter.default(slice_scatter_616, copy_214, 1, 23, 24);  slice_scatter_616 = copy_214 = None
        slice_3204 = torch.ops.aten.slice.Tensor(slice_scatter_619, 1, 23, 24)
        copy_215 = torch.ops.aten.copy.default(slice_3204, add_184);  slice_3204 = None
        slice_scatter_646 = torch.ops.aten.slice_scatter.default(slice_scatter_619, copy_215, 1, 23, 24);  slice_scatter_619 = copy_215 = None
        clamp_min_120 = torch.ops.aten.clamp_min.default(exp_47, 1e-06)
        slice_3215 = torch.ops.aten.slice.Tensor(primals_1, 1, 24, 25)
        slice_3218 = torch.ops.aten.slice.Tensor(primals_3, 1, 24, 25)
        slice_3221 = torch.ops.aten.slice.Tensor(primals_4, 1, 24, 25)
        div_48 = torch.ops.aten.div.Tensor(slice_3215, clamp_min_120);  slice_3215 = None
        mul_336 = torch.ops.aten.mul.Tensor(add_184, 0.95)
        mul_337 = torch.ops.aten.mul.Tensor(slice_3218, 0.05);  slice_3218 = None
        add_192 = torch.ops.aten.add.Tensor(mul_336, mul_337);  mul_336 = mul_337 = None
        mul_338 = torch.ops.aten.mul.Tensor(add_185, 0.95);  add_185 = None
        mul_339 = torch.ops.aten.mul.Tensor(div_48, 0.05)
        add_193 = torch.ops.aten.add.Tensor(mul_338, mul_339);  mul_338 = mul_339 = None
        sub_96 = torch.ops.aten.sub.Tensor(div_48, 1.0)
        mul_340 = torch.ops.aten.mul.Tensor(clamp_min_116, 0.95);  clamp_min_116 = None
        mul_341 = torch.ops.aten.mul.Tensor(sub_96, sub_96)
        mul_342 = torch.ops.aten.mul.Tensor(mul_341, 0.05);  mul_341 = None
        add_194 = torch.ops.aten.add.Tensor(mul_340, mul_342);  mul_340 = mul_342 = None
        clamp_min_121 = torch.ops.aten.clamp_min.default(add_194, 0.0)
        sub_97 = torch.ops.aten.sub.Tensor(add_193, 1.5)
        mul_343 = torch.ops.aten.mul.Tensor(sub_97, 4.0);  sub_97 = None
        sub_98 = torch.ops.aten.sub.Tensor(clamp_min_121, 0.1)
        mul_344 = torch.ops.aten.mul.Tensor(sub_98, 2.0);  sub_98 = None
        add_195 = torch.ops.aten.add.Tensor(mul_343, mul_344);  mul_343 = mul_344 = None
        sigmoid_24 = torch.ops.aten.sigmoid.default(add_195);  add_195 = None
        mul_345 = torch.ops.aten.mul.Tensor(sigmoid_24, 0.25)
        add_196 = torch.ops.aten.add.Tensor(mul_345, 0.01);  mul_345 = None
        add_197 = torch.ops.aten.add.Tensor(clamp_min_119, add_196);  clamp_min_119 = add_196 = None
        add_198 = torch.ops.aten.add.Tensor(add_197, clamp_min_120)
        clamp_min_122 = torch.ops.aten.clamp_min.default(add_198, 1e-06);  add_198 = None
        div_49 = torch.ops.aten.div.Tensor(add_197, clamp_min_122);  clamp_min_122 = None
        mul_346 = torch.ops.aten.mul.Tensor(add_192, slice_3221);  slice_3221 = None
        mul_347 = torch.ops.aten.mul.Tensor(mul_346, sub_96);  mul_346 = sub_96 = None
        mul_348 = torch.ops.aten.mul.Tensor(mul_347, 0.02);  mul_347 = None
        add_199 = torch.ops.aten.add.Tensor(clamp_max_23, mul_348);  clamp_max_23 = mul_348 = None
        clamp_min_123 = torch.ops.aten.clamp_min.default(add_199, -8.0)
        clamp_max_24 = torch.ops.aten.clamp_max.default(clamp_min_123, 8.0);  clamp_min_123 = None
        exp_49 = torch.ops.aten.exp.default(clamp_max_24)
        sub_99 = torch.ops.aten.sub.Tensor(1.0, div_49)
        mul_349 = torch.ops.aten.mul.Tensor(sub_99, add_197);  sub_99 = None
        clamp_min_124 = torch.ops.aten.clamp_min.default(mul_349, 1e-06);  mul_349 = None
        slice_3227 = torch.ops.aten.slice.Tensor(slice_scatter_622, 1, 24, 25)
        copy_216 = torch.ops.aten.copy.default(slice_3227, div_49);  slice_3227 = div_49 = None
        slice_scatter_649 = torch.ops.aten.slice_scatter.default(slice_scatter_622, copy_216, 1, 24, 25);  slice_scatter_622 = copy_216 = None
        slice_3241 = torch.ops.aten.slice.Tensor(slice_scatter_625, 1, 24, 25)
        copy_217 = torch.ops.aten.copy.default(slice_3241, div_48);  slice_3241 = None
        slice_scatter_652 = torch.ops.aten.slice_scatter.default(slice_scatter_625, copy_217, 1, 24, 25);  slice_scatter_625 = copy_217 = None
        slice_3255 = torch.ops.aten.slice.Tensor(slice_scatter_628, 1, 24, 25)
        copy_218 = torch.ops.aten.copy.default(slice_3255, sigmoid_24);  slice_3255 = None
        slice_scatter_655 = torch.ops.aten.slice_scatter.default(slice_scatter_628, copy_218, 1, 24, 25);  slice_scatter_628 = copy_218 = None
        slice_3269 = torch.ops.aten.slice.Tensor(slice_scatter_631, 1, 24, 25)
        copy_219 = torch.ops.aten.copy.default(slice_3269, clamp_min_120);  slice_3269 = None
        slice_scatter_658 = torch.ops.aten.slice_scatter.default(slice_scatter_631, copy_219, 1, 24, 25);  slice_scatter_631 = copy_219 = None
        slice_3283 = torch.ops.aten.slice.Tensor(slice_scatter_634, 1, 24, 25)
        copy_220 = torch.ops.aten.copy.default(slice_3283, exp_49);  slice_3283 = None
        slice_scatter_661 = torch.ops.aten.slice_scatter.default(slice_scatter_634, copy_220, 1, 24, 25);  slice_scatter_634 = copy_220 = None
        slice_3297 = torch.ops.aten.slice.Tensor(slice_scatter_637, 1, 24, 25)
        copy_221 = torch.ops.aten.copy.default(slice_3297, clamp_min_124);  slice_3297 = None
        slice_scatter_664 = torch.ops.aten.slice_scatter.default(slice_scatter_637, copy_221, 1, 24, 25);  slice_scatter_637 = copy_221 = None
        slice_3311 = torch.ops.aten.slice.Tensor(slice_scatter_640, 1, 24, 25)
        copy_222 = torch.ops.aten.copy.default(slice_3311, add_193);  slice_3311 = None
        slice_scatter_667 = torch.ops.aten.slice_scatter.default(slice_scatter_640, copy_222, 1, 24, 25);  slice_scatter_640 = copy_222 = None
        slice_3325 = torch.ops.aten.slice.Tensor(slice_scatter_643, 1, 24, 25)
        copy_223 = torch.ops.aten.copy.default(slice_3325, clamp_min_121);  slice_3325 = None
        slice_scatter_670 = torch.ops.aten.slice_scatter.default(slice_scatter_643, copy_223, 1, 24, 25);  slice_scatter_643 = copy_223 = None
        slice_3339 = torch.ops.aten.slice.Tensor(slice_scatter_646, 1, 24, 25)
        copy_224 = torch.ops.aten.copy.default(slice_3339, add_192);  slice_3339 = None
        slice_scatter_673 = torch.ops.aten.slice_scatter.default(slice_scatter_646, copy_224, 1, 24, 25);  slice_scatter_646 = copy_224 = None
        clamp_min_125 = torch.ops.aten.clamp_min.default(exp_49, 1e-06)
        slice_3350 = torch.ops.aten.slice.Tensor(primals_1, 1, 25, 26)
        slice_3353 = torch.ops.aten.slice.Tensor(primals_3, 1, 25, 26)
        slice_3356 = torch.ops.aten.slice.Tensor(primals_4, 1, 25, 26)
        div_50 = torch.ops.aten.div.Tensor(slice_3350, clamp_min_125);  slice_3350 = None
        mul_350 = torch.ops.aten.mul.Tensor(add_192, 0.95)
        mul_351 = torch.ops.aten.mul.Tensor(slice_3353, 0.05);  slice_3353 = None
        add_200 = torch.ops.aten.add.Tensor(mul_350, mul_351);  mul_350 = mul_351 = None
        mul_352 = torch.ops.aten.mul.Tensor(add_193, 0.95);  add_193 = None
        mul_353 = torch.ops.aten.mul.Tensor(div_50, 0.05)
        add_201 = torch.ops.aten.add.Tensor(mul_352, mul_353);  mul_352 = mul_353 = None
        sub_100 = torch.ops.aten.sub.Tensor(div_50, 1.0)
        mul_354 = torch.ops.aten.mul.Tensor(clamp_min_121, 0.95);  clamp_min_121 = None
        mul_355 = torch.ops.aten.mul.Tensor(sub_100, sub_100)
        mul_356 = torch.ops.aten.mul.Tensor(mul_355, 0.05);  mul_355 = None
        add_202 = torch.ops.aten.add.Tensor(mul_354, mul_356);  mul_354 = mul_356 = None
        clamp_min_126 = torch.ops.aten.clamp_min.default(add_202, 0.0)
        sub_101 = torch.ops.aten.sub.Tensor(add_201, 1.5)
        mul_357 = torch.ops.aten.mul.Tensor(sub_101, 4.0);  sub_101 = None
        sub_102 = torch.ops.aten.sub.Tensor(clamp_min_126, 0.1)
        mul_358 = torch.ops.aten.mul.Tensor(sub_102, 2.0);  sub_102 = None
        add_203 = torch.ops.aten.add.Tensor(mul_357, mul_358);  mul_357 = mul_358 = None
        sigmoid_25 = torch.ops.aten.sigmoid.default(add_203);  add_203 = None
        mul_359 = torch.ops.aten.mul.Tensor(sigmoid_25, 0.25)
        add_204 = torch.ops.aten.add.Tensor(mul_359, 0.01);  mul_359 = None
        add_205 = torch.ops.aten.add.Tensor(clamp_min_124, add_204);  clamp_min_124 = add_204 = None
        add_206 = torch.ops.aten.add.Tensor(add_205, clamp_min_125)
        clamp_min_127 = torch.ops.aten.clamp_min.default(add_206, 1e-06);  add_206 = None
        div_51 = torch.ops.aten.div.Tensor(add_205, clamp_min_127);  clamp_min_127 = None
        mul_360 = torch.ops.aten.mul.Tensor(add_200, slice_3356);  slice_3356 = None
        mul_361 = torch.ops.aten.mul.Tensor(mul_360, sub_100);  mul_360 = sub_100 = None
        mul_362 = torch.ops.aten.mul.Tensor(mul_361, 0.02);  mul_361 = None
        add_207 = torch.ops.aten.add.Tensor(clamp_max_24, mul_362);  clamp_max_24 = mul_362 = None
        clamp_min_128 = torch.ops.aten.clamp_min.default(add_207, -8.0)
        clamp_max_25 = torch.ops.aten.clamp_max.default(clamp_min_128, 8.0);  clamp_min_128 = None
        exp_51 = torch.ops.aten.exp.default(clamp_max_25)
        sub_103 = torch.ops.aten.sub.Tensor(1.0, div_51)
        mul_363 = torch.ops.aten.mul.Tensor(sub_103, add_205);  sub_103 = None
        clamp_min_129 = torch.ops.aten.clamp_min.default(mul_363, 1e-06);  mul_363 = None
        slice_3362 = torch.ops.aten.slice.Tensor(slice_scatter_649, 1, 25, 26)
        copy_225 = torch.ops.aten.copy.default(slice_3362, div_51);  slice_3362 = div_51 = None
        slice_scatter_676 = torch.ops.aten.slice_scatter.default(slice_scatter_649, copy_225, 1, 25, 26);  slice_scatter_649 = copy_225 = None
        slice_3376 = torch.ops.aten.slice.Tensor(slice_scatter_652, 1, 25, 26)
        copy_226 = torch.ops.aten.copy.default(slice_3376, div_50);  slice_3376 = None
        slice_scatter_679 = torch.ops.aten.slice_scatter.default(slice_scatter_652, copy_226, 1, 25, 26);  slice_scatter_652 = copy_226 = None
        slice_3390 = torch.ops.aten.slice.Tensor(slice_scatter_655, 1, 25, 26)
        copy_227 = torch.ops.aten.copy.default(slice_3390, sigmoid_25);  slice_3390 = None
        slice_scatter_682 = torch.ops.aten.slice_scatter.default(slice_scatter_655, copy_227, 1, 25, 26);  slice_scatter_655 = copy_227 = None
        slice_3404 = torch.ops.aten.slice.Tensor(slice_scatter_658, 1, 25, 26)
        copy_228 = torch.ops.aten.copy.default(slice_3404, clamp_min_125);  slice_3404 = None
        slice_scatter_685 = torch.ops.aten.slice_scatter.default(slice_scatter_658, copy_228, 1, 25, 26);  slice_scatter_658 = copy_228 = None
        slice_3418 = torch.ops.aten.slice.Tensor(slice_scatter_661, 1, 25, 26)
        copy_229 = torch.ops.aten.copy.default(slice_3418, exp_51);  slice_3418 = None
        slice_scatter_688 = torch.ops.aten.slice_scatter.default(slice_scatter_661, copy_229, 1, 25, 26);  slice_scatter_661 = copy_229 = None
        slice_3432 = torch.ops.aten.slice.Tensor(slice_scatter_664, 1, 25, 26)
        copy_230 = torch.ops.aten.copy.default(slice_3432, clamp_min_129);  slice_3432 = None
        slice_scatter_691 = torch.ops.aten.slice_scatter.default(slice_scatter_664, copy_230, 1, 25, 26);  slice_scatter_664 = copy_230 = None
        slice_3446 = torch.ops.aten.slice.Tensor(slice_scatter_667, 1, 25, 26)
        copy_231 = torch.ops.aten.copy.default(slice_3446, add_201);  slice_3446 = None
        slice_scatter_694 = torch.ops.aten.slice_scatter.default(slice_scatter_667, copy_231, 1, 25, 26);  slice_scatter_667 = copy_231 = None
        slice_3460 = torch.ops.aten.slice.Tensor(slice_scatter_670, 1, 25, 26)
        copy_232 = torch.ops.aten.copy.default(slice_3460, clamp_min_126);  slice_3460 = None
        slice_scatter_697 = torch.ops.aten.slice_scatter.default(slice_scatter_670, copy_232, 1, 25, 26);  slice_scatter_670 = copy_232 = None
        slice_3474 = torch.ops.aten.slice.Tensor(slice_scatter_673, 1, 25, 26)
        copy_233 = torch.ops.aten.copy.default(slice_3474, add_200);  slice_3474 = None
        slice_scatter_700 = torch.ops.aten.slice_scatter.default(slice_scatter_673, copy_233, 1, 25, 26);  slice_scatter_673 = copy_233 = None
        clamp_min_130 = torch.ops.aten.clamp_min.default(exp_51, 1e-06)
        slice_3485 = torch.ops.aten.slice.Tensor(primals_1, 1, 26, 27)
        slice_3488 = torch.ops.aten.slice.Tensor(primals_3, 1, 26, 27)
        slice_3491 = torch.ops.aten.slice.Tensor(primals_4, 1, 26, 27)
        div_52 = torch.ops.aten.div.Tensor(slice_3485, clamp_min_130);  slice_3485 = None
        mul_364 = torch.ops.aten.mul.Tensor(add_200, 0.95)
        mul_365 = torch.ops.aten.mul.Tensor(slice_3488, 0.05);  slice_3488 = None
        add_208 = torch.ops.aten.add.Tensor(mul_364, mul_365);  mul_364 = mul_365 = None
        mul_366 = torch.ops.aten.mul.Tensor(add_201, 0.95);  add_201 = None
        mul_367 = torch.ops.aten.mul.Tensor(div_52, 0.05)
        add_209 = torch.ops.aten.add.Tensor(mul_366, mul_367);  mul_366 = mul_367 = None
        sub_104 = torch.ops.aten.sub.Tensor(div_52, 1.0)
        mul_368 = torch.ops.aten.mul.Tensor(clamp_min_126, 0.95);  clamp_min_126 = None
        mul_369 = torch.ops.aten.mul.Tensor(sub_104, sub_104)
        mul_370 = torch.ops.aten.mul.Tensor(mul_369, 0.05);  mul_369 = None
        add_210 = torch.ops.aten.add.Tensor(mul_368, mul_370);  mul_368 = mul_370 = None
        clamp_min_131 = torch.ops.aten.clamp_min.default(add_210, 0.0)
        sub_105 = torch.ops.aten.sub.Tensor(add_209, 1.5)
        mul_371 = torch.ops.aten.mul.Tensor(sub_105, 4.0);  sub_105 = None
        sub_106 = torch.ops.aten.sub.Tensor(clamp_min_131, 0.1)
        mul_372 = torch.ops.aten.mul.Tensor(sub_106, 2.0);  sub_106 = None
        add_211 = torch.ops.aten.add.Tensor(mul_371, mul_372);  mul_371 = mul_372 = None
        sigmoid_26 = torch.ops.aten.sigmoid.default(add_211);  add_211 = None
        mul_373 = torch.ops.aten.mul.Tensor(sigmoid_26, 0.25)
        add_212 = torch.ops.aten.add.Tensor(mul_373, 0.01);  mul_373 = None
        add_213 = torch.ops.aten.add.Tensor(clamp_min_129, add_212);  clamp_min_129 = add_212 = None
        add_214 = torch.ops.aten.add.Tensor(add_213, clamp_min_130)
        clamp_min_132 = torch.ops.aten.clamp_min.default(add_214, 1e-06);  add_214 = None
        div_53 = torch.ops.aten.div.Tensor(add_213, clamp_min_132);  clamp_min_132 = None
        mul_374 = torch.ops.aten.mul.Tensor(add_208, slice_3491);  slice_3491 = None
        mul_375 = torch.ops.aten.mul.Tensor(mul_374, sub_104);  mul_374 = sub_104 = None
        mul_376 = torch.ops.aten.mul.Tensor(mul_375, 0.02);  mul_375 = None
        add_215 = torch.ops.aten.add.Tensor(clamp_max_25, mul_376);  clamp_max_25 = mul_376 = None
        clamp_min_133 = torch.ops.aten.clamp_min.default(add_215, -8.0)
        clamp_max_26 = torch.ops.aten.clamp_max.default(clamp_min_133, 8.0);  clamp_min_133 = None
        exp_53 = torch.ops.aten.exp.default(clamp_max_26)
        sub_107 = torch.ops.aten.sub.Tensor(1.0, div_53)
        mul_377 = torch.ops.aten.mul.Tensor(sub_107, add_213);  sub_107 = None
        clamp_min_134 = torch.ops.aten.clamp_min.default(mul_377, 1e-06);  mul_377 = None
        slice_3497 = torch.ops.aten.slice.Tensor(slice_scatter_676, 1, 26, 27)
        copy_234 = torch.ops.aten.copy.default(slice_3497, div_53);  slice_3497 = div_53 = None
        slice_scatter_703 = torch.ops.aten.slice_scatter.default(slice_scatter_676, copy_234, 1, 26, 27);  slice_scatter_676 = copy_234 = None
        slice_3511 = torch.ops.aten.slice.Tensor(slice_scatter_679, 1, 26, 27)
        copy_235 = torch.ops.aten.copy.default(slice_3511, div_52);  slice_3511 = None
        slice_scatter_706 = torch.ops.aten.slice_scatter.default(slice_scatter_679, copy_235, 1, 26, 27);  slice_scatter_679 = copy_235 = None
        slice_3525 = torch.ops.aten.slice.Tensor(slice_scatter_682, 1, 26, 27)
        copy_236 = torch.ops.aten.copy.default(slice_3525, sigmoid_26);  slice_3525 = None
        slice_scatter_709 = torch.ops.aten.slice_scatter.default(slice_scatter_682, copy_236, 1, 26, 27);  slice_scatter_682 = copy_236 = None
        slice_3539 = torch.ops.aten.slice.Tensor(slice_scatter_685, 1, 26, 27)
        copy_237 = torch.ops.aten.copy.default(slice_3539, clamp_min_130);  slice_3539 = None
        slice_scatter_712 = torch.ops.aten.slice_scatter.default(slice_scatter_685, copy_237, 1, 26, 27);  slice_scatter_685 = copy_237 = None
        slice_3553 = torch.ops.aten.slice.Tensor(slice_scatter_688, 1, 26, 27)
        copy_238 = torch.ops.aten.copy.default(slice_3553, exp_53);  slice_3553 = None
        slice_scatter_715 = torch.ops.aten.slice_scatter.default(slice_scatter_688, copy_238, 1, 26, 27);  slice_scatter_688 = copy_238 = None
        slice_3567 = torch.ops.aten.slice.Tensor(slice_scatter_691, 1, 26, 27)
        copy_239 = torch.ops.aten.copy.default(slice_3567, clamp_min_134);  slice_3567 = None
        slice_scatter_718 = torch.ops.aten.slice_scatter.default(slice_scatter_691, copy_239, 1, 26, 27);  slice_scatter_691 = copy_239 = None
        slice_3581 = torch.ops.aten.slice.Tensor(slice_scatter_694, 1, 26, 27)
        copy_240 = torch.ops.aten.copy.default(slice_3581, add_209);  slice_3581 = None
        slice_scatter_721 = torch.ops.aten.slice_scatter.default(slice_scatter_694, copy_240, 1, 26, 27);  slice_scatter_694 = copy_240 = None
        slice_3595 = torch.ops.aten.slice.Tensor(slice_scatter_697, 1, 26, 27)
        copy_241 = torch.ops.aten.copy.default(slice_3595, clamp_min_131);  slice_3595 = None
        slice_scatter_724 = torch.ops.aten.slice_scatter.default(slice_scatter_697, copy_241, 1, 26, 27);  slice_scatter_697 = copy_241 = None
        slice_3609 = torch.ops.aten.slice.Tensor(slice_scatter_700, 1, 26, 27)
        copy_242 = torch.ops.aten.copy.default(slice_3609, add_208);  slice_3609 = None
        slice_scatter_727 = torch.ops.aten.slice_scatter.default(slice_scatter_700, copy_242, 1, 26, 27);  slice_scatter_700 = copy_242 = None
        clamp_min_135 = torch.ops.aten.clamp_min.default(exp_53, 1e-06)
        slice_3620 = torch.ops.aten.slice.Tensor(primals_1, 1, 27, 28)
        slice_3623 = torch.ops.aten.slice.Tensor(primals_3, 1, 27, 28)
        slice_3626 = torch.ops.aten.slice.Tensor(primals_4, 1, 27, 28)
        div_54 = torch.ops.aten.div.Tensor(slice_3620, clamp_min_135);  slice_3620 = None
        mul_378 = torch.ops.aten.mul.Tensor(add_208, 0.95)
        mul_379 = torch.ops.aten.mul.Tensor(slice_3623, 0.05);  slice_3623 = None
        add_216 = torch.ops.aten.add.Tensor(mul_378, mul_379);  mul_378 = mul_379 = None
        mul_380 = torch.ops.aten.mul.Tensor(add_209, 0.95);  add_209 = None
        mul_381 = torch.ops.aten.mul.Tensor(div_54, 0.05)
        add_217 = torch.ops.aten.add.Tensor(mul_380, mul_381);  mul_380 = mul_381 = None
        sub_108 = torch.ops.aten.sub.Tensor(div_54, 1.0)
        mul_382 = torch.ops.aten.mul.Tensor(clamp_min_131, 0.95);  clamp_min_131 = None
        mul_383 = torch.ops.aten.mul.Tensor(sub_108, sub_108)
        mul_384 = torch.ops.aten.mul.Tensor(mul_383, 0.05);  mul_383 = None
        add_218 = torch.ops.aten.add.Tensor(mul_382, mul_384);  mul_382 = mul_384 = None
        clamp_min_136 = torch.ops.aten.clamp_min.default(add_218, 0.0)
        sub_109 = torch.ops.aten.sub.Tensor(add_217, 1.5)
        mul_385 = torch.ops.aten.mul.Tensor(sub_109, 4.0);  sub_109 = None
        sub_110 = torch.ops.aten.sub.Tensor(clamp_min_136, 0.1)
        mul_386 = torch.ops.aten.mul.Tensor(sub_110, 2.0);  sub_110 = None
        add_219 = torch.ops.aten.add.Tensor(mul_385, mul_386);  mul_385 = mul_386 = None
        sigmoid_27 = torch.ops.aten.sigmoid.default(add_219);  add_219 = None
        mul_387 = torch.ops.aten.mul.Tensor(sigmoid_27, 0.25)
        add_220 = torch.ops.aten.add.Tensor(mul_387, 0.01);  mul_387 = None
        add_221 = torch.ops.aten.add.Tensor(clamp_min_134, add_220);  clamp_min_134 = add_220 = None
        add_222 = torch.ops.aten.add.Tensor(add_221, clamp_min_135)
        clamp_min_137 = torch.ops.aten.clamp_min.default(add_222, 1e-06);  add_222 = None
        div_55 = torch.ops.aten.div.Tensor(add_221, clamp_min_137);  clamp_min_137 = None
        mul_388 = torch.ops.aten.mul.Tensor(add_216, slice_3626);  slice_3626 = None
        mul_389 = torch.ops.aten.mul.Tensor(mul_388, sub_108);  mul_388 = sub_108 = None
        mul_390 = torch.ops.aten.mul.Tensor(mul_389, 0.02);  mul_389 = None
        add_223 = torch.ops.aten.add.Tensor(clamp_max_26, mul_390);  clamp_max_26 = mul_390 = None
        clamp_min_138 = torch.ops.aten.clamp_min.default(add_223, -8.0)
        clamp_max_27 = torch.ops.aten.clamp_max.default(clamp_min_138, 8.0);  clamp_min_138 = None
        exp_55 = torch.ops.aten.exp.default(clamp_max_27)
        sub_111 = torch.ops.aten.sub.Tensor(1.0, div_55)
        mul_391 = torch.ops.aten.mul.Tensor(sub_111, add_221);  sub_111 = None
        clamp_min_139 = torch.ops.aten.clamp_min.default(mul_391, 1e-06);  mul_391 = None
        slice_3632 = torch.ops.aten.slice.Tensor(slice_scatter_703, 1, 27, 28)
        copy_243 = torch.ops.aten.copy.default(slice_3632, div_55);  slice_3632 = div_55 = None
        slice_scatter_730 = torch.ops.aten.slice_scatter.default(slice_scatter_703, copy_243, 1, 27, 28);  slice_scatter_703 = copy_243 = None
        slice_3646 = torch.ops.aten.slice.Tensor(slice_scatter_706, 1, 27, 28)
        copy_244 = torch.ops.aten.copy.default(slice_3646, div_54);  slice_3646 = None
        slice_scatter_733 = torch.ops.aten.slice_scatter.default(slice_scatter_706, copy_244, 1, 27, 28);  slice_scatter_706 = copy_244 = None
        slice_3660 = torch.ops.aten.slice.Tensor(slice_scatter_709, 1, 27, 28)
        copy_245 = torch.ops.aten.copy.default(slice_3660, sigmoid_27);  slice_3660 = None
        slice_scatter_736 = torch.ops.aten.slice_scatter.default(slice_scatter_709, copy_245, 1, 27, 28);  slice_scatter_709 = copy_245 = None
        slice_3674 = torch.ops.aten.slice.Tensor(slice_scatter_712, 1, 27, 28)
        copy_246 = torch.ops.aten.copy.default(slice_3674, clamp_min_135);  slice_3674 = None
        slice_scatter_739 = torch.ops.aten.slice_scatter.default(slice_scatter_712, copy_246, 1, 27, 28);  slice_scatter_712 = copy_246 = None
        slice_3688 = torch.ops.aten.slice.Tensor(slice_scatter_715, 1, 27, 28)
        copy_247 = torch.ops.aten.copy.default(slice_3688, exp_55);  slice_3688 = None
        slice_scatter_742 = torch.ops.aten.slice_scatter.default(slice_scatter_715, copy_247, 1, 27, 28);  slice_scatter_715 = copy_247 = None
        slice_3702 = torch.ops.aten.slice.Tensor(slice_scatter_718, 1, 27, 28)
        copy_248 = torch.ops.aten.copy.default(slice_3702, clamp_min_139);  slice_3702 = None
        slice_scatter_745 = torch.ops.aten.slice_scatter.default(slice_scatter_718, copy_248, 1, 27, 28);  slice_scatter_718 = copy_248 = None
        slice_3716 = torch.ops.aten.slice.Tensor(slice_scatter_721, 1, 27, 28)
        copy_249 = torch.ops.aten.copy.default(slice_3716, add_217);  slice_3716 = None
        slice_scatter_748 = torch.ops.aten.slice_scatter.default(slice_scatter_721, copy_249, 1, 27, 28);  slice_scatter_721 = copy_249 = None
        slice_3730 = torch.ops.aten.slice.Tensor(slice_scatter_724, 1, 27, 28)
        copy_250 = torch.ops.aten.copy.default(slice_3730, clamp_min_136);  slice_3730 = None
        slice_scatter_751 = torch.ops.aten.slice_scatter.default(slice_scatter_724, copy_250, 1, 27, 28);  slice_scatter_724 = copy_250 = None
        slice_3744 = torch.ops.aten.slice.Tensor(slice_scatter_727, 1, 27, 28)
        copy_251 = torch.ops.aten.copy.default(slice_3744, add_216);  slice_3744 = None
        slice_scatter_754 = torch.ops.aten.slice_scatter.default(slice_scatter_727, copy_251, 1, 27, 28);  slice_scatter_727 = copy_251 = None
        clamp_min_140 = torch.ops.aten.clamp_min.default(exp_55, 1e-06)
        slice_3755 = torch.ops.aten.slice.Tensor(primals_1, 1, 28, 29)
        slice_3758 = torch.ops.aten.slice.Tensor(primals_3, 1, 28, 29)
        slice_3761 = torch.ops.aten.slice.Tensor(primals_4, 1, 28, 29)
        div_56 = torch.ops.aten.div.Tensor(slice_3755, clamp_min_140);  slice_3755 = None
        mul_392 = torch.ops.aten.mul.Tensor(add_216, 0.95)
        mul_393 = torch.ops.aten.mul.Tensor(slice_3758, 0.05);  slice_3758 = None
        add_224 = torch.ops.aten.add.Tensor(mul_392, mul_393);  mul_392 = mul_393 = None
        mul_394 = torch.ops.aten.mul.Tensor(add_217, 0.95);  add_217 = None
        mul_395 = torch.ops.aten.mul.Tensor(div_56, 0.05)
        add_225 = torch.ops.aten.add.Tensor(mul_394, mul_395);  mul_394 = mul_395 = None
        sub_112 = torch.ops.aten.sub.Tensor(div_56, 1.0)
        mul_396 = torch.ops.aten.mul.Tensor(clamp_min_136, 0.95);  clamp_min_136 = None
        mul_397 = torch.ops.aten.mul.Tensor(sub_112, sub_112)
        mul_398 = torch.ops.aten.mul.Tensor(mul_397, 0.05);  mul_397 = None
        add_226 = torch.ops.aten.add.Tensor(mul_396, mul_398);  mul_396 = mul_398 = None
        clamp_min_141 = torch.ops.aten.clamp_min.default(add_226, 0.0)
        sub_113 = torch.ops.aten.sub.Tensor(add_225, 1.5)
        mul_399 = torch.ops.aten.mul.Tensor(sub_113, 4.0);  sub_113 = None
        sub_114 = torch.ops.aten.sub.Tensor(clamp_min_141, 0.1)
        mul_400 = torch.ops.aten.mul.Tensor(sub_114, 2.0);  sub_114 = None
        add_227 = torch.ops.aten.add.Tensor(mul_399, mul_400);  mul_399 = mul_400 = None
        sigmoid_28 = torch.ops.aten.sigmoid.default(add_227);  add_227 = None
        mul_401 = torch.ops.aten.mul.Tensor(sigmoid_28, 0.25)
        add_228 = torch.ops.aten.add.Tensor(mul_401, 0.01);  mul_401 = None
        add_229 = torch.ops.aten.add.Tensor(clamp_min_139, add_228);  clamp_min_139 = add_228 = None
        add_230 = torch.ops.aten.add.Tensor(add_229, clamp_min_140)
        clamp_min_142 = torch.ops.aten.clamp_min.default(add_230, 1e-06);  add_230 = None
        div_57 = torch.ops.aten.div.Tensor(add_229, clamp_min_142);  clamp_min_142 = None
        mul_402 = torch.ops.aten.mul.Tensor(add_224, slice_3761);  slice_3761 = None
        mul_403 = torch.ops.aten.mul.Tensor(mul_402, sub_112);  mul_402 = sub_112 = None
        mul_404 = torch.ops.aten.mul.Tensor(mul_403, 0.02);  mul_403 = None
        add_231 = torch.ops.aten.add.Tensor(clamp_max_27, mul_404);  clamp_max_27 = mul_404 = None
        clamp_min_143 = torch.ops.aten.clamp_min.default(add_231, -8.0)
        clamp_max_28 = torch.ops.aten.clamp_max.default(clamp_min_143, 8.0);  clamp_min_143 = None
        exp_57 = torch.ops.aten.exp.default(clamp_max_28)
        sub_115 = torch.ops.aten.sub.Tensor(1.0, div_57)
        mul_405 = torch.ops.aten.mul.Tensor(sub_115, add_229);  sub_115 = None
        clamp_min_144 = torch.ops.aten.clamp_min.default(mul_405, 1e-06);  mul_405 = None
        slice_3767 = torch.ops.aten.slice.Tensor(slice_scatter_730, 1, 28, 29)
        copy_252 = torch.ops.aten.copy.default(slice_3767, div_57);  slice_3767 = div_57 = None
        slice_scatter_757 = torch.ops.aten.slice_scatter.default(slice_scatter_730, copy_252, 1, 28, 29);  slice_scatter_730 = copy_252 = None
        slice_3781 = torch.ops.aten.slice.Tensor(slice_scatter_733, 1, 28, 29)
        copy_253 = torch.ops.aten.copy.default(slice_3781, div_56);  slice_3781 = None
        slice_scatter_760 = torch.ops.aten.slice_scatter.default(slice_scatter_733, copy_253, 1, 28, 29);  slice_scatter_733 = copy_253 = None
        slice_3795 = torch.ops.aten.slice.Tensor(slice_scatter_736, 1, 28, 29)
        copy_254 = torch.ops.aten.copy.default(slice_3795, sigmoid_28);  slice_3795 = None
        slice_scatter_763 = torch.ops.aten.slice_scatter.default(slice_scatter_736, copy_254, 1, 28, 29);  slice_scatter_736 = copy_254 = None
        slice_3809 = torch.ops.aten.slice.Tensor(slice_scatter_739, 1, 28, 29)
        copy_255 = torch.ops.aten.copy.default(slice_3809, clamp_min_140);  slice_3809 = None
        slice_scatter_766 = torch.ops.aten.slice_scatter.default(slice_scatter_739, copy_255, 1, 28, 29);  slice_scatter_739 = copy_255 = None
        slice_3823 = torch.ops.aten.slice.Tensor(slice_scatter_742, 1, 28, 29)
        copy_256 = torch.ops.aten.copy.default(slice_3823, exp_57);  slice_3823 = None
        slice_scatter_769 = torch.ops.aten.slice_scatter.default(slice_scatter_742, copy_256, 1, 28, 29);  slice_scatter_742 = copy_256 = None
        slice_3837 = torch.ops.aten.slice.Tensor(slice_scatter_745, 1, 28, 29)
        copy_257 = torch.ops.aten.copy.default(slice_3837, clamp_min_144);  slice_3837 = None
        slice_scatter_772 = torch.ops.aten.slice_scatter.default(slice_scatter_745, copy_257, 1, 28, 29);  slice_scatter_745 = copy_257 = None
        slice_3851 = torch.ops.aten.slice.Tensor(slice_scatter_748, 1, 28, 29)
        copy_258 = torch.ops.aten.copy.default(slice_3851, add_225);  slice_3851 = None
        slice_scatter_775 = torch.ops.aten.slice_scatter.default(slice_scatter_748, copy_258, 1, 28, 29);  slice_scatter_748 = copy_258 = None
        slice_3865 = torch.ops.aten.slice.Tensor(slice_scatter_751, 1, 28, 29)
        copy_259 = torch.ops.aten.copy.default(slice_3865, clamp_min_141);  slice_3865 = None
        slice_scatter_778 = torch.ops.aten.slice_scatter.default(slice_scatter_751, copy_259, 1, 28, 29);  slice_scatter_751 = copy_259 = None
        slice_3879 = torch.ops.aten.slice.Tensor(slice_scatter_754, 1, 28, 29)
        copy_260 = torch.ops.aten.copy.default(slice_3879, add_224);  slice_3879 = None
        slice_scatter_781 = torch.ops.aten.slice_scatter.default(slice_scatter_754, copy_260, 1, 28, 29);  slice_scatter_754 = copy_260 = None
        clamp_min_145 = torch.ops.aten.clamp_min.default(exp_57, 1e-06)
        slice_3890 = torch.ops.aten.slice.Tensor(primals_1, 1, 29, 30)
        slice_3893 = torch.ops.aten.slice.Tensor(primals_3, 1, 29, 30)
        slice_3896 = torch.ops.aten.slice.Tensor(primals_4, 1, 29, 30)
        div_58 = torch.ops.aten.div.Tensor(slice_3890, clamp_min_145);  slice_3890 = None
        mul_406 = torch.ops.aten.mul.Tensor(add_224, 0.95)
        mul_407 = torch.ops.aten.mul.Tensor(slice_3893, 0.05);  slice_3893 = None
        add_232 = torch.ops.aten.add.Tensor(mul_406, mul_407);  mul_406 = mul_407 = None
        mul_408 = torch.ops.aten.mul.Tensor(add_225, 0.95);  add_225 = None
        mul_409 = torch.ops.aten.mul.Tensor(div_58, 0.05)
        add_233 = torch.ops.aten.add.Tensor(mul_408, mul_409);  mul_408 = mul_409 = None
        sub_116 = torch.ops.aten.sub.Tensor(div_58, 1.0)
        mul_410 = torch.ops.aten.mul.Tensor(clamp_min_141, 0.95);  clamp_min_141 = None
        mul_411 = torch.ops.aten.mul.Tensor(sub_116, sub_116)
        mul_412 = torch.ops.aten.mul.Tensor(mul_411, 0.05);  mul_411 = None
        add_234 = torch.ops.aten.add.Tensor(mul_410, mul_412);  mul_410 = mul_412 = None
        clamp_min_146 = torch.ops.aten.clamp_min.default(add_234, 0.0)
        sub_117 = torch.ops.aten.sub.Tensor(add_233, 1.5)
        mul_413 = torch.ops.aten.mul.Tensor(sub_117, 4.0);  sub_117 = None
        sub_118 = torch.ops.aten.sub.Tensor(clamp_min_146, 0.1)
        mul_414 = torch.ops.aten.mul.Tensor(sub_118, 2.0);  sub_118 = None
        add_235 = torch.ops.aten.add.Tensor(mul_413, mul_414);  mul_413 = mul_414 = None
        sigmoid_29 = torch.ops.aten.sigmoid.default(add_235);  add_235 = None
        mul_415 = torch.ops.aten.mul.Tensor(sigmoid_29, 0.25)
        add_236 = torch.ops.aten.add.Tensor(mul_415, 0.01);  mul_415 = None
        add_237 = torch.ops.aten.add.Tensor(clamp_min_144, add_236);  clamp_min_144 = add_236 = None
        add_238 = torch.ops.aten.add.Tensor(add_237, clamp_min_145)
        clamp_min_147 = torch.ops.aten.clamp_min.default(add_238, 1e-06);  add_238 = None
        div_59 = torch.ops.aten.div.Tensor(add_237, clamp_min_147);  clamp_min_147 = None
        mul_416 = torch.ops.aten.mul.Tensor(add_232, slice_3896);  slice_3896 = None
        mul_417 = torch.ops.aten.mul.Tensor(mul_416, sub_116);  mul_416 = sub_116 = None
        mul_418 = torch.ops.aten.mul.Tensor(mul_417, 0.02);  mul_417 = None
        add_239 = torch.ops.aten.add.Tensor(clamp_max_28, mul_418);  clamp_max_28 = mul_418 = None
        clamp_min_148 = torch.ops.aten.clamp_min.default(add_239, -8.0)
        clamp_max_29 = torch.ops.aten.clamp_max.default(clamp_min_148, 8.0);  clamp_min_148 = None
        exp_59 = torch.ops.aten.exp.default(clamp_max_29)
        sub_119 = torch.ops.aten.sub.Tensor(1.0, div_59)
        mul_419 = torch.ops.aten.mul.Tensor(sub_119, add_237);  sub_119 = None
        clamp_min_149 = torch.ops.aten.clamp_min.default(mul_419, 1e-06);  mul_419 = None
        slice_3902 = torch.ops.aten.slice.Tensor(slice_scatter_757, 1, 29, 30)
        copy_261 = torch.ops.aten.copy.default(slice_3902, div_59);  slice_3902 = div_59 = None
        slice_scatter_784 = torch.ops.aten.slice_scatter.default(slice_scatter_757, copy_261, 1, 29, 30);  slice_scatter_757 = copy_261 = None
        slice_3916 = torch.ops.aten.slice.Tensor(slice_scatter_760, 1, 29, 30)
        copy_262 = torch.ops.aten.copy.default(slice_3916, div_58);  slice_3916 = None
        slice_scatter_787 = torch.ops.aten.slice_scatter.default(slice_scatter_760, copy_262, 1, 29, 30);  slice_scatter_760 = copy_262 = None
        slice_3930 = torch.ops.aten.slice.Tensor(slice_scatter_763, 1, 29, 30)
        copy_263 = torch.ops.aten.copy.default(slice_3930, sigmoid_29);  slice_3930 = None
        slice_scatter_790 = torch.ops.aten.slice_scatter.default(slice_scatter_763, copy_263, 1, 29, 30);  slice_scatter_763 = copy_263 = None
        slice_3944 = torch.ops.aten.slice.Tensor(slice_scatter_766, 1, 29, 30)
        copy_264 = torch.ops.aten.copy.default(slice_3944, clamp_min_145);  slice_3944 = None
        slice_scatter_793 = torch.ops.aten.slice_scatter.default(slice_scatter_766, copy_264, 1, 29, 30);  slice_scatter_766 = copy_264 = None
        slice_3958 = torch.ops.aten.slice.Tensor(slice_scatter_769, 1, 29, 30)
        copy_265 = torch.ops.aten.copy.default(slice_3958, exp_59);  slice_3958 = None
        slice_scatter_796 = torch.ops.aten.slice_scatter.default(slice_scatter_769, copy_265, 1, 29, 30);  slice_scatter_769 = copy_265 = None
        slice_3972 = torch.ops.aten.slice.Tensor(slice_scatter_772, 1, 29, 30)
        copy_266 = torch.ops.aten.copy.default(slice_3972, clamp_min_149);  slice_3972 = None
        slice_scatter_799 = torch.ops.aten.slice_scatter.default(slice_scatter_772, copy_266, 1, 29, 30);  slice_scatter_772 = copy_266 = None
        slice_3986 = torch.ops.aten.slice.Tensor(slice_scatter_775, 1, 29, 30)
        copy_267 = torch.ops.aten.copy.default(slice_3986, add_233);  slice_3986 = None
        slice_scatter_802 = torch.ops.aten.slice_scatter.default(slice_scatter_775, copy_267, 1, 29, 30);  slice_scatter_775 = copy_267 = None
        slice_4000 = torch.ops.aten.slice.Tensor(slice_scatter_778, 1, 29, 30)
        copy_268 = torch.ops.aten.copy.default(slice_4000, clamp_min_146);  slice_4000 = None
        slice_scatter_805 = torch.ops.aten.slice_scatter.default(slice_scatter_778, copy_268, 1, 29, 30);  slice_scatter_778 = copy_268 = None
        slice_4014 = torch.ops.aten.slice.Tensor(slice_scatter_781, 1, 29, 30)
        copy_269 = torch.ops.aten.copy.default(slice_4014, add_232);  slice_4014 = None
        slice_scatter_808 = torch.ops.aten.slice_scatter.default(slice_scatter_781, copy_269, 1, 29, 30);  slice_scatter_781 = copy_269 = None
        clamp_min_150 = torch.ops.aten.clamp_min.default(exp_59, 1e-06)
        slice_4025 = torch.ops.aten.slice.Tensor(primals_1, 1, 30, 31)
        slice_4028 = torch.ops.aten.slice.Tensor(primals_3, 1, 30, 31)
        slice_4031 = torch.ops.aten.slice.Tensor(primals_4, 1, 30, 31)
        div_60 = torch.ops.aten.div.Tensor(slice_4025, clamp_min_150);  slice_4025 = None
        mul_420 = torch.ops.aten.mul.Tensor(add_232, 0.95)
        mul_421 = torch.ops.aten.mul.Tensor(slice_4028, 0.05);  slice_4028 = None
        add_240 = torch.ops.aten.add.Tensor(mul_420, mul_421);  mul_420 = mul_421 = None
        mul_422 = torch.ops.aten.mul.Tensor(add_233, 0.95);  add_233 = None
        mul_423 = torch.ops.aten.mul.Tensor(div_60, 0.05)
        add_241 = torch.ops.aten.add.Tensor(mul_422, mul_423);  mul_422 = mul_423 = None
        sub_120 = torch.ops.aten.sub.Tensor(div_60, 1.0)
        mul_424 = torch.ops.aten.mul.Tensor(clamp_min_146, 0.95);  clamp_min_146 = None
        mul_425 = torch.ops.aten.mul.Tensor(sub_120, sub_120)
        mul_426 = torch.ops.aten.mul.Tensor(mul_425, 0.05);  mul_425 = None
        add_242 = torch.ops.aten.add.Tensor(mul_424, mul_426);  mul_424 = mul_426 = None
        clamp_min_151 = torch.ops.aten.clamp_min.default(add_242, 0.0)
        sub_121 = torch.ops.aten.sub.Tensor(add_241, 1.5)
        mul_427 = torch.ops.aten.mul.Tensor(sub_121, 4.0);  sub_121 = None
        sub_122 = torch.ops.aten.sub.Tensor(clamp_min_151, 0.1)
        mul_428 = torch.ops.aten.mul.Tensor(sub_122, 2.0);  sub_122 = None
        add_243 = torch.ops.aten.add.Tensor(mul_427, mul_428);  mul_427 = mul_428 = None
        sigmoid_30 = torch.ops.aten.sigmoid.default(add_243);  add_243 = None
        mul_429 = torch.ops.aten.mul.Tensor(sigmoid_30, 0.25)
        add_244 = torch.ops.aten.add.Tensor(mul_429, 0.01);  mul_429 = None
        add_245 = torch.ops.aten.add.Tensor(clamp_min_149, add_244);  clamp_min_149 = add_244 = None
        add_246 = torch.ops.aten.add.Tensor(add_245, clamp_min_150)
        clamp_min_152 = torch.ops.aten.clamp_min.default(add_246, 1e-06);  add_246 = None
        div_61 = torch.ops.aten.div.Tensor(add_245, clamp_min_152);  clamp_min_152 = None
        mul_430 = torch.ops.aten.mul.Tensor(add_240, slice_4031);  slice_4031 = None
        mul_431 = torch.ops.aten.mul.Tensor(mul_430, sub_120);  mul_430 = sub_120 = None
        mul_432 = torch.ops.aten.mul.Tensor(mul_431, 0.02);  mul_431 = None
        add_247 = torch.ops.aten.add.Tensor(clamp_max_29, mul_432);  clamp_max_29 = mul_432 = None
        clamp_min_153 = torch.ops.aten.clamp_min.default(add_247, -8.0)
        clamp_max_30 = torch.ops.aten.clamp_max.default(clamp_min_153, 8.0);  clamp_min_153 = None
        exp_61 = torch.ops.aten.exp.default(clamp_max_30)
        sub_123 = torch.ops.aten.sub.Tensor(1.0, div_61)
        mul_433 = torch.ops.aten.mul.Tensor(sub_123, add_245);  sub_123 = None
        clamp_min_154 = torch.ops.aten.clamp_min.default(mul_433, 1e-06);  mul_433 = None
        slice_4037 = torch.ops.aten.slice.Tensor(slice_scatter_784, 1, 30, 31)
        copy_270 = torch.ops.aten.copy.default(slice_4037, div_61);  slice_4037 = div_61 = None
        slice_scatter_811 = torch.ops.aten.slice_scatter.default(slice_scatter_784, copy_270, 1, 30, 31);  slice_scatter_784 = copy_270 = None
        slice_4051 = torch.ops.aten.slice.Tensor(slice_scatter_787, 1, 30, 31)
        copy_271 = torch.ops.aten.copy.default(slice_4051, div_60);  slice_4051 = None
        slice_scatter_814 = torch.ops.aten.slice_scatter.default(slice_scatter_787, copy_271, 1, 30, 31);  slice_scatter_787 = copy_271 = None
        slice_4065 = torch.ops.aten.slice.Tensor(slice_scatter_790, 1, 30, 31)
        copy_272 = torch.ops.aten.copy.default(slice_4065, sigmoid_30);  slice_4065 = None
        slice_scatter_817 = torch.ops.aten.slice_scatter.default(slice_scatter_790, copy_272, 1, 30, 31);  slice_scatter_790 = copy_272 = None
        slice_4079 = torch.ops.aten.slice.Tensor(slice_scatter_793, 1, 30, 31)
        copy_273 = torch.ops.aten.copy.default(slice_4079, clamp_min_150);  slice_4079 = None
        slice_scatter_820 = torch.ops.aten.slice_scatter.default(slice_scatter_793, copy_273, 1, 30, 31);  slice_scatter_793 = copy_273 = None
        slice_4093 = torch.ops.aten.slice.Tensor(slice_scatter_796, 1, 30, 31)
        copy_274 = torch.ops.aten.copy.default(slice_4093, exp_61);  slice_4093 = None
        slice_scatter_823 = torch.ops.aten.slice_scatter.default(slice_scatter_796, copy_274, 1, 30, 31);  slice_scatter_796 = copy_274 = None
        slice_4107 = torch.ops.aten.slice.Tensor(slice_scatter_799, 1, 30, 31)
        copy_275 = torch.ops.aten.copy.default(slice_4107, clamp_min_154);  slice_4107 = None
        slice_scatter_826 = torch.ops.aten.slice_scatter.default(slice_scatter_799, copy_275, 1, 30, 31);  slice_scatter_799 = copy_275 = None
        slice_4121 = torch.ops.aten.slice.Tensor(slice_scatter_802, 1, 30, 31)
        copy_276 = torch.ops.aten.copy.default(slice_4121, add_241);  slice_4121 = None
        slice_scatter_829 = torch.ops.aten.slice_scatter.default(slice_scatter_802, copy_276, 1, 30, 31);  slice_scatter_802 = copy_276 = None
        slice_4135 = torch.ops.aten.slice.Tensor(slice_scatter_805, 1, 30, 31)
        copy_277 = torch.ops.aten.copy.default(slice_4135, clamp_min_151);  slice_4135 = None
        slice_scatter_832 = torch.ops.aten.slice_scatter.default(slice_scatter_805, copy_277, 1, 30, 31);  slice_scatter_805 = copy_277 = None
        slice_4149 = torch.ops.aten.slice.Tensor(slice_scatter_808, 1, 30, 31)
        copy_278 = torch.ops.aten.copy.default(slice_4149, add_240);  slice_4149 = None
        slice_scatter_835 = torch.ops.aten.slice_scatter.default(slice_scatter_808, copy_278, 1, 30, 31);  slice_scatter_808 = copy_278 = None
        clamp_min_155 = torch.ops.aten.clamp_min.default(exp_61, 1e-06)
        slice_4160 = torch.ops.aten.slice.Tensor(primals_1, 1, 31, 32)
        slice_4163 = torch.ops.aten.slice.Tensor(primals_3, 1, 31, 32)
        slice_4166 = torch.ops.aten.slice.Tensor(primals_4, 1, 31, 32)
        div_62 = torch.ops.aten.div.Tensor(slice_4160, clamp_min_155);  slice_4160 = None
        mul_434 = torch.ops.aten.mul.Tensor(add_240, 0.95)
        mul_435 = torch.ops.aten.mul.Tensor(slice_4163, 0.05);  slice_4163 = None
        add_248 = torch.ops.aten.add.Tensor(mul_434, mul_435);  mul_434 = mul_435 = None
        mul_436 = torch.ops.aten.mul.Tensor(add_241, 0.95);  add_241 = None
        mul_437 = torch.ops.aten.mul.Tensor(div_62, 0.05)
        add_249 = torch.ops.aten.add.Tensor(mul_436, mul_437);  mul_436 = mul_437 = None
        sub_124 = torch.ops.aten.sub.Tensor(div_62, 1.0)
        mul_438 = torch.ops.aten.mul.Tensor(clamp_min_151, 0.95);  clamp_min_151 = None
        mul_439 = torch.ops.aten.mul.Tensor(sub_124, sub_124)
        mul_440 = torch.ops.aten.mul.Tensor(mul_439, 0.05);  mul_439 = None
        add_250 = torch.ops.aten.add.Tensor(mul_438, mul_440);  mul_438 = mul_440 = None
        clamp_min_156 = torch.ops.aten.clamp_min.default(add_250, 0.0)
        sub_125 = torch.ops.aten.sub.Tensor(add_249, 1.5)
        mul_441 = torch.ops.aten.mul.Tensor(sub_125, 4.0);  sub_125 = None
        sub_126 = torch.ops.aten.sub.Tensor(clamp_min_156, 0.1)
        mul_442 = torch.ops.aten.mul.Tensor(sub_126, 2.0);  sub_126 = None
        add_251 = torch.ops.aten.add.Tensor(mul_441, mul_442);  mul_441 = mul_442 = None
        sigmoid_31 = torch.ops.aten.sigmoid.default(add_251);  add_251 = None
        mul_443 = torch.ops.aten.mul.Tensor(sigmoid_31, 0.25)
        add_252 = torch.ops.aten.add.Tensor(mul_443, 0.01);  mul_443 = None
        add_253 = torch.ops.aten.add.Tensor(clamp_min_154, add_252);  clamp_min_154 = add_252 = None
        add_254 = torch.ops.aten.add.Tensor(add_253, clamp_min_155)
        clamp_min_157 = torch.ops.aten.clamp_min.default(add_254, 1e-06);  add_254 = None
        div_63 = torch.ops.aten.div.Tensor(add_253, clamp_min_157);  clamp_min_157 = None
        mul_444 = torch.ops.aten.mul.Tensor(add_248, slice_4166);  slice_4166 = None
        mul_445 = torch.ops.aten.mul.Tensor(mul_444, sub_124);  mul_444 = sub_124 = None
        mul_446 = torch.ops.aten.mul.Tensor(mul_445, 0.02);  mul_445 = None
        add_255 = torch.ops.aten.add.Tensor(clamp_max_30, mul_446);  clamp_max_30 = mul_446 = None
        clamp_min_158 = torch.ops.aten.clamp_min.default(add_255, -8.0)
        clamp_max_31 = torch.ops.aten.clamp_max.default(clamp_min_158, 8.0);  clamp_min_158 = None
        exp_63 = torch.ops.aten.exp.default(clamp_max_31)
        sub_127 = torch.ops.aten.sub.Tensor(1.0, div_63)
        mul_447 = torch.ops.aten.mul.Tensor(sub_127, add_253);  sub_127 = None
        clamp_min_159 = torch.ops.aten.clamp_min.default(mul_447, 1e-06);  mul_447 = None
        slice_4172 = torch.ops.aten.slice.Tensor(slice_scatter_811, 1, 31, 32)
        copy_279 = torch.ops.aten.copy.default(slice_4172, div_63);  slice_4172 = div_63 = None
        slice_scatter_838 = torch.ops.aten.slice_scatter.default(slice_scatter_811, copy_279, 1, 31, 32);  slice_scatter_811 = copy_279 = None
        slice_4186 = torch.ops.aten.slice.Tensor(slice_scatter_814, 1, 31, 32)
        copy_280 = torch.ops.aten.copy.default(slice_4186, div_62);  slice_4186 = None
        slice_scatter_841 = torch.ops.aten.slice_scatter.default(slice_scatter_814, copy_280, 1, 31, 32);  slice_scatter_814 = copy_280 = None
        slice_4200 = torch.ops.aten.slice.Tensor(slice_scatter_817, 1, 31, 32)
        copy_281 = torch.ops.aten.copy.default(slice_4200, sigmoid_31);  slice_4200 = None
        slice_scatter_844 = torch.ops.aten.slice_scatter.default(slice_scatter_817, copy_281, 1, 31, 32);  slice_scatter_817 = copy_281 = None
        slice_4214 = torch.ops.aten.slice.Tensor(slice_scatter_820, 1, 31, 32)
        copy_282 = torch.ops.aten.copy.default(slice_4214, clamp_min_155);  slice_4214 = None
        slice_scatter_847 = torch.ops.aten.slice_scatter.default(slice_scatter_820, copy_282, 1, 31, 32);  slice_scatter_820 = copy_282 = None
        slice_4228 = torch.ops.aten.slice.Tensor(slice_scatter_823, 1, 31, 32)
        copy_283 = torch.ops.aten.copy.default(slice_4228, exp_63);  slice_4228 = None
        slice_scatter_850 = torch.ops.aten.slice_scatter.default(slice_scatter_823, copy_283, 1, 31, 32);  slice_scatter_823 = copy_283 = None
        slice_4242 = torch.ops.aten.slice.Tensor(slice_scatter_826, 1, 31, 32)
        copy_284 = torch.ops.aten.copy.default(slice_4242, clamp_min_159);  slice_4242 = None
        slice_scatter_853 = torch.ops.aten.slice_scatter.default(slice_scatter_826, copy_284, 1, 31, 32);  slice_scatter_826 = copy_284 = None
        slice_4256 = torch.ops.aten.slice.Tensor(slice_scatter_829, 1, 31, 32)
        copy_285 = torch.ops.aten.copy.default(slice_4256, add_249);  slice_4256 = None
        slice_scatter_856 = torch.ops.aten.slice_scatter.default(slice_scatter_829, copy_285, 1, 31, 32);  slice_scatter_829 = copy_285 = None
        slice_4270 = torch.ops.aten.slice.Tensor(slice_scatter_832, 1, 31, 32)
        copy_286 = torch.ops.aten.copy.default(slice_4270, clamp_min_156);  slice_4270 = None
        slice_scatter_859 = torch.ops.aten.slice_scatter.default(slice_scatter_832, copy_286, 1, 31, 32);  slice_scatter_832 = copy_286 = None
        slice_4284 = torch.ops.aten.slice.Tensor(slice_scatter_835, 1, 31, 32)
        copy_287 = torch.ops.aten.copy.default(slice_4284, add_248);  slice_4284 = None
        slice_scatter_862 = torch.ops.aten.slice_scatter.default(slice_scatter_835, copy_287, 1, 31, 32);  slice_scatter_835 = copy_287 = None
        clamp_min_160 = torch.ops.aten.clamp_min.default(exp_63, 1e-06)
        slice_4295 = torch.ops.aten.slice.Tensor(primals_1, 1, 32, 33)
        slice_4298 = torch.ops.aten.slice.Tensor(primals_3, 1, 32, 33)
        slice_4301 = torch.ops.aten.slice.Tensor(primals_4, 1, 32, 33)
        div_64 = torch.ops.aten.div.Tensor(slice_4295, clamp_min_160);  slice_4295 = None
        mul_448 = torch.ops.aten.mul.Tensor(add_248, 0.95)
        mul_449 = torch.ops.aten.mul.Tensor(slice_4298, 0.05);  slice_4298 = None
        add_256 = torch.ops.aten.add.Tensor(mul_448, mul_449);  mul_448 = mul_449 = None
        mul_450 = torch.ops.aten.mul.Tensor(add_249, 0.95);  add_249 = None
        mul_451 = torch.ops.aten.mul.Tensor(div_64, 0.05)
        add_257 = torch.ops.aten.add.Tensor(mul_450, mul_451);  mul_450 = mul_451 = None
        sub_128 = torch.ops.aten.sub.Tensor(div_64, 1.0)
        mul_452 = torch.ops.aten.mul.Tensor(clamp_min_156, 0.95);  clamp_min_156 = None
        mul_453 = torch.ops.aten.mul.Tensor(sub_128, sub_128)
        mul_454 = torch.ops.aten.mul.Tensor(mul_453, 0.05);  mul_453 = None
        add_258 = torch.ops.aten.add.Tensor(mul_452, mul_454);  mul_452 = mul_454 = None
        clamp_min_161 = torch.ops.aten.clamp_min.default(add_258, 0.0)
        sub_129 = torch.ops.aten.sub.Tensor(add_257, 1.5)
        mul_455 = torch.ops.aten.mul.Tensor(sub_129, 4.0);  sub_129 = None
        sub_130 = torch.ops.aten.sub.Tensor(clamp_min_161, 0.1)
        mul_456 = torch.ops.aten.mul.Tensor(sub_130, 2.0);  sub_130 = None
        add_259 = torch.ops.aten.add.Tensor(mul_455, mul_456);  mul_455 = mul_456 = None
        sigmoid_32 = torch.ops.aten.sigmoid.default(add_259);  add_259 = None
        mul_457 = torch.ops.aten.mul.Tensor(sigmoid_32, 0.25)
        add_260 = torch.ops.aten.add.Tensor(mul_457, 0.01);  mul_457 = None
        add_261 = torch.ops.aten.add.Tensor(clamp_min_159, add_260);  clamp_min_159 = add_260 = None
        add_262 = torch.ops.aten.add.Tensor(add_261, clamp_min_160)
        clamp_min_162 = torch.ops.aten.clamp_min.default(add_262, 1e-06);  add_262 = None
        div_65 = torch.ops.aten.div.Tensor(add_261, clamp_min_162);  clamp_min_162 = None
        mul_458 = torch.ops.aten.mul.Tensor(add_256, slice_4301);  slice_4301 = None
        mul_459 = torch.ops.aten.mul.Tensor(mul_458, sub_128);  mul_458 = sub_128 = None
        mul_460 = torch.ops.aten.mul.Tensor(mul_459, 0.02);  mul_459 = None
        add_263 = torch.ops.aten.add.Tensor(clamp_max_31, mul_460);  clamp_max_31 = mul_460 = None
        clamp_min_163 = torch.ops.aten.clamp_min.default(add_263, -8.0)
        clamp_max_32 = torch.ops.aten.clamp_max.default(clamp_min_163, 8.0);  clamp_min_163 = None
        exp_65 = torch.ops.aten.exp.default(clamp_max_32)
        sub_131 = torch.ops.aten.sub.Tensor(1.0, div_65)
        mul_461 = torch.ops.aten.mul.Tensor(sub_131, add_261);  sub_131 = None
        clamp_min_164 = torch.ops.aten.clamp_min.default(mul_461, 1e-06);  mul_461 = None
        slice_4307 = torch.ops.aten.slice.Tensor(slice_scatter_838, 1, 32, 33)
        copy_288 = torch.ops.aten.copy.default(slice_4307, div_65);  slice_4307 = div_65 = None
        slice_scatter_865 = torch.ops.aten.slice_scatter.default(slice_scatter_838, copy_288, 1, 32, 33);  slice_scatter_838 = copy_288 = None
        slice_4321 = torch.ops.aten.slice.Tensor(slice_scatter_841, 1, 32, 33)
        copy_289 = torch.ops.aten.copy.default(slice_4321, div_64);  slice_4321 = None
        slice_scatter_868 = torch.ops.aten.slice_scatter.default(slice_scatter_841, copy_289, 1, 32, 33);  slice_scatter_841 = copy_289 = None
        slice_4335 = torch.ops.aten.slice.Tensor(slice_scatter_844, 1, 32, 33)
        copy_290 = torch.ops.aten.copy.default(slice_4335, sigmoid_32);  slice_4335 = None
        slice_scatter_871 = torch.ops.aten.slice_scatter.default(slice_scatter_844, copy_290, 1, 32, 33);  slice_scatter_844 = copy_290 = None
        slice_4349 = torch.ops.aten.slice.Tensor(slice_scatter_847, 1, 32, 33)
        copy_291 = torch.ops.aten.copy.default(slice_4349, clamp_min_160);  slice_4349 = None
        slice_scatter_874 = torch.ops.aten.slice_scatter.default(slice_scatter_847, copy_291, 1, 32, 33);  slice_scatter_847 = copy_291 = None
        slice_4363 = torch.ops.aten.slice.Tensor(slice_scatter_850, 1, 32, 33)
        copy_292 = torch.ops.aten.copy.default(slice_4363, exp_65);  slice_4363 = None
        slice_scatter_877 = torch.ops.aten.slice_scatter.default(slice_scatter_850, copy_292, 1, 32, 33);  slice_scatter_850 = copy_292 = None
        slice_4377 = torch.ops.aten.slice.Tensor(slice_scatter_853, 1, 32, 33)
        copy_293 = torch.ops.aten.copy.default(slice_4377, clamp_min_164);  slice_4377 = None
        slice_scatter_880 = torch.ops.aten.slice_scatter.default(slice_scatter_853, copy_293, 1, 32, 33);  slice_scatter_853 = copy_293 = None
        slice_4391 = torch.ops.aten.slice.Tensor(slice_scatter_856, 1, 32, 33)
        copy_294 = torch.ops.aten.copy.default(slice_4391, add_257);  slice_4391 = None
        slice_scatter_883 = torch.ops.aten.slice_scatter.default(slice_scatter_856, copy_294, 1, 32, 33);  slice_scatter_856 = copy_294 = None
        slice_4405 = torch.ops.aten.slice.Tensor(slice_scatter_859, 1, 32, 33)
        copy_295 = torch.ops.aten.copy.default(slice_4405, clamp_min_161);  slice_4405 = None
        slice_scatter_886 = torch.ops.aten.slice_scatter.default(slice_scatter_859, copy_295, 1, 32, 33);  slice_scatter_859 = copy_295 = None
        slice_4419 = torch.ops.aten.slice.Tensor(slice_scatter_862, 1, 32, 33)
        copy_296 = torch.ops.aten.copy.default(slice_4419, add_256);  slice_4419 = None
        slice_scatter_889 = torch.ops.aten.slice_scatter.default(slice_scatter_862, copy_296, 1, 32, 33);  slice_scatter_862 = copy_296 = None
        clamp_min_165 = torch.ops.aten.clamp_min.default(exp_65, 1e-06)
        slice_4430 = torch.ops.aten.slice.Tensor(primals_1, 1, 33, 34)
        slice_4433 = torch.ops.aten.slice.Tensor(primals_3, 1, 33, 34)
        slice_4436 = torch.ops.aten.slice.Tensor(primals_4, 1, 33, 34)
        div_66 = torch.ops.aten.div.Tensor(slice_4430, clamp_min_165);  slice_4430 = None
        mul_462 = torch.ops.aten.mul.Tensor(add_256, 0.95)
        mul_463 = torch.ops.aten.mul.Tensor(slice_4433, 0.05);  slice_4433 = None
        add_264 = torch.ops.aten.add.Tensor(mul_462, mul_463);  mul_462 = mul_463 = None
        mul_464 = torch.ops.aten.mul.Tensor(add_257, 0.95);  add_257 = None
        mul_465 = torch.ops.aten.mul.Tensor(div_66, 0.05)
        add_265 = torch.ops.aten.add.Tensor(mul_464, mul_465);  mul_464 = mul_465 = None
        sub_132 = torch.ops.aten.sub.Tensor(div_66, 1.0)
        mul_466 = torch.ops.aten.mul.Tensor(clamp_min_161, 0.95);  clamp_min_161 = None
        mul_467 = torch.ops.aten.mul.Tensor(sub_132, sub_132)
        mul_468 = torch.ops.aten.mul.Tensor(mul_467, 0.05);  mul_467 = None
        add_266 = torch.ops.aten.add.Tensor(mul_466, mul_468);  mul_466 = mul_468 = None
        clamp_min_166 = torch.ops.aten.clamp_min.default(add_266, 0.0)
        sub_133 = torch.ops.aten.sub.Tensor(add_265, 1.5)
        mul_469 = torch.ops.aten.mul.Tensor(sub_133, 4.0);  sub_133 = None
        sub_134 = torch.ops.aten.sub.Tensor(clamp_min_166, 0.1)
        mul_470 = torch.ops.aten.mul.Tensor(sub_134, 2.0);  sub_134 = None
        add_267 = torch.ops.aten.add.Tensor(mul_469, mul_470);  mul_469 = mul_470 = None
        sigmoid_33 = torch.ops.aten.sigmoid.default(add_267);  add_267 = None
        mul_471 = torch.ops.aten.mul.Tensor(sigmoid_33, 0.25)
        add_268 = torch.ops.aten.add.Tensor(mul_471, 0.01);  mul_471 = None
        add_269 = torch.ops.aten.add.Tensor(clamp_min_164, add_268);  clamp_min_164 = add_268 = None
        add_270 = torch.ops.aten.add.Tensor(add_269, clamp_min_165)
        clamp_min_167 = torch.ops.aten.clamp_min.default(add_270, 1e-06);  add_270 = None
        div_67 = torch.ops.aten.div.Tensor(add_269, clamp_min_167);  clamp_min_167 = None
        mul_472 = torch.ops.aten.mul.Tensor(add_264, slice_4436);  slice_4436 = None
        mul_473 = torch.ops.aten.mul.Tensor(mul_472, sub_132);  mul_472 = sub_132 = None
        mul_474 = torch.ops.aten.mul.Tensor(mul_473, 0.02);  mul_473 = None
        add_271 = torch.ops.aten.add.Tensor(clamp_max_32, mul_474);  clamp_max_32 = mul_474 = None
        clamp_min_168 = torch.ops.aten.clamp_min.default(add_271, -8.0)
        clamp_max_33 = torch.ops.aten.clamp_max.default(clamp_min_168, 8.0);  clamp_min_168 = None
        exp_67 = torch.ops.aten.exp.default(clamp_max_33)
        sub_135 = torch.ops.aten.sub.Tensor(1.0, div_67)
        mul_475 = torch.ops.aten.mul.Tensor(sub_135, add_269);  sub_135 = None
        clamp_min_169 = torch.ops.aten.clamp_min.default(mul_475, 1e-06);  mul_475 = None
        slice_4442 = torch.ops.aten.slice.Tensor(slice_scatter_865, 1, 33, 34)
        copy_297 = torch.ops.aten.copy.default(slice_4442, div_67);  slice_4442 = div_67 = None
        slice_scatter_892 = torch.ops.aten.slice_scatter.default(slice_scatter_865, copy_297, 1, 33, 34);  slice_scatter_865 = copy_297 = None
        slice_4456 = torch.ops.aten.slice.Tensor(slice_scatter_868, 1, 33, 34)
        copy_298 = torch.ops.aten.copy.default(slice_4456, div_66);  slice_4456 = None
        slice_scatter_895 = torch.ops.aten.slice_scatter.default(slice_scatter_868, copy_298, 1, 33, 34);  slice_scatter_868 = copy_298 = None
        slice_4470 = torch.ops.aten.slice.Tensor(slice_scatter_871, 1, 33, 34)
        copy_299 = torch.ops.aten.copy.default(slice_4470, sigmoid_33);  slice_4470 = None
        slice_scatter_898 = torch.ops.aten.slice_scatter.default(slice_scatter_871, copy_299, 1, 33, 34);  slice_scatter_871 = copy_299 = None
        slice_4484 = torch.ops.aten.slice.Tensor(slice_scatter_874, 1, 33, 34)
        copy_300 = torch.ops.aten.copy.default(slice_4484, clamp_min_165);  slice_4484 = None
        slice_scatter_901 = torch.ops.aten.slice_scatter.default(slice_scatter_874, copy_300, 1, 33, 34);  slice_scatter_874 = copy_300 = None
        slice_4498 = torch.ops.aten.slice.Tensor(slice_scatter_877, 1, 33, 34)
        copy_301 = torch.ops.aten.copy.default(slice_4498, exp_67);  slice_4498 = None
        slice_scatter_904 = torch.ops.aten.slice_scatter.default(slice_scatter_877, copy_301, 1, 33, 34);  slice_scatter_877 = copy_301 = None
        slice_4512 = torch.ops.aten.slice.Tensor(slice_scatter_880, 1, 33, 34)
        copy_302 = torch.ops.aten.copy.default(slice_4512, clamp_min_169);  slice_4512 = None
        slice_scatter_907 = torch.ops.aten.slice_scatter.default(slice_scatter_880, copy_302, 1, 33, 34);  slice_scatter_880 = copy_302 = None
        slice_4526 = torch.ops.aten.slice.Tensor(slice_scatter_883, 1, 33, 34)
        copy_303 = torch.ops.aten.copy.default(slice_4526, add_265);  slice_4526 = None
        slice_scatter_910 = torch.ops.aten.slice_scatter.default(slice_scatter_883, copy_303, 1, 33, 34);  slice_scatter_883 = copy_303 = None
        slice_4540 = torch.ops.aten.slice.Tensor(slice_scatter_886, 1, 33, 34)
        copy_304 = torch.ops.aten.copy.default(slice_4540, clamp_min_166);  slice_4540 = None
        slice_scatter_913 = torch.ops.aten.slice_scatter.default(slice_scatter_886, copy_304, 1, 33, 34);  slice_scatter_886 = copy_304 = None
        slice_4554 = torch.ops.aten.slice.Tensor(slice_scatter_889, 1, 33, 34)
        copy_305 = torch.ops.aten.copy.default(slice_4554, add_264);  slice_4554 = None
        slice_scatter_916 = torch.ops.aten.slice_scatter.default(slice_scatter_889, copy_305, 1, 33, 34);  slice_scatter_889 = copy_305 = None
        clamp_min_170 = torch.ops.aten.clamp_min.default(exp_67, 1e-06)
        slice_4565 = torch.ops.aten.slice.Tensor(primals_1, 1, 34, 35)
        slice_4568 = torch.ops.aten.slice.Tensor(primals_3, 1, 34, 35)
        slice_4571 = torch.ops.aten.slice.Tensor(primals_4, 1, 34, 35)
        div_68 = torch.ops.aten.div.Tensor(slice_4565, clamp_min_170);  slice_4565 = None
        mul_476 = torch.ops.aten.mul.Tensor(add_264, 0.95)
        mul_477 = torch.ops.aten.mul.Tensor(slice_4568, 0.05);  slice_4568 = None
        add_272 = torch.ops.aten.add.Tensor(mul_476, mul_477);  mul_476 = mul_477 = None
        mul_478 = torch.ops.aten.mul.Tensor(add_265, 0.95);  add_265 = None
        mul_479 = torch.ops.aten.mul.Tensor(div_68, 0.05)
        add_273 = torch.ops.aten.add.Tensor(mul_478, mul_479);  mul_478 = mul_479 = None
        sub_136 = torch.ops.aten.sub.Tensor(div_68, 1.0)
        mul_480 = torch.ops.aten.mul.Tensor(clamp_min_166, 0.95);  clamp_min_166 = None
        mul_481 = torch.ops.aten.mul.Tensor(sub_136, sub_136)
        mul_482 = torch.ops.aten.mul.Tensor(mul_481, 0.05);  mul_481 = None
        add_274 = torch.ops.aten.add.Tensor(mul_480, mul_482);  mul_480 = mul_482 = None
        clamp_min_171 = torch.ops.aten.clamp_min.default(add_274, 0.0)
        sub_137 = torch.ops.aten.sub.Tensor(add_273, 1.5)
        mul_483 = torch.ops.aten.mul.Tensor(sub_137, 4.0);  sub_137 = None
        sub_138 = torch.ops.aten.sub.Tensor(clamp_min_171, 0.1)
        mul_484 = torch.ops.aten.mul.Tensor(sub_138, 2.0);  sub_138 = None
        add_275 = torch.ops.aten.add.Tensor(mul_483, mul_484);  mul_483 = mul_484 = None
        sigmoid_34 = torch.ops.aten.sigmoid.default(add_275);  add_275 = None
        mul_485 = torch.ops.aten.mul.Tensor(sigmoid_34, 0.25)
        add_276 = torch.ops.aten.add.Tensor(mul_485, 0.01);  mul_485 = None
        add_277 = torch.ops.aten.add.Tensor(clamp_min_169, add_276);  clamp_min_169 = add_276 = None
        add_278 = torch.ops.aten.add.Tensor(add_277, clamp_min_170)
        clamp_min_172 = torch.ops.aten.clamp_min.default(add_278, 1e-06);  add_278 = None
        div_69 = torch.ops.aten.div.Tensor(add_277, clamp_min_172);  clamp_min_172 = None
        mul_486 = torch.ops.aten.mul.Tensor(add_272, slice_4571);  slice_4571 = None
        mul_487 = torch.ops.aten.mul.Tensor(mul_486, sub_136);  mul_486 = sub_136 = None
        mul_488 = torch.ops.aten.mul.Tensor(mul_487, 0.02);  mul_487 = None
        add_279 = torch.ops.aten.add.Tensor(clamp_max_33, mul_488);  clamp_max_33 = mul_488 = None
        clamp_min_173 = torch.ops.aten.clamp_min.default(add_279, -8.0)
        clamp_max_34 = torch.ops.aten.clamp_max.default(clamp_min_173, 8.0);  clamp_min_173 = None
        exp_69 = torch.ops.aten.exp.default(clamp_max_34)
        sub_139 = torch.ops.aten.sub.Tensor(1.0, div_69)
        mul_489 = torch.ops.aten.mul.Tensor(sub_139, add_277);  sub_139 = None
        clamp_min_174 = torch.ops.aten.clamp_min.default(mul_489, 1e-06);  mul_489 = None
        slice_4577 = torch.ops.aten.slice.Tensor(slice_scatter_892, 1, 34, 35)
        copy_306 = torch.ops.aten.copy.default(slice_4577, div_69);  slice_4577 = div_69 = None
        slice_scatter_919 = torch.ops.aten.slice_scatter.default(slice_scatter_892, copy_306, 1, 34, 35);  slice_scatter_892 = copy_306 = None
        slice_4591 = torch.ops.aten.slice.Tensor(slice_scatter_895, 1, 34, 35)
        copy_307 = torch.ops.aten.copy.default(slice_4591, div_68);  slice_4591 = None
        slice_scatter_922 = torch.ops.aten.slice_scatter.default(slice_scatter_895, copy_307, 1, 34, 35);  slice_scatter_895 = copy_307 = None
        slice_4605 = torch.ops.aten.slice.Tensor(slice_scatter_898, 1, 34, 35)
        copy_308 = torch.ops.aten.copy.default(slice_4605, sigmoid_34);  slice_4605 = None
        slice_scatter_925 = torch.ops.aten.slice_scatter.default(slice_scatter_898, copy_308, 1, 34, 35);  slice_scatter_898 = copy_308 = None
        slice_4619 = torch.ops.aten.slice.Tensor(slice_scatter_901, 1, 34, 35)
        copy_309 = torch.ops.aten.copy.default(slice_4619, clamp_min_170);  slice_4619 = None
        slice_scatter_928 = torch.ops.aten.slice_scatter.default(slice_scatter_901, copy_309, 1, 34, 35);  slice_scatter_901 = copy_309 = None
        slice_4633 = torch.ops.aten.slice.Tensor(slice_scatter_904, 1, 34, 35)
        copy_310 = torch.ops.aten.copy.default(slice_4633, exp_69);  slice_4633 = None
        slice_scatter_931 = torch.ops.aten.slice_scatter.default(slice_scatter_904, copy_310, 1, 34, 35);  slice_scatter_904 = copy_310 = None
        slice_4647 = torch.ops.aten.slice.Tensor(slice_scatter_907, 1, 34, 35)
        copy_311 = torch.ops.aten.copy.default(slice_4647, clamp_min_174);  slice_4647 = None
        slice_scatter_934 = torch.ops.aten.slice_scatter.default(slice_scatter_907, copy_311, 1, 34, 35);  slice_scatter_907 = copy_311 = None
        slice_4661 = torch.ops.aten.slice.Tensor(slice_scatter_910, 1, 34, 35)
        copy_312 = torch.ops.aten.copy.default(slice_4661, add_273);  slice_4661 = None
        slice_scatter_937 = torch.ops.aten.slice_scatter.default(slice_scatter_910, copy_312, 1, 34, 35);  slice_scatter_910 = copy_312 = None
        slice_4675 = torch.ops.aten.slice.Tensor(slice_scatter_913, 1, 34, 35)
        copy_313 = torch.ops.aten.copy.default(slice_4675, clamp_min_171);  slice_4675 = None
        slice_scatter_940 = torch.ops.aten.slice_scatter.default(slice_scatter_913, copy_313, 1, 34, 35);  slice_scatter_913 = copy_313 = None
        slice_4689 = torch.ops.aten.slice.Tensor(slice_scatter_916, 1, 34, 35)
        copy_314 = torch.ops.aten.copy.default(slice_4689, add_272);  slice_4689 = None
        slice_scatter_943 = torch.ops.aten.slice_scatter.default(slice_scatter_916, copy_314, 1, 34, 35);  slice_scatter_916 = copy_314 = None
        clamp_min_175 = torch.ops.aten.clamp_min.default(exp_69, 1e-06)
        slice_4700 = torch.ops.aten.slice.Tensor(primals_1, 1, 35, 36)
        slice_4703 = torch.ops.aten.slice.Tensor(primals_3, 1, 35, 36)
        slice_4706 = torch.ops.aten.slice.Tensor(primals_4, 1, 35, 36)
        div_70 = torch.ops.aten.div.Tensor(slice_4700, clamp_min_175);  slice_4700 = None
        mul_490 = torch.ops.aten.mul.Tensor(add_272, 0.95)
        mul_491 = torch.ops.aten.mul.Tensor(slice_4703, 0.05);  slice_4703 = None
        add_280 = torch.ops.aten.add.Tensor(mul_490, mul_491);  mul_490 = mul_491 = None
        mul_492 = torch.ops.aten.mul.Tensor(add_273, 0.95);  add_273 = None
        mul_493 = torch.ops.aten.mul.Tensor(div_70, 0.05)
        add_281 = torch.ops.aten.add.Tensor(mul_492, mul_493);  mul_492 = mul_493 = None
        sub_140 = torch.ops.aten.sub.Tensor(div_70, 1.0)
        mul_494 = torch.ops.aten.mul.Tensor(clamp_min_171, 0.95);  clamp_min_171 = None
        mul_495 = torch.ops.aten.mul.Tensor(sub_140, sub_140)
        mul_496 = torch.ops.aten.mul.Tensor(mul_495, 0.05);  mul_495 = None
        add_282 = torch.ops.aten.add.Tensor(mul_494, mul_496);  mul_494 = mul_496 = None
        clamp_min_176 = torch.ops.aten.clamp_min.default(add_282, 0.0)
        sub_141 = torch.ops.aten.sub.Tensor(add_281, 1.5)
        mul_497 = torch.ops.aten.mul.Tensor(sub_141, 4.0);  sub_141 = None
        sub_142 = torch.ops.aten.sub.Tensor(clamp_min_176, 0.1)
        mul_498 = torch.ops.aten.mul.Tensor(sub_142, 2.0);  sub_142 = None
        add_283 = torch.ops.aten.add.Tensor(mul_497, mul_498);  mul_497 = mul_498 = None
        sigmoid_35 = torch.ops.aten.sigmoid.default(add_283);  add_283 = None
        mul_499 = torch.ops.aten.mul.Tensor(sigmoid_35, 0.25)
        add_284 = torch.ops.aten.add.Tensor(mul_499, 0.01);  mul_499 = None
        add_285 = torch.ops.aten.add.Tensor(clamp_min_174, add_284);  clamp_min_174 = add_284 = None
        add_286 = torch.ops.aten.add.Tensor(add_285, clamp_min_175)
        clamp_min_177 = torch.ops.aten.clamp_min.default(add_286, 1e-06);  add_286 = None
        div_71 = torch.ops.aten.div.Tensor(add_285, clamp_min_177);  clamp_min_177 = None
        mul_500 = torch.ops.aten.mul.Tensor(add_280, slice_4706);  slice_4706 = None
        mul_501 = torch.ops.aten.mul.Tensor(mul_500, sub_140);  mul_500 = sub_140 = None
        mul_502 = torch.ops.aten.mul.Tensor(mul_501, 0.02);  mul_501 = None
        add_287 = torch.ops.aten.add.Tensor(clamp_max_34, mul_502);  clamp_max_34 = mul_502 = None
        clamp_min_178 = torch.ops.aten.clamp_min.default(add_287, -8.0)
        clamp_max_35 = torch.ops.aten.clamp_max.default(clamp_min_178, 8.0);  clamp_min_178 = None
        exp_71 = torch.ops.aten.exp.default(clamp_max_35)
        sub_143 = torch.ops.aten.sub.Tensor(1.0, div_71)
        mul_503 = torch.ops.aten.mul.Tensor(sub_143, add_285);  sub_143 = None
        clamp_min_179 = torch.ops.aten.clamp_min.default(mul_503, 1e-06);  mul_503 = None
        slice_4712 = torch.ops.aten.slice.Tensor(slice_scatter_919, 1, 35, 36)
        copy_315 = torch.ops.aten.copy.default(slice_4712, div_71);  slice_4712 = div_71 = None
        slice_scatter_946 = torch.ops.aten.slice_scatter.default(slice_scatter_919, copy_315, 1, 35, 36);  slice_scatter_919 = copy_315 = None
        slice_4726 = torch.ops.aten.slice.Tensor(slice_scatter_922, 1, 35, 36)
        copy_316 = torch.ops.aten.copy.default(slice_4726, div_70);  slice_4726 = None
        slice_scatter_949 = torch.ops.aten.slice_scatter.default(slice_scatter_922, copy_316, 1, 35, 36);  slice_scatter_922 = copy_316 = None
        slice_4740 = torch.ops.aten.slice.Tensor(slice_scatter_925, 1, 35, 36)
        copy_317 = torch.ops.aten.copy.default(slice_4740, sigmoid_35);  slice_4740 = None
        slice_scatter_952 = torch.ops.aten.slice_scatter.default(slice_scatter_925, copy_317, 1, 35, 36);  slice_scatter_925 = copy_317 = None
        slice_4754 = torch.ops.aten.slice.Tensor(slice_scatter_928, 1, 35, 36)
        copy_318 = torch.ops.aten.copy.default(slice_4754, clamp_min_175);  slice_4754 = None
        slice_scatter_955 = torch.ops.aten.slice_scatter.default(slice_scatter_928, copy_318, 1, 35, 36);  slice_scatter_928 = copy_318 = None
        slice_4768 = torch.ops.aten.slice.Tensor(slice_scatter_931, 1, 35, 36)
        copy_319 = torch.ops.aten.copy.default(slice_4768, exp_71);  slice_4768 = None
        slice_scatter_958 = torch.ops.aten.slice_scatter.default(slice_scatter_931, copy_319, 1, 35, 36);  slice_scatter_931 = copy_319 = None
        slice_4782 = torch.ops.aten.slice.Tensor(slice_scatter_934, 1, 35, 36)
        copy_320 = torch.ops.aten.copy.default(slice_4782, clamp_min_179);  slice_4782 = None
        slice_scatter_961 = torch.ops.aten.slice_scatter.default(slice_scatter_934, copy_320, 1, 35, 36);  slice_scatter_934 = copy_320 = None
        slice_4796 = torch.ops.aten.slice.Tensor(slice_scatter_937, 1, 35, 36)
        copy_321 = torch.ops.aten.copy.default(slice_4796, add_281);  slice_4796 = None
        slice_scatter_964 = torch.ops.aten.slice_scatter.default(slice_scatter_937, copy_321, 1, 35, 36);  slice_scatter_937 = copy_321 = None
        slice_4810 = torch.ops.aten.slice.Tensor(slice_scatter_940, 1, 35, 36)
        copy_322 = torch.ops.aten.copy.default(slice_4810, clamp_min_176);  slice_4810 = None
        slice_scatter_967 = torch.ops.aten.slice_scatter.default(slice_scatter_940, copy_322, 1, 35, 36);  slice_scatter_940 = copy_322 = None
        slice_4824 = torch.ops.aten.slice.Tensor(slice_scatter_943, 1, 35, 36)
        copy_323 = torch.ops.aten.copy.default(slice_4824, add_280);  slice_4824 = None
        slice_scatter_970 = torch.ops.aten.slice_scatter.default(slice_scatter_943, copy_323, 1, 35, 36);  slice_scatter_943 = copy_323 = None
        clamp_min_180 = torch.ops.aten.clamp_min.default(exp_71, 1e-06)
        slice_4835 = torch.ops.aten.slice.Tensor(primals_1, 1, 36, 37)
        slice_4838 = torch.ops.aten.slice.Tensor(primals_3, 1, 36, 37)
        slice_4841 = torch.ops.aten.slice.Tensor(primals_4, 1, 36, 37)
        div_72 = torch.ops.aten.div.Tensor(slice_4835, clamp_min_180);  slice_4835 = None
        mul_504 = torch.ops.aten.mul.Tensor(add_280, 0.95)
        mul_505 = torch.ops.aten.mul.Tensor(slice_4838, 0.05);  slice_4838 = None
        add_288 = torch.ops.aten.add.Tensor(mul_504, mul_505);  mul_504 = mul_505 = None
        mul_506 = torch.ops.aten.mul.Tensor(add_281, 0.95);  add_281 = None
        mul_507 = torch.ops.aten.mul.Tensor(div_72, 0.05)
        add_289 = torch.ops.aten.add.Tensor(mul_506, mul_507);  mul_506 = mul_507 = None
        sub_144 = torch.ops.aten.sub.Tensor(div_72, 1.0)
        mul_508 = torch.ops.aten.mul.Tensor(clamp_min_176, 0.95);  clamp_min_176 = None
        mul_509 = torch.ops.aten.mul.Tensor(sub_144, sub_144)
        mul_510 = torch.ops.aten.mul.Tensor(mul_509, 0.05);  mul_509 = None
        add_290 = torch.ops.aten.add.Tensor(mul_508, mul_510);  mul_508 = mul_510 = None
        clamp_min_181 = torch.ops.aten.clamp_min.default(add_290, 0.0)
        sub_145 = torch.ops.aten.sub.Tensor(add_289, 1.5)
        mul_511 = torch.ops.aten.mul.Tensor(sub_145, 4.0);  sub_145 = None
        sub_146 = torch.ops.aten.sub.Tensor(clamp_min_181, 0.1)
        mul_512 = torch.ops.aten.mul.Tensor(sub_146, 2.0);  sub_146 = None
        add_291 = torch.ops.aten.add.Tensor(mul_511, mul_512);  mul_511 = mul_512 = None
        sigmoid_36 = torch.ops.aten.sigmoid.default(add_291);  add_291 = None
        mul_513 = torch.ops.aten.mul.Tensor(sigmoid_36, 0.25)
        add_292 = torch.ops.aten.add.Tensor(mul_513, 0.01);  mul_513 = None
        add_293 = torch.ops.aten.add.Tensor(clamp_min_179, add_292);  clamp_min_179 = add_292 = None
        add_294 = torch.ops.aten.add.Tensor(add_293, clamp_min_180)
        clamp_min_182 = torch.ops.aten.clamp_min.default(add_294, 1e-06);  add_294 = None
        div_73 = torch.ops.aten.div.Tensor(add_293, clamp_min_182);  clamp_min_182 = None
        mul_514 = torch.ops.aten.mul.Tensor(add_288, slice_4841);  slice_4841 = None
        mul_515 = torch.ops.aten.mul.Tensor(mul_514, sub_144);  mul_514 = sub_144 = None
        mul_516 = torch.ops.aten.mul.Tensor(mul_515, 0.02);  mul_515 = None
        add_295 = torch.ops.aten.add.Tensor(clamp_max_35, mul_516);  clamp_max_35 = mul_516 = None
        clamp_min_183 = torch.ops.aten.clamp_min.default(add_295, -8.0)
        clamp_max_36 = torch.ops.aten.clamp_max.default(clamp_min_183, 8.0);  clamp_min_183 = None
        exp_73 = torch.ops.aten.exp.default(clamp_max_36)
        sub_147 = torch.ops.aten.sub.Tensor(1.0, div_73)
        mul_517 = torch.ops.aten.mul.Tensor(sub_147, add_293);  sub_147 = None
        clamp_min_184 = torch.ops.aten.clamp_min.default(mul_517, 1e-06);  mul_517 = None
        slice_4847 = torch.ops.aten.slice.Tensor(slice_scatter_946, 1, 36, 37)
        copy_324 = torch.ops.aten.copy.default(slice_4847, div_73);  slice_4847 = div_73 = None
        slice_scatter_973 = torch.ops.aten.slice_scatter.default(slice_scatter_946, copy_324, 1, 36, 37);  slice_scatter_946 = copy_324 = None
        slice_4861 = torch.ops.aten.slice.Tensor(slice_scatter_949, 1, 36, 37)
        copy_325 = torch.ops.aten.copy.default(slice_4861, div_72);  slice_4861 = None
        slice_scatter_976 = torch.ops.aten.slice_scatter.default(slice_scatter_949, copy_325, 1, 36, 37);  slice_scatter_949 = copy_325 = None
        slice_4875 = torch.ops.aten.slice.Tensor(slice_scatter_952, 1, 36, 37)
        copy_326 = torch.ops.aten.copy.default(slice_4875, sigmoid_36);  slice_4875 = None
        slice_scatter_979 = torch.ops.aten.slice_scatter.default(slice_scatter_952, copy_326, 1, 36, 37);  slice_scatter_952 = copy_326 = None
        slice_4889 = torch.ops.aten.slice.Tensor(slice_scatter_955, 1, 36, 37)
        copy_327 = torch.ops.aten.copy.default(slice_4889, clamp_min_180);  slice_4889 = None
        slice_scatter_982 = torch.ops.aten.slice_scatter.default(slice_scatter_955, copy_327, 1, 36, 37);  slice_scatter_955 = copy_327 = None
        slice_4903 = torch.ops.aten.slice.Tensor(slice_scatter_958, 1, 36, 37)
        copy_328 = torch.ops.aten.copy.default(slice_4903, exp_73);  slice_4903 = None
        slice_scatter_985 = torch.ops.aten.slice_scatter.default(slice_scatter_958, copy_328, 1, 36, 37);  slice_scatter_958 = copy_328 = None
        slice_4917 = torch.ops.aten.slice.Tensor(slice_scatter_961, 1, 36, 37)
        copy_329 = torch.ops.aten.copy.default(slice_4917, clamp_min_184);  slice_4917 = None
        slice_scatter_988 = torch.ops.aten.slice_scatter.default(slice_scatter_961, copy_329, 1, 36, 37);  slice_scatter_961 = copy_329 = None
        slice_4931 = torch.ops.aten.slice.Tensor(slice_scatter_964, 1, 36, 37)
        copy_330 = torch.ops.aten.copy.default(slice_4931, add_289);  slice_4931 = None
        slice_scatter_991 = torch.ops.aten.slice_scatter.default(slice_scatter_964, copy_330, 1, 36, 37);  slice_scatter_964 = copy_330 = None
        slice_4945 = torch.ops.aten.slice.Tensor(slice_scatter_967, 1, 36, 37)
        copy_331 = torch.ops.aten.copy.default(slice_4945, clamp_min_181);  slice_4945 = None
        slice_scatter_994 = torch.ops.aten.slice_scatter.default(slice_scatter_967, copy_331, 1, 36, 37);  slice_scatter_967 = copy_331 = None
        slice_4959 = torch.ops.aten.slice.Tensor(slice_scatter_970, 1, 36, 37)
        copy_332 = torch.ops.aten.copy.default(slice_4959, add_288);  slice_4959 = None
        slice_scatter_997 = torch.ops.aten.slice_scatter.default(slice_scatter_970, copy_332, 1, 36, 37);  slice_scatter_970 = copy_332 = None
        clamp_min_185 = torch.ops.aten.clamp_min.default(exp_73, 1e-06)
        slice_4970 = torch.ops.aten.slice.Tensor(primals_1, 1, 37, 38)
        slice_4973 = torch.ops.aten.slice.Tensor(primals_3, 1, 37, 38)
        slice_4976 = torch.ops.aten.slice.Tensor(primals_4, 1, 37, 38)
        div_74 = torch.ops.aten.div.Tensor(slice_4970, clamp_min_185);  slice_4970 = None
        mul_518 = torch.ops.aten.mul.Tensor(add_288, 0.95)
        mul_519 = torch.ops.aten.mul.Tensor(slice_4973, 0.05);  slice_4973 = None
        add_296 = torch.ops.aten.add.Tensor(mul_518, mul_519);  mul_518 = mul_519 = None
        mul_520 = torch.ops.aten.mul.Tensor(add_289, 0.95);  add_289 = None
        mul_521 = torch.ops.aten.mul.Tensor(div_74, 0.05)
        add_297 = torch.ops.aten.add.Tensor(mul_520, mul_521);  mul_520 = mul_521 = None
        sub_148 = torch.ops.aten.sub.Tensor(div_74, 1.0)
        mul_522 = torch.ops.aten.mul.Tensor(clamp_min_181, 0.95);  clamp_min_181 = None
        mul_523 = torch.ops.aten.mul.Tensor(sub_148, sub_148)
        mul_524 = torch.ops.aten.mul.Tensor(mul_523, 0.05);  mul_523 = None
        add_298 = torch.ops.aten.add.Tensor(mul_522, mul_524);  mul_522 = mul_524 = None
        clamp_min_186 = torch.ops.aten.clamp_min.default(add_298, 0.0)
        sub_149 = torch.ops.aten.sub.Tensor(add_297, 1.5)
        mul_525 = torch.ops.aten.mul.Tensor(sub_149, 4.0);  sub_149 = None
        sub_150 = torch.ops.aten.sub.Tensor(clamp_min_186, 0.1)
        mul_526 = torch.ops.aten.mul.Tensor(sub_150, 2.0);  sub_150 = None
        add_299 = torch.ops.aten.add.Tensor(mul_525, mul_526);  mul_525 = mul_526 = None
        sigmoid_37 = torch.ops.aten.sigmoid.default(add_299);  add_299 = None
        mul_527 = torch.ops.aten.mul.Tensor(sigmoid_37, 0.25)
        add_300 = torch.ops.aten.add.Tensor(mul_527, 0.01);  mul_527 = None
        add_301 = torch.ops.aten.add.Tensor(clamp_min_184, add_300);  clamp_min_184 = add_300 = None
        add_302 = torch.ops.aten.add.Tensor(add_301, clamp_min_185)
        clamp_min_187 = torch.ops.aten.clamp_min.default(add_302, 1e-06);  add_302 = None
        div_75 = torch.ops.aten.div.Tensor(add_301, clamp_min_187);  clamp_min_187 = None
        mul_528 = torch.ops.aten.mul.Tensor(add_296, slice_4976);  slice_4976 = None
        mul_529 = torch.ops.aten.mul.Tensor(mul_528, sub_148);  mul_528 = sub_148 = None
        mul_530 = torch.ops.aten.mul.Tensor(mul_529, 0.02);  mul_529 = None
        add_303 = torch.ops.aten.add.Tensor(clamp_max_36, mul_530);  clamp_max_36 = mul_530 = None
        clamp_min_188 = torch.ops.aten.clamp_min.default(add_303, -8.0)
        clamp_max_37 = torch.ops.aten.clamp_max.default(clamp_min_188, 8.0);  clamp_min_188 = None
        exp_75 = torch.ops.aten.exp.default(clamp_max_37)
        sub_151 = torch.ops.aten.sub.Tensor(1.0, div_75)
        mul_531 = torch.ops.aten.mul.Tensor(sub_151, add_301);  sub_151 = None
        clamp_min_189 = torch.ops.aten.clamp_min.default(mul_531, 1e-06);  mul_531 = None
        slice_4982 = torch.ops.aten.slice.Tensor(slice_scatter_973, 1, 37, 38)
        copy_333 = torch.ops.aten.copy.default(slice_4982, div_75);  slice_4982 = div_75 = None
        slice_scatter_1000 = torch.ops.aten.slice_scatter.default(slice_scatter_973, copy_333, 1, 37, 38);  slice_scatter_973 = copy_333 = None
        slice_4996 = torch.ops.aten.slice.Tensor(slice_scatter_976, 1, 37, 38)
        copy_334 = torch.ops.aten.copy.default(slice_4996, div_74);  slice_4996 = None
        slice_scatter_1003 = torch.ops.aten.slice_scatter.default(slice_scatter_976, copy_334, 1, 37, 38);  slice_scatter_976 = copy_334 = None
        slice_5010 = torch.ops.aten.slice.Tensor(slice_scatter_979, 1, 37, 38)
        copy_335 = torch.ops.aten.copy.default(slice_5010, sigmoid_37);  slice_5010 = None
        slice_scatter_1006 = torch.ops.aten.slice_scatter.default(slice_scatter_979, copy_335, 1, 37, 38);  slice_scatter_979 = copy_335 = None
        slice_5024 = torch.ops.aten.slice.Tensor(slice_scatter_982, 1, 37, 38)
        copy_336 = torch.ops.aten.copy.default(slice_5024, clamp_min_185);  slice_5024 = None
        slice_scatter_1009 = torch.ops.aten.slice_scatter.default(slice_scatter_982, copy_336, 1, 37, 38);  slice_scatter_982 = copy_336 = None
        slice_5038 = torch.ops.aten.slice.Tensor(slice_scatter_985, 1, 37, 38)
        copy_337 = torch.ops.aten.copy.default(slice_5038, exp_75);  slice_5038 = None
        slice_scatter_1012 = torch.ops.aten.slice_scatter.default(slice_scatter_985, copy_337, 1, 37, 38);  slice_scatter_985 = copy_337 = None
        slice_5052 = torch.ops.aten.slice.Tensor(slice_scatter_988, 1, 37, 38)
        copy_338 = torch.ops.aten.copy.default(slice_5052, clamp_min_189);  slice_5052 = None
        slice_scatter_1015 = torch.ops.aten.slice_scatter.default(slice_scatter_988, copy_338, 1, 37, 38);  slice_scatter_988 = copy_338 = None
        slice_5066 = torch.ops.aten.slice.Tensor(slice_scatter_991, 1, 37, 38)
        copy_339 = torch.ops.aten.copy.default(slice_5066, add_297);  slice_5066 = None
        slice_scatter_1018 = torch.ops.aten.slice_scatter.default(slice_scatter_991, copy_339, 1, 37, 38);  slice_scatter_991 = copy_339 = None
        slice_5080 = torch.ops.aten.slice.Tensor(slice_scatter_994, 1, 37, 38)
        copy_340 = torch.ops.aten.copy.default(slice_5080, clamp_min_186);  slice_5080 = None
        slice_scatter_1021 = torch.ops.aten.slice_scatter.default(slice_scatter_994, copy_340, 1, 37, 38);  slice_scatter_994 = copy_340 = None
        slice_5094 = torch.ops.aten.slice.Tensor(slice_scatter_997, 1, 37, 38)
        copy_341 = torch.ops.aten.copy.default(slice_5094, add_296);  slice_5094 = None
        slice_scatter_1024 = torch.ops.aten.slice_scatter.default(slice_scatter_997, copy_341, 1, 37, 38);  slice_scatter_997 = copy_341 = None
        clamp_min_190 = torch.ops.aten.clamp_min.default(exp_75, 1e-06)
        slice_5105 = torch.ops.aten.slice.Tensor(primals_1, 1, 38, 39)
        slice_5108 = torch.ops.aten.slice.Tensor(primals_3, 1, 38, 39)
        slice_5111 = torch.ops.aten.slice.Tensor(primals_4, 1, 38, 39)
        div_76 = torch.ops.aten.div.Tensor(slice_5105, clamp_min_190);  slice_5105 = None
        mul_532 = torch.ops.aten.mul.Tensor(add_296, 0.95)
        mul_533 = torch.ops.aten.mul.Tensor(slice_5108, 0.05);  slice_5108 = None
        add_304 = torch.ops.aten.add.Tensor(mul_532, mul_533);  mul_532 = mul_533 = None
        mul_534 = torch.ops.aten.mul.Tensor(add_297, 0.95);  add_297 = None
        mul_535 = torch.ops.aten.mul.Tensor(div_76, 0.05)
        add_305 = torch.ops.aten.add.Tensor(mul_534, mul_535);  mul_534 = mul_535 = None
        sub_152 = torch.ops.aten.sub.Tensor(div_76, 1.0)
        mul_536 = torch.ops.aten.mul.Tensor(clamp_min_186, 0.95);  clamp_min_186 = None
        mul_537 = torch.ops.aten.mul.Tensor(sub_152, sub_152)
        mul_538 = torch.ops.aten.mul.Tensor(mul_537, 0.05);  mul_537 = None
        add_306 = torch.ops.aten.add.Tensor(mul_536, mul_538);  mul_536 = mul_538 = None
        clamp_min_191 = torch.ops.aten.clamp_min.default(add_306, 0.0)
        sub_153 = torch.ops.aten.sub.Tensor(add_305, 1.5)
        mul_539 = torch.ops.aten.mul.Tensor(sub_153, 4.0);  sub_153 = None
        sub_154 = torch.ops.aten.sub.Tensor(clamp_min_191, 0.1)
        mul_540 = torch.ops.aten.mul.Tensor(sub_154, 2.0);  sub_154 = None
        add_307 = torch.ops.aten.add.Tensor(mul_539, mul_540);  mul_539 = mul_540 = None
        sigmoid_38 = torch.ops.aten.sigmoid.default(add_307);  add_307 = None
        mul_541 = torch.ops.aten.mul.Tensor(sigmoid_38, 0.25)
        add_308 = torch.ops.aten.add.Tensor(mul_541, 0.01);  mul_541 = None
        add_309 = torch.ops.aten.add.Tensor(clamp_min_189, add_308);  clamp_min_189 = add_308 = None
        add_310 = torch.ops.aten.add.Tensor(add_309, clamp_min_190)
        clamp_min_192 = torch.ops.aten.clamp_min.default(add_310, 1e-06);  add_310 = None
        div_77 = torch.ops.aten.div.Tensor(add_309, clamp_min_192);  clamp_min_192 = None
        mul_542 = torch.ops.aten.mul.Tensor(add_304, slice_5111);  slice_5111 = None
        mul_543 = torch.ops.aten.mul.Tensor(mul_542, sub_152);  mul_542 = sub_152 = None
        mul_544 = torch.ops.aten.mul.Tensor(mul_543, 0.02);  mul_543 = None
        add_311 = torch.ops.aten.add.Tensor(clamp_max_37, mul_544);  clamp_max_37 = mul_544 = None
        clamp_min_193 = torch.ops.aten.clamp_min.default(add_311, -8.0)
        clamp_max_38 = torch.ops.aten.clamp_max.default(clamp_min_193, 8.0);  clamp_min_193 = None
        exp_77 = torch.ops.aten.exp.default(clamp_max_38)
        sub_155 = torch.ops.aten.sub.Tensor(1.0, div_77)
        mul_545 = torch.ops.aten.mul.Tensor(sub_155, add_309);  sub_155 = None
        clamp_min_194 = torch.ops.aten.clamp_min.default(mul_545, 1e-06);  mul_545 = None
        slice_5117 = torch.ops.aten.slice.Tensor(slice_scatter_1000, 1, 38, 39)
        copy_342 = torch.ops.aten.copy.default(slice_5117, div_77);  slice_5117 = div_77 = None
        slice_scatter_1027 = torch.ops.aten.slice_scatter.default(slice_scatter_1000, copy_342, 1, 38, 39);  slice_scatter_1000 = copy_342 = None
        slice_5131 = torch.ops.aten.slice.Tensor(slice_scatter_1003, 1, 38, 39)
        copy_343 = torch.ops.aten.copy.default(slice_5131, div_76);  slice_5131 = None
        slice_scatter_1030 = torch.ops.aten.slice_scatter.default(slice_scatter_1003, copy_343, 1, 38, 39);  slice_scatter_1003 = copy_343 = None
        slice_5145 = torch.ops.aten.slice.Tensor(slice_scatter_1006, 1, 38, 39)
        copy_344 = torch.ops.aten.copy.default(slice_5145, sigmoid_38);  slice_5145 = None
        slice_scatter_1033 = torch.ops.aten.slice_scatter.default(slice_scatter_1006, copy_344, 1, 38, 39);  slice_scatter_1006 = copy_344 = None
        slice_5159 = torch.ops.aten.slice.Tensor(slice_scatter_1009, 1, 38, 39)
        copy_345 = torch.ops.aten.copy.default(slice_5159, clamp_min_190);  slice_5159 = None
        slice_scatter_1036 = torch.ops.aten.slice_scatter.default(slice_scatter_1009, copy_345, 1, 38, 39);  slice_scatter_1009 = copy_345 = None
        slice_5173 = torch.ops.aten.slice.Tensor(slice_scatter_1012, 1, 38, 39)
        copy_346 = torch.ops.aten.copy.default(slice_5173, exp_77);  slice_5173 = None
        slice_scatter_1039 = torch.ops.aten.slice_scatter.default(slice_scatter_1012, copy_346, 1, 38, 39);  slice_scatter_1012 = copy_346 = None
        slice_5187 = torch.ops.aten.slice.Tensor(slice_scatter_1015, 1, 38, 39)
        copy_347 = torch.ops.aten.copy.default(slice_5187, clamp_min_194);  slice_5187 = None
        slice_scatter_1042 = torch.ops.aten.slice_scatter.default(slice_scatter_1015, copy_347, 1, 38, 39);  slice_scatter_1015 = copy_347 = None
        slice_5201 = torch.ops.aten.slice.Tensor(slice_scatter_1018, 1, 38, 39)
        copy_348 = torch.ops.aten.copy.default(slice_5201, add_305);  slice_5201 = None
        slice_scatter_1045 = torch.ops.aten.slice_scatter.default(slice_scatter_1018, copy_348, 1, 38, 39);  slice_scatter_1018 = copy_348 = None
        slice_5215 = torch.ops.aten.slice.Tensor(slice_scatter_1021, 1, 38, 39)
        copy_349 = torch.ops.aten.copy.default(slice_5215, clamp_min_191);  slice_5215 = None
        slice_scatter_1048 = torch.ops.aten.slice_scatter.default(slice_scatter_1021, copy_349, 1, 38, 39);  slice_scatter_1021 = copy_349 = None
        slice_5229 = torch.ops.aten.slice.Tensor(slice_scatter_1024, 1, 38, 39)
        copy_350 = torch.ops.aten.copy.default(slice_5229, add_304);  slice_5229 = None
        slice_scatter_1051 = torch.ops.aten.slice_scatter.default(slice_scatter_1024, copy_350, 1, 38, 39);  slice_scatter_1024 = copy_350 = None
        clamp_min_195 = torch.ops.aten.clamp_min.default(exp_77, 1e-06)
        slice_5240 = torch.ops.aten.slice.Tensor(primals_1, 1, 39, 40)
        slice_5243 = torch.ops.aten.slice.Tensor(primals_3, 1, 39, 40)
        slice_5246 = torch.ops.aten.slice.Tensor(primals_4, 1, 39, 40)
        div_78 = torch.ops.aten.div.Tensor(slice_5240, clamp_min_195);  slice_5240 = None
        mul_546 = torch.ops.aten.mul.Tensor(add_304, 0.95)
        mul_547 = torch.ops.aten.mul.Tensor(slice_5243, 0.05);  slice_5243 = None
        add_312 = torch.ops.aten.add.Tensor(mul_546, mul_547);  mul_546 = mul_547 = None
        mul_548 = torch.ops.aten.mul.Tensor(add_305, 0.95);  add_305 = None
        mul_549 = torch.ops.aten.mul.Tensor(div_78, 0.05)
        add_313 = torch.ops.aten.add.Tensor(mul_548, mul_549);  mul_548 = mul_549 = None
        sub_156 = torch.ops.aten.sub.Tensor(div_78, 1.0)
        mul_550 = torch.ops.aten.mul.Tensor(clamp_min_191, 0.95);  clamp_min_191 = None
        mul_551 = torch.ops.aten.mul.Tensor(sub_156, sub_156)
        mul_552 = torch.ops.aten.mul.Tensor(mul_551, 0.05);  mul_551 = None
        add_314 = torch.ops.aten.add.Tensor(mul_550, mul_552);  mul_550 = mul_552 = None
        clamp_min_196 = torch.ops.aten.clamp_min.default(add_314, 0.0)
        sub_157 = torch.ops.aten.sub.Tensor(add_313, 1.5)
        mul_553 = torch.ops.aten.mul.Tensor(sub_157, 4.0);  sub_157 = None
        sub_158 = torch.ops.aten.sub.Tensor(clamp_min_196, 0.1)
        mul_554 = torch.ops.aten.mul.Tensor(sub_158, 2.0);  sub_158 = None
        add_315 = torch.ops.aten.add.Tensor(mul_553, mul_554);  mul_553 = mul_554 = None
        sigmoid_39 = torch.ops.aten.sigmoid.default(add_315);  add_315 = None
        mul_555 = torch.ops.aten.mul.Tensor(sigmoid_39, 0.25)
        add_316 = torch.ops.aten.add.Tensor(mul_555, 0.01);  mul_555 = None
        add_317 = torch.ops.aten.add.Tensor(clamp_min_194, add_316);  clamp_min_194 = add_316 = None
        add_318 = torch.ops.aten.add.Tensor(add_317, clamp_min_195)
        clamp_min_197 = torch.ops.aten.clamp_min.default(add_318, 1e-06);  add_318 = None
        div_79 = torch.ops.aten.div.Tensor(add_317, clamp_min_197);  clamp_min_197 = None
        mul_556 = torch.ops.aten.mul.Tensor(add_312, slice_5246);  slice_5246 = None
        mul_557 = torch.ops.aten.mul.Tensor(mul_556, sub_156);  mul_556 = sub_156 = None
        mul_558 = torch.ops.aten.mul.Tensor(mul_557, 0.02);  mul_557 = None
        add_319 = torch.ops.aten.add.Tensor(clamp_max_38, mul_558);  clamp_max_38 = mul_558 = None
        clamp_min_198 = torch.ops.aten.clamp_min.default(add_319, -8.0)
        clamp_max_39 = torch.ops.aten.clamp_max.default(clamp_min_198, 8.0);  clamp_min_198 = None
        exp_79 = torch.ops.aten.exp.default(clamp_max_39)
        sub_159 = torch.ops.aten.sub.Tensor(1.0, div_79)
        mul_559 = torch.ops.aten.mul.Tensor(sub_159, add_317);  sub_159 = None
        clamp_min_199 = torch.ops.aten.clamp_min.default(mul_559, 1e-06);  mul_559 = None
        slice_5252 = torch.ops.aten.slice.Tensor(slice_scatter_1027, 1, 39, 40)
        copy_351 = torch.ops.aten.copy.default(slice_5252, div_79);  slice_5252 = div_79 = None
        slice_scatter_1054 = torch.ops.aten.slice_scatter.default(slice_scatter_1027, copy_351, 1, 39, 40);  slice_scatter_1027 = copy_351 = None
        slice_5266 = torch.ops.aten.slice.Tensor(slice_scatter_1030, 1, 39, 40)
        copy_352 = torch.ops.aten.copy.default(slice_5266, div_78);  slice_5266 = None
        slice_scatter_1057 = torch.ops.aten.slice_scatter.default(slice_scatter_1030, copy_352, 1, 39, 40);  slice_scatter_1030 = copy_352 = None
        slice_5280 = torch.ops.aten.slice.Tensor(slice_scatter_1033, 1, 39, 40)
        copy_353 = torch.ops.aten.copy.default(slice_5280, sigmoid_39);  slice_5280 = None
        slice_scatter_1060 = torch.ops.aten.slice_scatter.default(slice_scatter_1033, copy_353, 1, 39, 40);  slice_scatter_1033 = copy_353 = None
        slice_5294 = torch.ops.aten.slice.Tensor(slice_scatter_1036, 1, 39, 40)
        copy_354 = torch.ops.aten.copy.default(slice_5294, clamp_min_195);  slice_5294 = None
        slice_scatter_1063 = torch.ops.aten.slice_scatter.default(slice_scatter_1036, copy_354, 1, 39, 40);  slice_scatter_1036 = copy_354 = None
        slice_5308 = torch.ops.aten.slice.Tensor(slice_scatter_1039, 1, 39, 40)
        copy_355 = torch.ops.aten.copy.default(slice_5308, exp_79);  slice_5308 = None
        slice_scatter_1066 = torch.ops.aten.slice_scatter.default(slice_scatter_1039, copy_355, 1, 39, 40);  slice_scatter_1039 = copy_355 = None
        slice_5322 = torch.ops.aten.slice.Tensor(slice_scatter_1042, 1, 39, 40)
        copy_356 = torch.ops.aten.copy.default(slice_5322, clamp_min_199);  slice_5322 = None
        slice_scatter_1069 = torch.ops.aten.slice_scatter.default(slice_scatter_1042, copy_356, 1, 39, 40);  slice_scatter_1042 = copy_356 = None
        slice_5336 = torch.ops.aten.slice.Tensor(slice_scatter_1045, 1, 39, 40)
        copy_357 = torch.ops.aten.copy.default(slice_5336, add_313);  slice_5336 = None
        slice_scatter_1072 = torch.ops.aten.slice_scatter.default(slice_scatter_1045, copy_357, 1, 39, 40);  slice_scatter_1045 = copy_357 = None
        slice_5350 = torch.ops.aten.slice.Tensor(slice_scatter_1048, 1, 39, 40)
        copy_358 = torch.ops.aten.copy.default(slice_5350, clamp_min_196);  slice_5350 = None
        slice_scatter_1075 = torch.ops.aten.slice_scatter.default(slice_scatter_1048, copy_358, 1, 39, 40);  slice_scatter_1048 = copy_358 = None
        slice_5364 = torch.ops.aten.slice.Tensor(slice_scatter_1051, 1, 39, 40)
        copy_359 = torch.ops.aten.copy.default(slice_5364, add_312);  slice_5364 = None
        slice_scatter_1078 = torch.ops.aten.slice_scatter.default(slice_scatter_1051, copy_359, 1, 39, 40);  slice_scatter_1051 = copy_359 = None
        clamp_min_200 = torch.ops.aten.clamp_min.default(exp_79, 1e-06)
        slice_5375 = torch.ops.aten.slice.Tensor(primals_1, 1, 40, 41)
        slice_5378 = torch.ops.aten.slice.Tensor(primals_3, 1, 40, 41)
        slice_5381 = torch.ops.aten.slice.Tensor(primals_4, 1, 40, 41)
        div_80 = torch.ops.aten.div.Tensor(slice_5375, clamp_min_200);  slice_5375 = None
        mul_560 = torch.ops.aten.mul.Tensor(add_312, 0.95)
        mul_561 = torch.ops.aten.mul.Tensor(slice_5378, 0.05);  slice_5378 = None
        add_320 = torch.ops.aten.add.Tensor(mul_560, mul_561);  mul_560 = mul_561 = None
        mul_562 = torch.ops.aten.mul.Tensor(add_313, 0.95);  add_313 = None
        mul_563 = torch.ops.aten.mul.Tensor(div_80, 0.05)
        add_321 = torch.ops.aten.add.Tensor(mul_562, mul_563);  mul_562 = mul_563 = None
        sub_160 = torch.ops.aten.sub.Tensor(div_80, 1.0)
        mul_564 = torch.ops.aten.mul.Tensor(clamp_min_196, 0.95);  clamp_min_196 = None
        mul_565 = torch.ops.aten.mul.Tensor(sub_160, sub_160)
        mul_566 = torch.ops.aten.mul.Tensor(mul_565, 0.05);  mul_565 = None
        add_322 = torch.ops.aten.add.Tensor(mul_564, mul_566);  mul_564 = mul_566 = None
        clamp_min_201 = torch.ops.aten.clamp_min.default(add_322, 0.0)
        sub_161 = torch.ops.aten.sub.Tensor(add_321, 1.5)
        mul_567 = torch.ops.aten.mul.Tensor(sub_161, 4.0);  sub_161 = None
        sub_162 = torch.ops.aten.sub.Tensor(clamp_min_201, 0.1)
        mul_568 = torch.ops.aten.mul.Tensor(sub_162, 2.0);  sub_162 = None
        add_323 = torch.ops.aten.add.Tensor(mul_567, mul_568);  mul_567 = mul_568 = None
        sigmoid_40 = torch.ops.aten.sigmoid.default(add_323);  add_323 = None
        mul_569 = torch.ops.aten.mul.Tensor(sigmoid_40, 0.25)
        add_324 = torch.ops.aten.add.Tensor(mul_569, 0.01);  mul_569 = None
        add_325 = torch.ops.aten.add.Tensor(clamp_min_199, add_324);  clamp_min_199 = add_324 = None
        add_326 = torch.ops.aten.add.Tensor(add_325, clamp_min_200)
        clamp_min_202 = torch.ops.aten.clamp_min.default(add_326, 1e-06);  add_326 = None
        div_81 = torch.ops.aten.div.Tensor(add_325, clamp_min_202);  clamp_min_202 = None
        mul_570 = torch.ops.aten.mul.Tensor(add_320, slice_5381);  slice_5381 = None
        mul_571 = torch.ops.aten.mul.Tensor(mul_570, sub_160);  mul_570 = sub_160 = None
        mul_572 = torch.ops.aten.mul.Tensor(mul_571, 0.02);  mul_571 = None
        add_327 = torch.ops.aten.add.Tensor(clamp_max_39, mul_572);  clamp_max_39 = mul_572 = None
        clamp_min_203 = torch.ops.aten.clamp_min.default(add_327, -8.0)
        clamp_max_40 = torch.ops.aten.clamp_max.default(clamp_min_203, 8.0);  clamp_min_203 = None
        exp_81 = torch.ops.aten.exp.default(clamp_max_40)
        sub_163 = torch.ops.aten.sub.Tensor(1.0, div_81)
        mul_573 = torch.ops.aten.mul.Tensor(sub_163, add_325);  sub_163 = None
        clamp_min_204 = torch.ops.aten.clamp_min.default(mul_573, 1e-06);  mul_573 = None
        slice_5387 = torch.ops.aten.slice.Tensor(slice_scatter_1054, 1, 40, 41)
        copy_360 = torch.ops.aten.copy.default(slice_5387, div_81);  slice_5387 = div_81 = None
        slice_scatter_1081 = torch.ops.aten.slice_scatter.default(slice_scatter_1054, copy_360, 1, 40, 41);  slice_scatter_1054 = copy_360 = None
        slice_5401 = torch.ops.aten.slice.Tensor(slice_scatter_1057, 1, 40, 41)
        copy_361 = torch.ops.aten.copy.default(slice_5401, div_80);  slice_5401 = None
        slice_scatter_1084 = torch.ops.aten.slice_scatter.default(slice_scatter_1057, copy_361, 1, 40, 41);  slice_scatter_1057 = copy_361 = None
        slice_5415 = torch.ops.aten.slice.Tensor(slice_scatter_1060, 1, 40, 41)
        copy_362 = torch.ops.aten.copy.default(slice_5415, sigmoid_40);  slice_5415 = None
        slice_scatter_1087 = torch.ops.aten.slice_scatter.default(slice_scatter_1060, copy_362, 1, 40, 41);  slice_scatter_1060 = copy_362 = None
        slice_5429 = torch.ops.aten.slice.Tensor(slice_scatter_1063, 1, 40, 41)
        copy_363 = torch.ops.aten.copy.default(slice_5429, clamp_min_200);  slice_5429 = None
        slice_scatter_1090 = torch.ops.aten.slice_scatter.default(slice_scatter_1063, copy_363, 1, 40, 41);  slice_scatter_1063 = copy_363 = None
        slice_5443 = torch.ops.aten.slice.Tensor(slice_scatter_1066, 1, 40, 41)
        copy_364 = torch.ops.aten.copy.default(slice_5443, exp_81);  slice_5443 = None
        slice_scatter_1093 = torch.ops.aten.slice_scatter.default(slice_scatter_1066, copy_364, 1, 40, 41);  slice_scatter_1066 = copy_364 = None
        slice_5457 = torch.ops.aten.slice.Tensor(slice_scatter_1069, 1, 40, 41)
        copy_365 = torch.ops.aten.copy.default(slice_5457, clamp_min_204);  slice_5457 = None
        slice_scatter_1096 = torch.ops.aten.slice_scatter.default(slice_scatter_1069, copy_365, 1, 40, 41);  slice_scatter_1069 = copy_365 = None
        slice_5471 = torch.ops.aten.slice.Tensor(slice_scatter_1072, 1, 40, 41)
        copy_366 = torch.ops.aten.copy.default(slice_5471, add_321);  slice_5471 = None
        slice_scatter_1099 = torch.ops.aten.slice_scatter.default(slice_scatter_1072, copy_366, 1, 40, 41);  slice_scatter_1072 = copy_366 = None
        slice_5485 = torch.ops.aten.slice.Tensor(slice_scatter_1075, 1, 40, 41)
        copy_367 = torch.ops.aten.copy.default(slice_5485, clamp_min_201);  slice_5485 = None
        slice_scatter_1102 = torch.ops.aten.slice_scatter.default(slice_scatter_1075, copy_367, 1, 40, 41);  slice_scatter_1075 = copy_367 = None
        slice_5499 = torch.ops.aten.slice.Tensor(slice_scatter_1078, 1, 40, 41)
        copy_368 = torch.ops.aten.copy.default(slice_5499, add_320);  slice_5499 = None
        slice_scatter_1105 = torch.ops.aten.slice_scatter.default(slice_scatter_1078, copy_368, 1, 40, 41);  slice_scatter_1078 = copy_368 = None
        clamp_min_205 = torch.ops.aten.clamp_min.default(exp_81, 1e-06)
        slice_5510 = torch.ops.aten.slice.Tensor(primals_1, 1, 41, 42)
        slice_5513 = torch.ops.aten.slice.Tensor(primals_3, 1, 41, 42)
        slice_5516 = torch.ops.aten.slice.Tensor(primals_4, 1, 41, 42)
        div_82 = torch.ops.aten.div.Tensor(slice_5510, clamp_min_205);  slice_5510 = None
        mul_574 = torch.ops.aten.mul.Tensor(add_320, 0.95)
        mul_575 = torch.ops.aten.mul.Tensor(slice_5513, 0.05);  slice_5513 = None
        add_328 = torch.ops.aten.add.Tensor(mul_574, mul_575);  mul_574 = mul_575 = None
        mul_576 = torch.ops.aten.mul.Tensor(add_321, 0.95);  add_321 = None
        mul_577 = torch.ops.aten.mul.Tensor(div_82, 0.05)
        add_329 = torch.ops.aten.add.Tensor(mul_576, mul_577);  mul_576 = mul_577 = None
        sub_164 = torch.ops.aten.sub.Tensor(div_82, 1.0)
        mul_578 = torch.ops.aten.mul.Tensor(clamp_min_201, 0.95);  clamp_min_201 = None
        mul_579 = torch.ops.aten.mul.Tensor(sub_164, sub_164)
        mul_580 = torch.ops.aten.mul.Tensor(mul_579, 0.05);  mul_579 = None
        add_330 = torch.ops.aten.add.Tensor(mul_578, mul_580);  mul_578 = mul_580 = None
        clamp_min_206 = torch.ops.aten.clamp_min.default(add_330, 0.0)
        sub_165 = torch.ops.aten.sub.Tensor(add_329, 1.5)
        mul_581 = torch.ops.aten.mul.Tensor(sub_165, 4.0);  sub_165 = None
        sub_166 = torch.ops.aten.sub.Tensor(clamp_min_206, 0.1)
        mul_582 = torch.ops.aten.mul.Tensor(sub_166, 2.0);  sub_166 = None
        add_331 = torch.ops.aten.add.Tensor(mul_581, mul_582);  mul_581 = mul_582 = None
        sigmoid_41 = torch.ops.aten.sigmoid.default(add_331);  add_331 = None
        mul_583 = torch.ops.aten.mul.Tensor(sigmoid_41, 0.25)
        add_332 = torch.ops.aten.add.Tensor(mul_583, 0.01);  mul_583 = None
        add_333 = torch.ops.aten.add.Tensor(clamp_min_204, add_332);  clamp_min_204 = add_332 = None
        add_334 = torch.ops.aten.add.Tensor(add_333, clamp_min_205)
        clamp_min_207 = torch.ops.aten.clamp_min.default(add_334, 1e-06);  add_334 = None
        div_83 = torch.ops.aten.div.Tensor(add_333, clamp_min_207);  clamp_min_207 = None
        mul_584 = torch.ops.aten.mul.Tensor(add_328, slice_5516);  slice_5516 = None
        mul_585 = torch.ops.aten.mul.Tensor(mul_584, sub_164);  mul_584 = sub_164 = None
        mul_586 = torch.ops.aten.mul.Tensor(mul_585, 0.02);  mul_585 = None
        add_335 = torch.ops.aten.add.Tensor(clamp_max_40, mul_586);  clamp_max_40 = mul_586 = None
        clamp_min_208 = torch.ops.aten.clamp_min.default(add_335, -8.0)
        clamp_max_41 = torch.ops.aten.clamp_max.default(clamp_min_208, 8.0);  clamp_min_208 = None
        exp_83 = torch.ops.aten.exp.default(clamp_max_41)
        sub_167 = torch.ops.aten.sub.Tensor(1.0, div_83)
        mul_587 = torch.ops.aten.mul.Tensor(sub_167, add_333);  sub_167 = None
        clamp_min_209 = torch.ops.aten.clamp_min.default(mul_587, 1e-06);  mul_587 = None
        slice_5522 = torch.ops.aten.slice.Tensor(slice_scatter_1081, 1, 41, 42)
        copy_369 = torch.ops.aten.copy.default(slice_5522, div_83);  slice_5522 = div_83 = None
        slice_scatter_1108 = torch.ops.aten.slice_scatter.default(slice_scatter_1081, copy_369, 1, 41, 42);  slice_scatter_1081 = copy_369 = None
        slice_5536 = torch.ops.aten.slice.Tensor(slice_scatter_1084, 1, 41, 42)
        copy_370 = torch.ops.aten.copy.default(slice_5536, div_82);  slice_5536 = None
        slice_scatter_1111 = torch.ops.aten.slice_scatter.default(slice_scatter_1084, copy_370, 1, 41, 42);  slice_scatter_1084 = copy_370 = None
        slice_5550 = torch.ops.aten.slice.Tensor(slice_scatter_1087, 1, 41, 42)
        copy_371 = torch.ops.aten.copy.default(slice_5550, sigmoid_41);  slice_5550 = None
        slice_scatter_1114 = torch.ops.aten.slice_scatter.default(slice_scatter_1087, copy_371, 1, 41, 42);  slice_scatter_1087 = copy_371 = None
        slice_5564 = torch.ops.aten.slice.Tensor(slice_scatter_1090, 1, 41, 42)
        copy_372 = torch.ops.aten.copy.default(slice_5564, clamp_min_205);  slice_5564 = None
        slice_scatter_1117 = torch.ops.aten.slice_scatter.default(slice_scatter_1090, copy_372, 1, 41, 42);  slice_scatter_1090 = copy_372 = None
        slice_5578 = torch.ops.aten.slice.Tensor(slice_scatter_1093, 1, 41, 42)
        copy_373 = torch.ops.aten.copy.default(slice_5578, exp_83);  slice_5578 = None
        slice_scatter_1120 = torch.ops.aten.slice_scatter.default(slice_scatter_1093, copy_373, 1, 41, 42);  slice_scatter_1093 = copy_373 = None
        slice_5592 = torch.ops.aten.slice.Tensor(slice_scatter_1096, 1, 41, 42)
        copy_374 = torch.ops.aten.copy.default(slice_5592, clamp_min_209);  slice_5592 = None
        slice_scatter_1123 = torch.ops.aten.slice_scatter.default(slice_scatter_1096, copy_374, 1, 41, 42);  slice_scatter_1096 = copy_374 = None
        slice_5606 = torch.ops.aten.slice.Tensor(slice_scatter_1099, 1, 41, 42)
        copy_375 = torch.ops.aten.copy.default(slice_5606, add_329);  slice_5606 = None
        slice_scatter_1126 = torch.ops.aten.slice_scatter.default(slice_scatter_1099, copy_375, 1, 41, 42);  slice_scatter_1099 = copy_375 = None
        slice_5620 = torch.ops.aten.slice.Tensor(slice_scatter_1102, 1, 41, 42)
        copy_376 = torch.ops.aten.copy.default(slice_5620, clamp_min_206);  slice_5620 = None
        slice_scatter_1129 = torch.ops.aten.slice_scatter.default(slice_scatter_1102, copy_376, 1, 41, 42);  slice_scatter_1102 = copy_376 = None
        slice_5634 = torch.ops.aten.slice.Tensor(slice_scatter_1105, 1, 41, 42)
        copy_377 = torch.ops.aten.copy.default(slice_5634, add_328);  slice_5634 = None
        slice_scatter_1132 = torch.ops.aten.slice_scatter.default(slice_scatter_1105, copy_377, 1, 41, 42);  slice_scatter_1105 = copy_377 = None
        clamp_min_210 = torch.ops.aten.clamp_min.default(exp_83, 1e-06)
        slice_5645 = torch.ops.aten.slice.Tensor(primals_1, 1, 42, 43)
        slice_5648 = torch.ops.aten.slice.Tensor(primals_3, 1, 42, 43)
        slice_5651 = torch.ops.aten.slice.Tensor(primals_4, 1, 42, 43)
        div_84 = torch.ops.aten.div.Tensor(slice_5645, clamp_min_210);  slice_5645 = None
        mul_588 = torch.ops.aten.mul.Tensor(add_328, 0.95)
        mul_589 = torch.ops.aten.mul.Tensor(slice_5648, 0.05);  slice_5648 = None
        add_336 = torch.ops.aten.add.Tensor(mul_588, mul_589);  mul_588 = mul_589 = None
        mul_590 = torch.ops.aten.mul.Tensor(add_329, 0.95);  add_329 = None
        mul_591 = torch.ops.aten.mul.Tensor(div_84, 0.05)
        add_337 = torch.ops.aten.add.Tensor(mul_590, mul_591);  mul_590 = mul_591 = None
        sub_168 = torch.ops.aten.sub.Tensor(div_84, 1.0)
        mul_592 = torch.ops.aten.mul.Tensor(clamp_min_206, 0.95);  clamp_min_206 = None
        mul_593 = torch.ops.aten.mul.Tensor(sub_168, sub_168)
        mul_594 = torch.ops.aten.mul.Tensor(mul_593, 0.05);  mul_593 = None
        add_338 = torch.ops.aten.add.Tensor(mul_592, mul_594);  mul_592 = mul_594 = None
        clamp_min_211 = torch.ops.aten.clamp_min.default(add_338, 0.0)
        sub_169 = torch.ops.aten.sub.Tensor(add_337, 1.5)
        mul_595 = torch.ops.aten.mul.Tensor(sub_169, 4.0);  sub_169 = None
        sub_170 = torch.ops.aten.sub.Tensor(clamp_min_211, 0.1)
        mul_596 = torch.ops.aten.mul.Tensor(sub_170, 2.0);  sub_170 = None
        add_339 = torch.ops.aten.add.Tensor(mul_595, mul_596);  mul_595 = mul_596 = None
        sigmoid_42 = torch.ops.aten.sigmoid.default(add_339);  add_339 = None
        mul_597 = torch.ops.aten.mul.Tensor(sigmoid_42, 0.25)
        add_340 = torch.ops.aten.add.Tensor(mul_597, 0.01);  mul_597 = None
        add_341 = torch.ops.aten.add.Tensor(clamp_min_209, add_340);  clamp_min_209 = add_340 = None
        add_342 = torch.ops.aten.add.Tensor(add_341, clamp_min_210)
        clamp_min_212 = torch.ops.aten.clamp_min.default(add_342, 1e-06);  add_342 = None
        div_85 = torch.ops.aten.div.Tensor(add_341, clamp_min_212);  clamp_min_212 = None
        mul_598 = torch.ops.aten.mul.Tensor(add_336, slice_5651);  slice_5651 = None
        mul_599 = torch.ops.aten.mul.Tensor(mul_598, sub_168);  mul_598 = sub_168 = None
        mul_600 = torch.ops.aten.mul.Tensor(mul_599, 0.02);  mul_599 = None
        add_343 = torch.ops.aten.add.Tensor(clamp_max_41, mul_600);  clamp_max_41 = mul_600 = None
        clamp_min_213 = torch.ops.aten.clamp_min.default(add_343, -8.0)
        clamp_max_42 = torch.ops.aten.clamp_max.default(clamp_min_213, 8.0);  clamp_min_213 = None
        exp_85 = torch.ops.aten.exp.default(clamp_max_42)
        sub_171 = torch.ops.aten.sub.Tensor(1.0, div_85)
        mul_601 = torch.ops.aten.mul.Tensor(sub_171, add_341);  sub_171 = None
        clamp_min_214 = torch.ops.aten.clamp_min.default(mul_601, 1e-06);  mul_601 = None
        slice_5657 = torch.ops.aten.slice.Tensor(slice_scatter_1108, 1, 42, 43)
        copy_378 = torch.ops.aten.copy.default(slice_5657, div_85);  slice_5657 = div_85 = None
        slice_scatter_1135 = torch.ops.aten.slice_scatter.default(slice_scatter_1108, copy_378, 1, 42, 43);  slice_scatter_1108 = copy_378 = None
        slice_5671 = torch.ops.aten.slice.Tensor(slice_scatter_1111, 1, 42, 43)
        copy_379 = torch.ops.aten.copy.default(slice_5671, div_84);  slice_5671 = None
        slice_scatter_1138 = torch.ops.aten.slice_scatter.default(slice_scatter_1111, copy_379, 1, 42, 43);  slice_scatter_1111 = copy_379 = None
        slice_5685 = torch.ops.aten.slice.Tensor(slice_scatter_1114, 1, 42, 43)
        copy_380 = torch.ops.aten.copy.default(slice_5685, sigmoid_42);  slice_5685 = None
        slice_scatter_1141 = torch.ops.aten.slice_scatter.default(slice_scatter_1114, copy_380, 1, 42, 43);  slice_scatter_1114 = copy_380 = None
        slice_5699 = torch.ops.aten.slice.Tensor(slice_scatter_1117, 1, 42, 43)
        copy_381 = torch.ops.aten.copy.default(slice_5699, clamp_min_210);  slice_5699 = None
        slice_scatter_1144 = torch.ops.aten.slice_scatter.default(slice_scatter_1117, copy_381, 1, 42, 43);  slice_scatter_1117 = copy_381 = None
        slice_5713 = torch.ops.aten.slice.Tensor(slice_scatter_1120, 1, 42, 43)
        copy_382 = torch.ops.aten.copy.default(slice_5713, exp_85);  slice_5713 = None
        slice_scatter_1147 = torch.ops.aten.slice_scatter.default(slice_scatter_1120, copy_382, 1, 42, 43);  slice_scatter_1120 = copy_382 = None
        slice_5727 = torch.ops.aten.slice.Tensor(slice_scatter_1123, 1, 42, 43)
        copy_383 = torch.ops.aten.copy.default(slice_5727, clamp_min_214);  slice_5727 = None
        slice_scatter_1150 = torch.ops.aten.slice_scatter.default(slice_scatter_1123, copy_383, 1, 42, 43);  slice_scatter_1123 = copy_383 = None
        slice_5741 = torch.ops.aten.slice.Tensor(slice_scatter_1126, 1, 42, 43)
        copy_384 = torch.ops.aten.copy.default(slice_5741, add_337);  slice_5741 = None
        slice_scatter_1153 = torch.ops.aten.slice_scatter.default(slice_scatter_1126, copy_384, 1, 42, 43);  slice_scatter_1126 = copy_384 = None
        slice_5755 = torch.ops.aten.slice.Tensor(slice_scatter_1129, 1, 42, 43)
        copy_385 = torch.ops.aten.copy.default(slice_5755, clamp_min_211);  slice_5755 = None
        slice_scatter_1156 = torch.ops.aten.slice_scatter.default(slice_scatter_1129, copy_385, 1, 42, 43);  slice_scatter_1129 = copy_385 = None
        slice_5769 = torch.ops.aten.slice.Tensor(slice_scatter_1132, 1, 42, 43)
        copy_386 = torch.ops.aten.copy.default(slice_5769, add_336);  slice_5769 = None
        slice_scatter_1159 = torch.ops.aten.slice_scatter.default(slice_scatter_1132, copy_386, 1, 42, 43);  slice_scatter_1132 = copy_386 = None
        clamp_min_215 = torch.ops.aten.clamp_min.default(exp_85, 1e-06)
        slice_5780 = torch.ops.aten.slice.Tensor(primals_1, 1, 43, 44)
        slice_5783 = torch.ops.aten.slice.Tensor(primals_3, 1, 43, 44)
        slice_5786 = torch.ops.aten.slice.Tensor(primals_4, 1, 43, 44)
        div_86 = torch.ops.aten.div.Tensor(slice_5780, clamp_min_215);  slice_5780 = None
        mul_602 = torch.ops.aten.mul.Tensor(add_336, 0.95)
        mul_603 = torch.ops.aten.mul.Tensor(slice_5783, 0.05);  slice_5783 = None
        add_344 = torch.ops.aten.add.Tensor(mul_602, mul_603);  mul_602 = mul_603 = None
        mul_604 = torch.ops.aten.mul.Tensor(add_337, 0.95);  add_337 = None
        mul_605 = torch.ops.aten.mul.Tensor(div_86, 0.05)
        add_345 = torch.ops.aten.add.Tensor(mul_604, mul_605);  mul_604 = mul_605 = None
        sub_172 = torch.ops.aten.sub.Tensor(div_86, 1.0)
        mul_606 = torch.ops.aten.mul.Tensor(clamp_min_211, 0.95);  clamp_min_211 = None
        mul_607 = torch.ops.aten.mul.Tensor(sub_172, sub_172)
        mul_608 = torch.ops.aten.mul.Tensor(mul_607, 0.05);  mul_607 = None
        add_346 = torch.ops.aten.add.Tensor(mul_606, mul_608);  mul_606 = mul_608 = None
        clamp_min_216 = torch.ops.aten.clamp_min.default(add_346, 0.0)
        sub_173 = torch.ops.aten.sub.Tensor(add_345, 1.5)
        mul_609 = torch.ops.aten.mul.Tensor(sub_173, 4.0);  sub_173 = None
        sub_174 = torch.ops.aten.sub.Tensor(clamp_min_216, 0.1)
        mul_610 = torch.ops.aten.mul.Tensor(sub_174, 2.0);  sub_174 = None
        add_347 = torch.ops.aten.add.Tensor(mul_609, mul_610);  mul_609 = mul_610 = None
        sigmoid_43 = torch.ops.aten.sigmoid.default(add_347);  add_347 = None
        mul_611 = torch.ops.aten.mul.Tensor(sigmoid_43, 0.25)
        add_348 = torch.ops.aten.add.Tensor(mul_611, 0.01);  mul_611 = None
        add_349 = torch.ops.aten.add.Tensor(clamp_min_214, add_348);  clamp_min_214 = add_348 = None
        add_350 = torch.ops.aten.add.Tensor(add_349, clamp_min_215)
        clamp_min_217 = torch.ops.aten.clamp_min.default(add_350, 1e-06);  add_350 = None
        div_87 = torch.ops.aten.div.Tensor(add_349, clamp_min_217);  clamp_min_217 = None
        mul_612 = torch.ops.aten.mul.Tensor(add_344, slice_5786);  slice_5786 = None
        mul_613 = torch.ops.aten.mul.Tensor(mul_612, sub_172);  mul_612 = sub_172 = None
        mul_614 = torch.ops.aten.mul.Tensor(mul_613, 0.02);  mul_613 = None
        add_351 = torch.ops.aten.add.Tensor(clamp_max_42, mul_614);  clamp_max_42 = mul_614 = None
        clamp_min_218 = torch.ops.aten.clamp_min.default(add_351, -8.0)
        clamp_max_43 = torch.ops.aten.clamp_max.default(clamp_min_218, 8.0);  clamp_min_218 = None
        exp_87 = torch.ops.aten.exp.default(clamp_max_43)
        sub_175 = torch.ops.aten.sub.Tensor(1.0, div_87)
        mul_615 = torch.ops.aten.mul.Tensor(sub_175, add_349);  sub_175 = None
        clamp_min_219 = torch.ops.aten.clamp_min.default(mul_615, 1e-06);  mul_615 = None
        slice_5792 = torch.ops.aten.slice.Tensor(slice_scatter_1135, 1, 43, 44)
        copy_387 = torch.ops.aten.copy.default(slice_5792, div_87);  slice_5792 = div_87 = None
        slice_scatter_1162 = torch.ops.aten.slice_scatter.default(slice_scatter_1135, copy_387, 1, 43, 44);  slice_scatter_1135 = copy_387 = None
        slice_5806 = torch.ops.aten.slice.Tensor(slice_scatter_1138, 1, 43, 44)
        copy_388 = torch.ops.aten.copy.default(slice_5806, div_86);  slice_5806 = None
        slice_scatter_1165 = torch.ops.aten.slice_scatter.default(slice_scatter_1138, copy_388, 1, 43, 44);  slice_scatter_1138 = copy_388 = None
        slice_5820 = torch.ops.aten.slice.Tensor(slice_scatter_1141, 1, 43, 44)
        copy_389 = torch.ops.aten.copy.default(slice_5820, sigmoid_43);  slice_5820 = None
        slice_scatter_1168 = torch.ops.aten.slice_scatter.default(slice_scatter_1141, copy_389, 1, 43, 44);  slice_scatter_1141 = copy_389 = None
        slice_5834 = torch.ops.aten.slice.Tensor(slice_scatter_1144, 1, 43, 44)
        copy_390 = torch.ops.aten.copy.default(slice_5834, clamp_min_215);  slice_5834 = None
        slice_scatter_1171 = torch.ops.aten.slice_scatter.default(slice_scatter_1144, copy_390, 1, 43, 44);  slice_scatter_1144 = copy_390 = None
        slice_5848 = torch.ops.aten.slice.Tensor(slice_scatter_1147, 1, 43, 44)
        copy_391 = torch.ops.aten.copy.default(slice_5848, exp_87);  slice_5848 = None
        slice_scatter_1174 = torch.ops.aten.slice_scatter.default(slice_scatter_1147, copy_391, 1, 43, 44);  slice_scatter_1147 = copy_391 = None
        slice_5862 = torch.ops.aten.slice.Tensor(slice_scatter_1150, 1, 43, 44)
        copy_392 = torch.ops.aten.copy.default(slice_5862, clamp_min_219);  slice_5862 = None
        slice_scatter_1177 = torch.ops.aten.slice_scatter.default(slice_scatter_1150, copy_392, 1, 43, 44);  slice_scatter_1150 = copy_392 = None
        slice_5876 = torch.ops.aten.slice.Tensor(slice_scatter_1153, 1, 43, 44)
        copy_393 = torch.ops.aten.copy.default(slice_5876, add_345);  slice_5876 = None
        slice_scatter_1180 = torch.ops.aten.slice_scatter.default(slice_scatter_1153, copy_393, 1, 43, 44);  slice_scatter_1153 = copy_393 = None
        slice_5890 = torch.ops.aten.slice.Tensor(slice_scatter_1156, 1, 43, 44)
        copy_394 = torch.ops.aten.copy.default(slice_5890, clamp_min_216);  slice_5890 = None
        slice_scatter_1183 = torch.ops.aten.slice_scatter.default(slice_scatter_1156, copy_394, 1, 43, 44);  slice_scatter_1156 = copy_394 = None
        slice_5904 = torch.ops.aten.slice.Tensor(slice_scatter_1159, 1, 43, 44)
        copy_395 = torch.ops.aten.copy.default(slice_5904, add_344);  slice_5904 = None
        slice_scatter_1186 = torch.ops.aten.slice_scatter.default(slice_scatter_1159, copy_395, 1, 43, 44);  slice_scatter_1159 = copy_395 = None
        clamp_min_220 = torch.ops.aten.clamp_min.default(exp_87, 1e-06)
        slice_5915 = torch.ops.aten.slice.Tensor(primals_1, 1, 44, 45)
        slice_5918 = torch.ops.aten.slice.Tensor(primals_3, 1, 44, 45)
        slice_5921 = torch.ops.aten.slice.Tensor(primals_4, 1, 44, 45)
        div_88 = torch.ops.aten.div.Tensor(slice_5915, clamp_min_220);  slice_5915 = None
        mul_616 = torch.ops.aten.mul.Tensor(add_344, 0.95)
        mul_617 = torch.ops.aten.mul.Tensor(slice_5918, 0.05);  slice_5918 = None
        add_352 = torch.ops.aten.add.Tensor(mul_616, mul_617);  mul_616 = mul_617 = None
        mul_618 = torch.ops.aten.mul.Tensor(add_345, 0.95);  add_345 = None
        mul_619 = torch.ops.aten.mul.Tensor(div_88, 0.05)
        add_353 = torch.ops.aten.add.Tensor(mul_618, mul_619);  mul_618 = mul_619 = None
        sub_176 = torch.ops.aten.sub.Tensor(div_88, 1.0)
        mul_620 = torch.ops.aten.mul.Tensor(clamp_min_216, 0.95);  clamp_min_216 = None
        mul_621 = torch.ops.aten.mul.Tensor(sub_176, sub_176)
        mul_622 = torch.ops.aten.mul.Tensor(mul_621, 0.05);  mul_621 = None
        add_354 = torch.ops.aten.add.Tensor(mul_620, mul_622);  mul_620 = mul_622 = None
        clamp_min_221 = torch.ops.aten.clamp_min.default(add_354, 0.0)
        sub_177 = torch.ops.aten.sub.Tensor(add_353, 1.5)
        mul_623 = torch.ops.aten.mul.Tensor(sub_177, 4.0);  sub_177 = None
        sub_178 = torch.ops.aten.sub.Tensor(clamp_min_221, 0.1)
        mul_624 = torch.ops.aten.mul.Tensor(sub_178, 2.0);  sub_178 = None
        add_355 = torch.ops.aten.add.Tensor(mul_623, mul_624);  mul_623 = mul_624 = None
        sigmoid_44 = torch.ops.aten.sigmoid.default(add_355);  add_355 = None
        mul_625 = torch.ops.aten.mul.Tensor(sigmoid_44, 0.25)
        add_356 = torch.ops.aten.add.Tensor(mul_625, 0.01);  mul_625 = None
        add_357 = torch.ops.aten.add.Tensor(clamp_min_219, add_356);  clamp_min_219 = add_356 = None
        add_358 = torch.ops.aten.add.Tensor(add_357, clamp_min_220)
        clamp_min_222 = torch.ops.aten.clamp_min.default(add_358, 1e-06);  add_358 = None
        div_89 = torch.ops.aten.div.Tensor(add_357, clamp_min_222);  clamp_min_222 = None
        mul_626 = torch.ops.aten.mul.Tensor(add_352, slice_5921);  slice_5921 = None
        mul_627 = torch.ops.aten.mul.Tensor(mul_626, sub_176);  mul_626 = sub_176 = None
        mul_628 = torch.ops.aten.mul.Tensor(mul_627, 0.02);  mul_627 = None
        add_359 = torch.ops.aten.add.Tensor(clamp_max_43, mul_628);  clamp_max_43 = mul_628 = None
        clamp_min_223 = torch.ops.aten.clamp_min.default(add_359, -8.0)
        clamp_max_44 = torch.ops.aten.clamp_max.default(clamp_min_223, 8.0);  clamp_min_223 = None
        exp_89 = torch.ops.aten.exp.default(clamp_max_44)
        sub_179 = torch.ops.aten.sub.Tensor(1.0, div_89)
        mul_629 = torch.ops.aten.mul.Tensor(sub_179, add_357);  sub_179 = None
        clamp_min_224 = torch.ops.aten.clamp_min.default(mul_629, 1e-06);  mul_629 = None
        slice_5927 = torch.ops.aten.slice.Tensor(slice_scatter_1162, 1, 44, 45)
        copy_396 = torch.ops.aten.copy.default(slice_5927, div_89);  slice_5927 = div_89 = None
        slice_scatter_1189 = torch.ops.aten.slice_scatter.default(slice_scatter_1162, copy_396, 1, 44, 45);  slice_scatter_1162 = copy_396 = None
        slice_5941 = torch.ops.aten.slice.Tensor(slice_scatter_1165, 1, 44, 45)
        copy_397 = torch.ops.aten.copy.default(slice_5941, div_88);  slice_5941 = None
        slice_scatter_1192 = torch.ops.aten.slice_scatter.default(slice_scatter_1165, copy_397, 1, 44, 45);  slice_scatter_1165 = copy_397 = None
        slice_5955 = torch.ops.aten.slice.Tensor(slice_scatter_1168, 1, 44, 45)
        copy_398 = torch.ops.aten.copy.default(slice_5955, sigmoid_44);  slice_5955 = None
        slice_scatter_1195 = torch.ops.aten.slice_scatter.default(slice_scatter_1168, copy_398, 1, 44, 45);  slice_scatter_1168 = copy_398 = None
        slice_5969 = torch.ops.aten.slice.Tensor(slice_scatter_1171, 1, 44, 45)
        copy_399 = torch.ops.aten.copy.default(slice_5969, clamp_min_220);  slice_5969 = None
        slice_scatter_1198 = torch.ops.aten.slice_scatter.default(slice_scatter_1171, copy_399, 1, 44, 45);  slice_scatter_1171 = copy_399 = None
        slice_5983 = torch.ops.aten.slice.Tensor(slice_scatter_1174, 1, 44, 45)
        copy_400 = torch.ops.aten.copy.default(slice_5983, exp_89);  slice_5983 = None
        slice_scatter_1201 = torch.ops.aten.slice_scatter.default(slice_scatter_1174, copy_400, 1, 44, 45);  slice_scatter_1174 = copy_400 = None
        slice_5997 = torch.ops.aten.slice.Tensor(slice_scatter_1177, 1, 44, 45)
        copy_401 = torch.ops.aten.copy.default(slice_5997, clamp_min_224);  slice_5997 = None
        slice_scatter_1204 = torch.ops.aten.slice_scatter.default(slice_scatter_1177, copy_401, 1, 44, 45);  slice_scatter_1177 = copy_401 = None
        slice_6011 = torch.ops.aten.slice.Tensor(slice_scatter_1180, 1, 44, 45)
        copy_402 = torch.ops.aten.copy.default(slice_6011, add_353);  slice_6011 = None
        slice_scatter_1207 = torch.ops.aten.slice_scatter.default(slice_scatter_1180, copy_402, 1, 44, 45);  slice_scatter_1180 = copy_402 = None
        slice_6025 = torch.ops.aten.slice.Tensor(slice_scatter_1183, 1, 44, 45)
        copy_403 = torch.ops.aten.copy.default(slice_6025, clamp_min_221);  slice_6025 = None
        slice_scatter_1210 = torch.ops.aten.slice_scatter.default(slice_scatter_1183, copy_403, 1, 44, 45);  slice_scatter_1183 = copy_403 = None
        slice_6039 = torch.ops.aten.slice.Tensor(slice_scatter_1186, 1, 44, 45)
        copy_404 = torch.ops.aten.copy.default(slice_6039, add_352);  slice_6039 = None
        slice_scatter_1213 = torch.ops.aten.slice_scatter.default(slice_scatter_1186, copy_404, 1, 44, 45);  slice_scatter_1186 = copy_404 = None
        clamp_min_225 = torch.ops.aten.clamp_min.default(exp_89, 1e-06)
        slice_6050 = torch.ops.aten.slice.Tensor(primals_1, 1, 45, 46)
        slice_6053 = torch.ops.aten.slice.Tensor(primals_3, 1, 45, 46)
        slice_6056 = torch.ops.aten.slice.Tensor(primals_4, 1, 45, 46)
        div_90 = torch.ops.aten.div.Tensor(slice_6050, clamp_min_225);  slice_6050 = None
        mul_630 = torch.ops.aten.mul.Tensor(add_352, 0.95)
        mul_631 = torch.ops.aten.mul.Tensor(slice_6053, 0.05);  slice_6053 = None
        add_360 = torch.ops.aten.add.Tensor(mul_630, mul_631);  mul_630 = mul_631 = None
        mul_632 = torch.ops.aten.mul.Tensor(add_353, 0.95);  add_353 = None
        mul_633 = torch.ops.aten.mul.Tensor(div_90, 0.05)
        add_361 = torch.ops.aten.add.Tensor(mul_632, mul_633);  mul_632 = mul_633 = None
        sub_180 = torch.ops.aten.sub.Tensor(div_90, 1.0)
        mul_634 = torch.ops.aten.mul.Tensor(clamp_min_221, 0.95);  clamp_min_221 = None
        mul_635 = torch.ops.aten.mul.Tensor(sub_180, sub_180)
        mul_636 = torch.ops.aten.mul.Tensor(mul_635, 0.05);  mul_635 = None
        add_362 = torch.ops.aten.add.Tensor(mul_634, mul_636);  mul_634 = mul_636 = None
        clamp_min_226 = torch.ops.aten.clamp_min.default(add_362, 0.0)
        sub_181 = torch.ops.aten.sub.Tensor(add_361, 1.5)
        mul_637 = torch.ops.aten.mul.Tensor(sub_181, 4.0);  sub_181 = None
        sub_182 = torch.ops.aten.sub.Tensor(clamp_min_226, 0.1)
        mul_638 = torch.ops.aten.mul.Tensor(sub_182, 2.0);  sub_182 = None
        add_363 = torch.ops.aten.add.Tensor(mul_637, mul_638);  mul_637 = mul_638 = None
        sigmoid_45 = torch.ops.aten.sigmoid.default(add_363);  add_363 = None
        mul_639 = torch.ops.aten.mul.Tensor(sigmoid_45, 0.25)
        add_364 = torch.ops.aten.add.Tensor(mul_639, 0.01);  mul_639 = None
        add_365 = torch.ops.aten.add.Tensor(clamp_min_224, add_364);  clamp_min_224 = add_364 = None
        add_366 = torch.ops.aten.add.Tensor(add_365, clamp_min_225)
        clamp_min_227 = torch.ops.aten.clamp_min.default(add_366, 1e-06);  add_366 = None
        div_91 = torch.ops.aten.div.Tensor(add_365, clamp_min_227);  clamp_min_227 = None
        mul_640 = torch.ops.aten.mul.Tensor(add_360, slice_6056);  slice_6056 = None
        mul_641 = torch.ops.aten.mul.Tensor(mul_640, sub_180);  mul_640 = sub_180 = None
        mul_642 = torch.ops.aten.mul.Tensor(mul_641, 0.02);  mul_641 = None
        add_367 = torch.ops.aten.add.Tensor(clamp_max_44, mul_642);  clamp_max_44 = mul_642 = None
        clamp_min_228 = torch.ops.aten.clamp_min.default(add_367, -8.0)
        clamp_max_45 = torch.ops.aten.clamp_max.default(clamp_min_228, 8.0);  clamp_min_228 = None
        exp_91 = torch.ops.aten.exp.default(clamp_max_45)
        sub_183 = torch.ops.aten.sub.Tensor(1.0, div_91)
        mul_643 = torch.ops.aten.mul.Tensor(sub_183, add_365);  sub_183 = None
        clamp_min_229 = torch.ops.aten.clamp_min.default(mul_643, 1e-06);  mul_643 = None
        slice_6062 = torch.ops.aten.slice.Tensor(slice_scatter_1189, 1, 45, 46)
        copy_405 = torch.ops.aten.copy.default(slice_6062, div_91);  slice_6062 = div_91 = None
        slice_scatter_1216 = torch.ops.aten.slice_scatter.default(slice_scatter_1189, copy_405, 1, 45, 46);  slice_scatter_1189 = copy_405 = None
        slice_6076 = torch.ops.aten.slice.Tensor(slice_scatter_1192, 1, 45, 46)
        copy_406 = torch.ops.aten.copy.default(slice_6076, div_90);  slice_6076 = None
        slice_scatter_1219 = torch.ops.aten.slice_scatter.default(slice_scatter_1192, copy_406, 1, 45, 46);  slice_scatter_1192 = copy_406 = None
        slice_6090 = torch.ops.aten.slice.Tensor(slice_scatter_1195, 1, 45, 46)
        copy_407 = torch.ops.aten.copy.default(slice_6090, sigmoid_45);  slice_6090 = None
        slice_scatter_1222 = torch.ops.aten.slice_scatter.default(slice_scatter_1195, copy_407, 1, 45, 46);  slice_scatter_1195 = copy_407 = None
        slice_6104 = torch.ops.aten.slice.Tensor(slice_scatter_1198, 1, 45, 46)
        copy_408 = torch.ops.aten.copy.default(slice_6104, clamp_min_225);  slice_6104 = None
        slice_scatter_1225 = torch.ops.aten.slice_scatter.default(slice_scatter_1198, copy_408, 1, 45, 46);  slice_scatter_1198 = copy_408 = None
        slice_6118 = torch.ops.aten.slice.Tensor(slice_scatter_1201, 1, 45, 46)
        copy_409 = torch.ops.aten.copy.default(slice_6118, exp_91);  slice_6118 = None
        slice_scatter_1228 = torch.ops.aten.slice_scatter.default(slice_scatter_1201, copy_409, 1, 45, 46);  slice_scatter_1201 = copy_409 = None
        slice_6132 = torch.ops.aten.slice.Tensor(slice_scatter_1204, 1, 45, 46)
        copy_410 = torch.ops.aten.copy.default(slice_6132, clamp_min_229);  slice_6132 = None
        slice_scatter_1231 = torch.ops.aten.slice_scatter.default(slice_scatter_1204, copy_410, 1, 45, 46);  slice_scatter_1204 = copy_410 = None
        slice_6146 = torch.ops.aten.slice.Tensor(slice_scatter_1207, 1, 45, 46)
        copy_411 = torch.ops.aten.copy.default(slice_6146, add_361);  slice_6146 = None
        slice_scatter_1234 = torch.ops.aten.slice_scatter.default(slice_scatter_1207, copy_411, 1, 45, 46);  slice_scatter_1207 = copy_411 = None
        slice_6160 = torch.ops.aten.slice.Tensor(slice_scatter_1210, 1, 45, 46)
        copy_412 = torch.ops.aten.copy.default(slice_6160, clamp_min_226);  slice_6160 = None
        slice_scatter_1237 = torch.ops.aten.slice_scatter.default(slice_scatter_1210, copy_412, 1, 45, 46);  slice_scatter_1210 = copy_412 = None
        slice_6174 = torch.ops.aten.slice.Tensor(slice_scatter_1213, 1, 45, 46)
        copy_413 = torch.ops.aten.copy.default(slice_6174, add_360);  slice_6174 = None
        slice_scatter_1240 = torch.ops.aten.slice_scatter.default(slice_scatter_1213, copy_413, 1, 45, 46);  slice_scatter_1213 = copy_413 = None
        clamp_min_230 = torch.ops.aten.clamp_min.default(exp_91, 1e-06)
        slice_6185 = torch.ops.aten.slice.Tensor(primals_1, 1, 46, 47)
        slice_6188 = torch.ops.aten.slice.Tensor(primals_3, 1, 46, 47)
        slice_6191 = torch.ops.aten.slice.Tensor(primals_4, 1, 46, 47)
        div_92 = torch.ops.aten.div.Tensor(slice_6185, clamp_min_230);  slice_6185 = None
        mul_644 = torch.ops.aten.mul.Tensor(add_360, 0.95)
        mul_645 = torch.ops.aten.mul.Tensor(slice_6188, 0.05);  slice_6188 = None
        add_368 = torch.ops.aten.add.Tensor(mul_644, mul_645);  mul_644 = mul_645 = None
        mul_646 = torch.ops.aten.mul.Tensor(add_361, 0.95);  add_361 = None
        mul_647 = torch.ops.aten.mul.Tensor(div_92, 0.05)
        add_369 = torch.ops.aten.add.Tensor(mul_646, mul_647);  mul_646 = mul_647 = None
        sub_184 = torch.ops.aten.sub.Tensor(div_92, 1.0)
        mul_648 = torch.ops.aten.mul.Tensor(clamp_min_226, 0.95);  clamp_min_226 = None
        mul_649 = torch.ops.aten.mul.Tensor(sub_184, sub_184)
        mul_650 = torch.ops.aten.mul.Tensor(mul_649, 0.05);  mul_649 = None
        add_370 = torch.ops.aten.add.Tensor(mul_648, mul_650);  mul_648 = mul_650 = None
        clamp_min_231 = torch.ops.aten.clamp_min.default(add_370, 0.0)
        sub_185 = torch.ops.aten.sub.Tensor(add_369, 1.5)
        mul_651 = torch.ops.aten.mul.Tensor(sub_185, 4.0);  sub_185 = None
        sub_186 = torch.ops.aten.sub.Tensor(clamp_min_231, 0.1)
        mul_652 = torch.ops.aten.mul.Tensor(sub_186, 2.0);  sub_186 = None
        add_371 = torch.ops.aten.add.Tensor(mul_651, mul_652);  mul_651 = mul_652 = None
        sigmoid_46 = torch.ops.aten.sigmoid.default(add_371);  add_371 = None
        mul_653 = torch.ops.aten.mul.Tensor(sigmoid_46, 0.25)
        add_372 = torch.ops.aten.add.Tensor(mul_653, 0.01);  mul_653 = None
        add_373 = torch.ops.aten.add.Tensor(clamp_min_229, add_372);  clamp_min_229 = add_372 = None
        add_374 = torch.ops.aten.add.Tensor(add_373, clamp_min_230)
        clamp_min_232 = torch.ops.aten.clamp_min.default(add_374, 1e-06);  add_374 = None
        div_93 = torch.ops.aten.div.Tensor(add_373, clamp_min_232);  clamp_min_232 = None
        mul_654 = torch.ops.aten.mul.Tensor(add_368, slice_6191);  slice_6191 = None
        mul_655 = torch.ops.aten.mul.Tensor(mul_654, sub_184);  mul_654 = sub_184 = None
        mul_656 = torch.ops.aten.mul.Tensor(mul_655, 0.02);  mul_655 = None
        add_375 = torch.ops.aten.add.Tensor(clamp_max_45, mul_656);  clamp_max_45 = mul_656 = None
        clamp_min_233 = torch.ops.aten.clamp_min.default(add_375, -8.0)
        clamp_max_46 = torch.ops.aten.clamp_max.default(clamp_min_233, 8.0);  clamp_min_233 = None
        exp_93 = torch.ops.aten.exp.default(clamp_max_46)
        sub_187 = torch.ops.aten.sub.Tensor(1.0, div_93)
        mul_657 = torch.ops.aten.mul.Tensor(sub_187, add_373);  sub_187 = None
        clamp_min_234 = torch.ops.aten.clamp_min.default(mul_657, 1e-06);  mul_657 = None
        slice_6197 = torch.ops.aten.slice.Tensor(slice_scatter_1216, 1, 46, 47)
        copy_414 = torch.ops.aten.copy.default(slice_6197, div_93);  slice_6197 = div_93 = None
        slice_scatter_1243 = torch.ops.aten.slice_scatter.default(slice_scatter_1216, copy_414, 1, 46, 47);  slice_scatter_1216 = copy_414 = None
        slice_6211 = torch.ops.aten.slice.Tensor(slice_scatter_1219, 1, 46, 47)
        copy_415 = torch.ops.aten.copy.default(slice_6211, div_92);  slice_6211 = None
        slice_scatter_1246 = torch.ops.aten.slice_scatter.default(slice_scatter_1219, copy_415, 1, 46, 47);  slice_scatter_1219 = copy_415 = None
        slice_6225 = torch.ops.aten.slice.Tensor(slice_scatter_1222, 1, 46, 47)
        copy_416 = torch.ops.aten.copy.default(slice_6225, sigmoid_46);  slice_6225 = None
        slice_scatter_1249 = torch.ops.aten.slice_scatter.default(slice_scatter_1222, copy_416, 1, 46, 47);  slice_scatter_1222 = copy_416 = None
        slice_6239 = torch.ops.aten.slice.Tensor(slice_scatter_1225, 1, 46, 47)
        copy_417 = torch.ops.aten.copy.default(slice_6239, clamp_min_230);  slice_6239 = None
        slice_scatter_1252 = torch.ops.aten.slice_scatter.default(slice_scatter_1225, copy_417, 1, 46, 47);  slice_scatter_1225 = copy_417 = None
        slice_6253 = torch.ops.aten.slice.Tensor(slice_scatter_1228, 1, 46, 47)
        copy_418 = torch.ops.aten.copy.default(slice_6253, exp_93);  slice_6253 = None
        slice_scatter_1255 = torch.ops.aten.slice_scatter.default(slice_scatter_1228, copy_418, 1, 46, 47);  slice_scatter_1228 = copy_418 = None
        slice_6267 = torch.ops.aten.slice.Tensor(slice_scatter_1231, 1, 46, 47)
        copy_419 = torch.ops.aten.copy.default(slice_6267, clamp_min_234);  slice_6267 = None
        slice_scatter_1258 = torch.ops.aten.slice_scatter.default(slice_scatter_1231, copy_419, 1, 46, 47);  slice_scatter_1231 = copy_419 = None
        slice_6281 = torch.ops.aten.slice.Tensor(slice_scatter_1234, 1, 46, 47)
        copy_420 = torch.ops.aten.copy.default(slice_6281, add_369);  slice_6281 = None
        slice_scatter_1261 = torch.ops.aten.slice_scatter.default(slice_scatter_1234, copy_420, 1, 46, 47);  slice_scatter_1234 = copy_420 = None
        slice_6295 = torch.ops.aten.slice.Tensor(slice_scatter_1237, 1, 46, 47)
        copy_421 = torch.ops.aten.copy.default(slice_6295, clamp_min_231);  slice_6295 = None
        slice_scatter_1264 = torch.ops.aten.slice_scatter.default(slice_scatter_1237, copy_421, 1, 46, 47);  slice_scatter_1237 = copy_421 = None
        slice_6309 = torch.ops.aten.slice.Tensor(slice_scatter_1240, 1, 46, 47)
        copy_422 = torch.ops.aten.copy.default(slice_6309, add_368);  slice_6309 = None
        slice_scatter_1267 = torch.ops.aten.slice_scatter.default(slice_scatter_1240, copy_422, 1, 46, 47);  slice_scatter_1240 = copy_422 = None
        clamp_min_235 = torch.ops.aten.clamp_min.default(exp_93, 1e-06)
        slice_6320 = torch.ops.aten.slice.Tensor(primals_1, 1, 47, 48)
        slice_6323 = torch.ops.aten.slice.Tensor(primals_3, 1, 47, 48)
        slice_6326 = torch.ops.aten.slice.Tensor(primals_4, 1, 47, 48)
        div_94 = torch.ops.aten.div.Tensor(slice_6320, clamp_min_235);  slice_6320 = None
        mul_658 = torch.ops.aten.mul.Tensor(add_368, 0.95)
        mul_659 = torch.ops.aten.mul.Tensor(slice_6323, 0.05);  slice_6323 = None
        add_376 = torch.ops.aten.add.Tensor(mul_658, mul_659);  mul_658 = mul_659 = None
        mul_660 = torch.ops.aten.mul.Tensor(add_369, 0.95);  add_369 = None
        mul_661 = torch.ops.aten.mul.Tensor(div_94, 0.05)
        add_377 = torch.ops.aten.add.Tensor(mul_660, mul_661);  mul_660 = mul_661 = None
        sub_188 = torch.ops.aten.sub.Tensor(div_94, 1.0)
        mul_662 = torch.ops.aten.mul.Tensor(clamp_min_231, 0.95);  clamp_min_231 = None
        mul_663 = torch.ops.aten.mul.Tensor(sub_188, sub_188)
        mul_664 = torch.ops.aten.mul.Tensor(mul_663, 0.05);  mul_663 = None
        add_378 = torch.ops.aten.add.Tensor(mul_662, mul_664);  mul_662 = mul_664 = None
        clamp_min_236 = torch.ops.aten.clamp_min.default(add_378, 0.0)
        sub_189 = torch.ops.aten.sub.Tensor(add_377, 1.5)
        mul_665 = torch.ops.aten.mul.Tensor(sub_189, 4.0);  sub_189 = None
        sub_190 = torch.ops.aten.sub.Tensor(clamp_min_236, 0.1)
        mul_666 = torch.ops.aten.mul.Tensor(sub_190, 2.0);  sub_190 = None
        add_379 = torch.ops.aten.add.Tensor(mul_665, mul_666);  mul_665 = mul_666 = None
        sigmoid_47 = torch.ops.aten.sigmoid.default(add_379);  add_379 = None
        mul_667 = torch.ops.aten.mul.Tensor(sigmoid_47, 0.25)
        add_380 = torch.ops.aten.add.Tensor(mul_667, 0.01);  mul_667 = None
        add_381 = torch.ops.aten.add.Tensor(clamp_min_234, add_380);  clamp_min_234 = add_380 = None
        add_382 = torch.ops.aten.add.Tensor(add_381, clamp_min_235)
        clamp_min_237 = torch.ops.aten.clamp_min.default(add_382, 1e-06);  add_382 = None
        div_95 = torch.ops.aten.div.Tensor(add_381, clamp_min_237);  clamp_min_237 = None
        mul_668 = torch.ops.aten.mul.Tensor(add_376, slice_6326);  slice_6326 = None
        mul_669 = torch.ops.aten.mul.Tensor(mul_668, sub_188);  mul_668 = sub_188 = None
        mul_670 = torch.ops.aten.mul.Tensor(mul_669, 0.02);  mul_669 = None
        add_383 = torch.ops.aten.add.Tensor(clamp_max_46, mul_670);  clamp_max_46 = mul_670 = None
        clamp_min_238 = torch.ops.aten.clamp_min.default(add_383, -8.0)
        clamp_max_47 = torch.ops.aten.clamp_max.default(clamp_min_238, 8.0);  clamp_min_238 = None
        exp_95 = torch.ops.aten.exp.default(clamp_max_47)
        sub_191 = torch.ops.aten.sub.Tensor(1.0, div_95)
        mul_671 = torch.ops.aten.mul.Tensor(sub_191, add_381);  sub_191 = None
        clamp_min_239 = torch.ops.aten.clamp_min.default(mul_671, 1e-06);  mul_671 = None
        slice_6332 = torch.ops.aten.slice.Tensor(slice_scatter_1243, 1, 47, 48)
        copy_423 = torch.ops.aten.copy.default(slice_6332, div_95);  slice_6332 = div_95 = None
        slice_scatter_1270 = torch.ops.aten.slice_scatter.default(slice_scatter_1243, copy_423, 1, 47, 48);  slice_scatter_1243 = copy_423 = None
        slice_6346 = torch.ops.aten.slice.Tensor(slice_scatter_1246, 1, 47, 48)
        copy_424 = torch.ops.aten.copy.default(slice_6346, div_94);  slice_6346 = None
        slice_scatter_1273 = torch.ops.aten.slice_scatter.default(slice_scatter_1246, copy_424, 1, 47, 48);  slice_scatter_1246 = copy_424 = None
        slice_6360 = torch.ops.aten.slice.Tensor(slice_scatter_1249, 1, 47, 48)
        copy_425 = torch.ops.aten.copy.default(slice_6360, sigmoid_47);  slice_6360 = None
        slice_scatter_1276 = torch.ops.aten.slice_scatter.default(slice_scatter_1249, copy_425, 1, 47, 48);  slice_scatter_1249 = copy_425 = None
        slice_6374 = torch.ops.aten.slice.Tensor(slice_scatter_1252, 1, 47, 48)
        copy_426 = torch.ops.aten.copy.default(slice_6374, clamp_min_235);  slice_6374 = None
        slice_scatter_1279 = torch.ops.aten.slice_scatter.default(slice_scatter_1252, copy_426, 1, 47, 48);  slice_scatter_1252 = copy_426 = None
        slice_6388 = torch.ops.aten.slice.Tensor(slice_scatter_1255, 1, 47, 48)
        copy_427 = torch.ops.aten.copy.default(slice_6388, exp_95);  slice_6388 = None
        slice_scatter_1282 = torch.ops.aten.slice_scatter.default(slice_scatter_1255, copy_427, 1, 47, 48);  slice_scatter_1255 = copy_427 = None
        slice_6402 = torch.ops.aten.slice.Tensor(slice_scatter_1258, 1, 47, 48)
        copy_428 = torch.ops.aten.copy.default(slice_6402, clamp_min_239);  slice_6402 = None
        slice_scatter_1285 = torch.ops.aten.slice_scatter.default(slice_scatter_1258, copy_428, 1, 47, 48);  slice_scatter_1258 = copy_428 = None
        slice_6416 = torch.ops.aten.slice.Tensor(slice_scatter_1261, 1, 47, 48)
        copy_429 = torch.ops.aten.copy.default(slice_6416, add_377);  slice_6416 = None
        slice_scatter_1288 = torch.ops.aten.slice_scatter.default(slice_scatter_1261, copy_429, 1, 47, 48);  slice_scatter_1261 = copy_429 = None
        slice_6430 = torch.ops.aten.slice.Tensor(slice_scatter_1264, 1, 47, 48)
        copy_430 = torch.ops.aten.copy.default(slice_6430, clamp_min_236);  slice_6430 = None
        slice_scatter_1291 = torch.ops.aten.slice_scatter.default(slice_scatter_1264, copy_430, 1, 47, 48);  slice_scatter_1264 = copy_430 = None
        slice_6444 = torch.ops.aten.slice.Tensor(slice_scatter_1267, 1, 47, 48)
        copy_431 = torch.ops.aten.copy.default(slice_6444, add_376);  slice_6444 = None
        slice_scatter_1294 = torch.ops.aten.slice_scatter.default(slice_scatter_1267, copy_431, 1, 47, 48);  slice_scatter_1267 = copy_431 = None
        clamp_min_240 = torch.ops.aten.clamp_min.default(exp_95, 1e-06)
        slice_6455 = torch.ops.aten.slice.Tensor(primals_1, 1, 48, 49)
        slice_6458 = torch.ops.aten.slice.Tensor(primals_3, 1, 48, 49)
        slice_6461 = torch.ops.aten.slice.Tensor(primals_4, 1, 48, 49)
        div_96 = torch.ops.aten.div.Tensor(slice_6455, clamp_min_240);  slice_6455 = None
        mul_672 = torch.ops.aten.mul.Tensor(add_376, 0.95)
        mul_673 = torch.ops.aten.mul.Tensor(slice_6458, 0.05);  slice_6458 = None
        add_384 = torch.ops.aten.add.Tensor(mul_672, mul_673);  mul_672 = mul_673 = None
        mul_674 = torch.ops.aten.mul.Tensor(add_377, 0.95);  add_377 = None
        mul_675 = torch.ops.aten.mul.Tensor(div_96, 0.05)
        add_385 = torch.ops.aten.add.Tensor(mul_674, mul_675);  mul_674 = mul_675 = None
        sub_192 = torch.ops.aten.sub.Tensor(div_96, 1.0)
        mul_676 = torch.ops.aten.mul.Tensor(clamp_min_236, 0.95);  clamp_min_236 = None
        mul_677 = torch.ops.aten.mul.Tensor(sub_192, sub_192)
        mul_678 = torch.ops.aten.mul.Tensor(mul_677, 0.05);  mul_677 = None
        add_386 = torch.ops.aten.add.Tensor(mul_676, mul_678);  mul_676 = mul_678 = None
        clamp_min_241 = torch.ops.aten.clamp_min.default(add_386, 0.0)
        sub_193 = torch.ops.aten.sub.Tensor(add_385, 1.5)
        mul_679 = torch.ops.aten.mul.Tensor(sub_193, 4.0);  sub_193 = None
        sub_194 = torch.ops.aten.sub.Tensor(clamp_min_241, 0.1)
        mul_680 = torch.ops.aten.mul.Tensor(sub_194, 2.0);  sub_194 = None
        add_387 = torch.ops.aten.add.Tensor(mul_679, mul_680);  mul_679 = mul_680 = None
        sigmoid_48 = torch.ops.aten.sigmoid.default(add_387);  add_387 = None
        mul_681 = torch.ops.aten.mul.Tensor(sigmoid_48, 0.25)
        add_388 = torch.ops.aten.add.Tensor(mul_681, 0.01);  mul_681 = None
        add_389 = torch.ops.aten.add.Tensor(clamp_min_239, add_388);  clamp_min_239 = add_388 = None
        add_390 = torch.ops.aten.add.Tensor(add_389, clamp_min_240)
        clamp_min_242 = torch.ops.aten.clamp_min.default(add_390, 1e-06);  add_390 = None
        div_97 = torch.ops.aten.div.Tensor(add_389, clamp_min_242);  clamp_min_242 = None
        mul_682 = torch.ops.aten.mul.Tensor(add_384, slice_6461);  slice_6461 = None
        mul_683 = torch.ops.aten.mul.Tensor(mul_682, sub_192);  mul_682 = sub_192 = None
        mul_684 = torch.ops.aten.mul.Tensor(mul_683, 0.02);  mul_683 = None
        add_391 = torch.ops.aten.add.Tensor(clamp_max_47, mul_684);  clamp_max_47 = mul_684 = None
        clamp_min_243 = torch.ops.aten.clamp_min.default(add_391, -8.0)
        clamp_max_48 = torch.ops.aten.clamp_max.default(clamp_min_243, 8.0);  clamp_min_243 = None
        exp_97 = torch.ops.aten.exp.default(clamp_max_48)
        sub_195 = torch.ops.aten.sub.Tensor(1.0, div_97)
        mul_685 = torch.ops.aten.mul.Tensor(sub_195, add_389);  sub_195 = None
        clamp_min_244 = torch.ops.aten.clamp_min.default(mul_685, 1e-06);  mul_685 = None
        slice_6467 = torch.ops.aten.slice.Tensor(slice_scatter_1270, 1, 48, 49)
        copy_432 = torch.ops.aten.copy.default(slice_6467, div_97);  slice_6467 = div_97 = None
        slice_scatter_1297 = torch.ops.aten.slice_scatter.default(slice_scatter_1270, copy_432, 1, 48, 49);  slice_scatter_1270 = copy_432 = None
        slice_6481 = torch.ops.aten.slice.Tensor(slice_scatter_1273, 1, 48, 49)
        copy_433 = torch.ops.aten.copy.default(slice_6481, div_96);  slice_6481 = None
        slice_scatter_1300 = torch.ops.aten.slice_scatter.default(slice_scatter_1273, copy_433, 1, 48, 49);  slice_scatter_1273 = copy_433 = None
        slice_6495 = torch.ops.aten.slice.Tensor(slice_scatter_1276, 1, 48, 49)
        copy_434 = torch.ops.aten.copy.default(slice_6495, sigmoid_48);  slice_6495 = None
        slice_scatter_1303 = torch.ops.aten.slice_scatter.default(slice_scatter_1276, copy_434, 1, 48, 49);  slice_scatter_1276 = copy_434 = None
        slice_6509 = torch.ops.aten.slice.Tensor(slice_scatter_1279, 1, 48, 49)
        copy_435 = torch.ops.aten.copy.default(slice_6509, clamp_min_240);  slice_6509 = None
        slice_scatter_1306 = torch.ops.aten.slice_scatter.default(slice_scatter_1279, copy_435, 1, 48, 49);  slice_scatter_1279 = copy_435 = None
        slice_6523 = torch.ops.aten.slice.Tensor(slice_scatter_1282, 1, 48, 49)
        copy_436 = torch.ops.aten.copy.default(slice_6523, exp_97);  slice_6523 = None
        slice_scatter_1309 = torch.ops.aten.slice_scatter.default(slice_scatter_1282, copy_436, 1, 48, 49);  slice_scatter_1282 = copy_436 = None
        slice_6537 = torch.ops.aten.slice.Tensor(slice_scatter_1285, 1, 48, 49)
        copy_437 = torch.ops.aten.copy.default(slice_6537, clamp_min_244);  slice_6537 = None
        slice_scatter_1312 = torch.ops.aten.slice_scatter.default(slice_scatter_1285, copy_437, 1, 48, 49);  slice_scatter_1285 = copy_437 = None
        slice_6551 = torch.ops.aten.slice.Tensor(slice_scatter_1288, 1, 48, 49)
        copy_438 = torch.ops.aten.copy.default(slice_6551, add_385);  slice_6551 = None
        slice_scatter_1315 = torch.ops.aten.slice_scatter.default(slice_scatter_1288, copy_438, 1, 48, 49);  slice_scatter_1288 = copy_438 = None
        slice_6565 = torch.ops.aten.slice.Tensor(slice_scatter_1291, 1, 48, 49)
        copy_439 = torch.ops.aten.copy.default(slice_6565, clamp_min_241);  slice_6565 = None
        slice_scatter_1318 = torch.ops.aten.slice_scatter.default(slice_scatter_1291, copy_439, 1, 48, 49);  slice_scatter_1291 = copy_439 = None
        slice_6579 = torch.ops.aten.slice.Tensor(slice_scatter_1294, 1, 48, 49)
        copy_440 = torch.ops.aten.copy.default(slice_6579, add_384);  slice_6579 = None
        slice_scatter_1321 = torch.ops.aten.slice_scatter.default(slice_scatter_1294, copy_440, 1, 48, 49);  slice_scatter_1294 = copy_440 = None
        clamp_min_245 = torch.ops.aten.clamp_min.default(exp_97, 1e-06)
        slice_6590 = torch.ops.aten.slice.Tensor(primals_1, 1, 49, 50)
        slice_6593 = torch.ops.aten.slice.Tensor(primals_3, 1, 49, 50)
        slice_6596 = torch.ops.aten.slice.Tensor(primals_4, 1, 49, 50)
        div_98 = torch.ops.aten.div.Tensor(slice_6590, clamp_min_245);  slice_6590 = None
        mul_686 = torch.ops.aten.mul.Tensor(add_384, 0.95)
        mul_687 = torch.ops.aten.mul.Tensor(slice_6593, 0.05);  slice_6593 = None
        add_392 = torch.ops.aten.add.Tensor(mul_686, mul_687);  mul_686 = mul_687 = None
        mul_688 = torch.ops.aten.mul.Tensor(add_385, 0.95);  add_385 = None
        mul_689 = torch.ops.aten.mul.Tensor(div_98, 0.05)
        add_393 = torch.ops.aten.add.Tensor(mul_688, mul_689);  mul_688 = mul_689 = None
        sub_196 = torch.ops.aten.sub.Tensor(div_98, 1.0)
        mul_690 = torch.ops.aten.mul.Tensor(clamp_min_241, 0.95);  clamp_min_241 = None
        mul_691 = torch.ops.aten.mul.Tensor(sub_196, sub_196)
        mul_692 = torch.ops.aten.mul.Tensor(mul_691, 0.05);  mul_691 = None
        add_394 = torch.ops.aten.add.Tensor(mul_690, mul_692);  mul_690 = mul_692 = None
        clamp_min_246 = torch.ops.aten.clamp_min.default(add_394, 0.0)
        sub_197 = torch.ops.aten.sub.Tensor(add_393, 1.5)
        mul_693 = torch.ops.aten.mul.Tensor(sub_197, 4.0);  sub_197 = None
        sub_198 = torch.ops.aten.sub.Tensor(clamp_min_246, 0.1)
        mul_694 = torch.ops.aten.mul.Tensor(sub_198, 2.0);  sub_198 = None
        add_395 = torch.ops.aten.add.Tensor(mul_693, mul_694);  mul_693 = mul_694 = None
        sigmoid_49 = torch.ops.aten.sigmoid.default(add_395);  add_395 = None
        mul_695 = torch.ops.aten.mul.Tensor(sigmoid_49, 0.25)
        add_396 = torch.ops.aten.add.Tensor(mul_695, 0.01);  mul_695 = None
        add_397 = torch.ops.aten.add.Tensor(clamp_min_244, add_396);  clamp_min_244 = add_396 = None
        add_398 = torch.ops.aten.add.Tensor(add_397, clamp_min_245)
        clamp_min_247 = torch.ops.aten.clamp_min.default(add_398, 1e-06);  add_398 = None
        div_99 = torch.ops.aten.div.Tensor(add_397, clamp_min_247);  clamp_min_247 = None
        mul_696 = torch.ops.aten.mul.Tensor(add_392, slice_6596);  slice_6596 = None
        mul_697 = torch.ops.aten.mul.Tensor(mul_696, sub_196);  mul_696 = sub_196 = None
        mul_698 = torch.ops.aten.mul.Tensor(mul_697, 0.02);  mul_697 = None
        add_399 = torch.ops.aten.add.Tensor(clamp_max_48, mul_698);  clamp_max_48 = mul_698 = None
        clamp_min_248 = torch.ops.aten.clamp_min.default(add_399, -8.0)
        clamp_max_49 = torch.ops.aten.clamp_max.default(clamp_min_248, 8.0);  clamp_min_248 = None
        exp_99 = torch.ops.aten.exp.default(clamp_max_49)
        sub_199 = torch.ops.aten.sub.Tensor(1.0, div_99)
        mul_699 = torch.ops.aten.mul.Tensor(sub_199, add_397);  sub_199 = None
        clamp_min_249 = torch.ops.aten.clamp_min.default(mul_699, 1e-06);  mul_699 = None
        slice_6602 = torch.ops.aten.slice.Tensor(slice_scatter_1297, 1, 49, 50)
        copy_441 = torch.ops.aten.copy.default(slice_6602, div_99);  slice_6602 = div_99 = None
        slice_scatter_1324 = torch.ops.aten.slice_scatter.default(slice_scatter_1297, copy_441, 1, 49, 50);  slice_scatter_1297 = copy_441 = None
        slice_6616 = torch.ops.aten.slice.Tensor(slice_scatter_1300, 1, 49, 50)
        copy_442 = torch.ops.aten.copy.default(slice_6616, div_98);  slice_6616 = None
        slice_scatter_1327 = torch.ops.aten.slice_scatter.default(slice_scatter_1300, copy_442, 1, 49, 50);  slice_scatter_1300 = copy_442 = None
        slice_6630 = torch.ops.aten.slice.Tensor(slice_scatter_1303, 1, 49, 50)
        copy_443 = torch.ops.aten.copy.default(slice_6630, sigmoid_49);  slice_6630 = None
        slice_scatter_1330 = torch.ops.aten.slice_scatter.default(slice_scatter_1303, copy_443, 1, 49, 50);  slice_scatter_1303 = copy_443 = None
        slice_6644 = torch.ops.aten.slice.Tensor(slice_scatter_1306, 1, 49, 50)
        copy_444 = torch.ops.aten.copy.default(slice_6644, clamp_min_245);  slice_6644 = None
        slice_scatter_1333 = torch.ops.aten.slice_scatter.default(slice_scatter_1306, copy_444, 1, 49, 50);  slice_scatter_1306 = copy_444 = None
        slice_6658 = torch.ops.aten.slice.Tensor(slice_scatter_1309, 1, 49, 50)
        copy_445 = torch.ops.aten.copy.default(slice_6658, exp_99);  slice_6658 = None
        slice_scatter_1336 = torch.ops.aten.slice_scatter.default(slice_scatter_1309, copy_445, 1, 49, 50);  slice_scatter_1309 = copy_445 = None
        slice_6672 = torch.ops.aten.slice.Tensor(slice_scatter_1312, 1, 49, 50)
        copy_446 = torch.ops.aten.copy.default(slice_6672, clamp_min_249);  slice_6672 = None
        slice_scatter_1339 = torch.ops.aten.slice_scatter.default(slice_scatter_1312, copy_446, 1, 49, 50);  slice_scatter_1312 = copy_446 = None
        slice_6686 = torch.ops.aten.slice.Tensor(slice_scatter_1315, 1, 49, 50)
        copy_447 = torch.ops.aten.copy.default(slice_6686, add_393);  slice_6686 = None
        slice_scatter_1342 = torch.ops.aten.slice_scatter.default(slice_scatter_1315, copy_447, 1, 49, 50);  slice_scatter_1315 = copy_447 = None
        slice_6700 = torch.ops.aten.slice.Tensor(slice_scatter_1318, 1, 49, 50)
        copy_448 = torch.ops.aten.copy.default(slice_6700, clamp_min_246);  slice_6700 = None
        slice_scatter_1345 = torch.ops.aten.slice_scatter.default(slice_scatter_1318, copy_448, 1, 49, 50);  slice_scatter_1318 = copy_448 = None
        slice_6714 = torch.ops.aten.slice.Tensor(slice_scatter_1321, 1, 49, 50)
        copy_449 = torch.ops.aten.copy.default(slice_6714, add_392);  slice_6714 = None
        slice_scatter_1348 = torch.ops.aten.slice_scatter.default(slice_scatter_1321, copy_449, 1, 49, 50);  slice_scatter_1321 = copy_449 = None
        clamp_min_250 = torch.ops.aten.clamp_min.default(exp_99, 1e-06)
        slice_6725 = torch.ops.aten.slice.Tensor(primals_1, 1, 50, 51)
        slice_6728 = torch.ops.aten.slice.Tensor(primals_3, 1, 50, 51)
        slice_6731 = torch.ops.aten.slice.Tensor(primals_4, 1, 50, 51)
        div_100 = torch.ops.aten.div.Tensor(slice_6725, clamp_min_250);  slice_6725 = None
        mul_700 = torch.ops.aten.mul.Tensor(add_392, 0.95)
        mul_701 = torch.ops.aten.mul.Tensor(slice_6728, 0.05);  slice_6728 = None
        add_400 = torch.ops.aten.add.Tensor(mul_700, mul_701);  mul_700 = mul_701 = None
        mul_702 = torch.ops.aten.mul.Tensor(add_393, 0.95);  add_393 = None
        mul_703 = torch.ops.aten.mul.Tensor(div_100, 0.05)
        add_401 = torch.ops.aten.add.Tensor(mul_702, mul_703);  mul_702 = mul_703 = None
        sub_200 = torch.ops.aten.sub.Tensor(div_100, 1.0)
        mul_704 = torch.ops.aten.mul.Tensor(clamp_min_246, 0.95);  clamp_min_246 = None
        mul_705 = torch.ops.aten.mul.Tensor(sub_200, sub_200)
        mul_706 = torch.ops.aten.mul.Tensor(mul_705, 0.05);  mul_705 = None
        add_402 = torch.ops.aten.add.Tensor(mul_704, mul_706);  mul_704 = mul_706 = None
        clamp_min_251 = torch.ops.aten.clamp_min.default(add_402, 0.0)
        sub_201 = torch.ops.aten.sub.Tensor(add_401, 1.5)
        mul_707 = torch.ops.aten.mul.Tensor(sub_201, 4.0);  sub_201 = None
        sub_202 = torch.ops.aten.sub.Tensor(clamp_min_251, 0.1)
        mul_708 = torch.ops.aten.mul.Tensor(sub_202, 2.0);  sub_202 = None
        add_403 = torch.ops.aten.add.Tensor(mul_707, mul_708);  mul_707 = mul_708 = None
        sigmoid_50 = torch.ops.aten.sigmoid.default(add_403);  add_403 = None
        mul_709 = torch.ops.aten.mul.Tensor(sigmoid_50, 0.25)
        add_404 = torch.ops.aten.add.Tensor(mul_709, 0.01);  mul_709 = None
        add_405 = torch.ops.aten.add.Tensor(clamp_min_249, add_404);  clamp_min_249 = add_404 = None
        add_406 = torch.ops.aten.add.Tensor(add_405, clamp_min_250)
        clamp_min_252 = torch.ops.aten.clamp_min.default(add_406, 1e-06);  add_406 = None
        div_101 = torch.ops.aten.div.Tensor(add_405, clamp_min_252);  clamp_min_252 = None
        mul_710 = torch.ops.aten.mul.Tensor(add_400, slice_6731);  slice_6731 = None
        mul_711 = torch.ops.aten.mul.Tensor(mul_710, sub_200);  mul_710 = sub_200 = None
        mul_712 = torch.ops.aten.mul.Tensor(mul_711, 0.02);  mul_711 = None
        add_407 = torch.ops.aten.add.Tensor(clamp_max_49, mul_712);  clamp_max_49 = mul_712 = None
        clamp_min_253 = torch.ops.aten.clamp_min.default(add_407, -8.0)
        clamp_max_50 = torch.ops.aten.clamp_max.default(clamp_min_253, 8.0);  clamp_min_253 = None
        exp_101 = torch.ops.aten.exp.default(clamp_max_50)
        sub_203 = torch.ops.aten.sub.Tensor(1.0, div_101)
        mul_713 = torch.ops.aten.mul.Tensor(sub_203, add_405);  sub_203 = None
        clamp_min_254 = torch.ops.aten.clamp_min.default(mul_713, 1e-06);  mul_713 = None
        slice_6737 = torch.ops.aten.slice.Tensor(slice_scatter_1324, 1, 50, 51)
        copy_450 = torch.ops.aten.copy.default(slice_6737, div_101);  slice_6737 = div_101 = None
        slice_scatter_1351 = torch.ops.aten.slice_scatter.default(slice_scatter_1324, copy_450, 1, 50, 51);  slice_scatter_1324 = copy_450 = None
        slice_6751 = torch.ops.aten.slice.Tensor(slice_scatter_1327, 1, 50, 51)
        copy_451 = torch.ops.aten.copy.default(slice_6751, div_100);  slice_6751 = None
        slice_scatter_1354 = torch.ops.aten.slice_scatter.default(slice_scatter_1327, copy_451, 1, 50, 51);  slice_scatter_1327 = copy_451 = None
        slice_6765 = torch.ops.aten.slice.Tensor(slice_scatter_1330, 1, 50, 51)
        copy_452 = torch.ops.aten.copy.default(slice_6765, sigmoid_50);  slice_6765 = None
        slice_scatter_1357 = torch.ops.aten.slice_scatter.default(slice_scatter_1330, copy_452, 1, 50, 51);  slice_scatter_1330 = copy_452 = None
        slice_6779 = torch.ops.aten.slice.Tensor(slice_scatter_1333, 1, 50, 51)
        copy_453 = torch.ops.aten.copy.default(slice_6779, clamp_min_250);  slice_6779 = None
        slice_scatter_1360 = torch.ops.aten.slice_scatter.default(slice_scatter_1333, copy_453, 1, 50, 51);  slice_scatter_1333 = copy_453 = None
        slice_6793 = torch.ops.aten.slice.Tensor(slice_scatter_1336, 1, 50, 51)
        copy_454 = torch.ops.aten.copy.default(slice_6793, exp_101);  slice_6793 = None
        slice_scatter_1363 = torch.ops.aten.slice_scatter.default(slice_scatter_1336, copy_454, 1, 50, 51);  slice_scatter_1336 = copy_454 = None
        slice_6807 = torch.ops.aten.slice.Tensor(slice_scatter_1339, 1, 50, 51)
        copy_455 = torch.ops.aten.copy.default(slice_6807, clamp_min_254);  slice_6807 = None
        slice_scatter_1366 = torch.ops.aten.slice_scatter.default(slice_scatter_1339, copy_455, 1, 50, 51);  slice_scatter_1339 = copy_455 = None
        slice_6821 = torch.ops.aten.slice.Tensor(slice_scatter_1342, 1, 50, 51)
        copy_456 = torch.ops.aten.copy.default(slice_6821, add_401);  slice_6821 = None
        slice_scatter_1369 = torch.ops.aten.slice_scatter.default(slice_scatter_1342, copy_456, 1, 50, 51);  slice_scatter_1342 = copy_456 = None
        slice_6835 = torch.ops.aten.slice.Tensor(slice_scatter_1345, 1, 50, 51)
        copy_457 = torch.ops.aten.copy.default(slice_6835, clamp_min_251);  slice_6835 = None
        slice_scatter_1372 = torch.ops.aten.slice_scatter.default(slice_scatter_1345, copy_457, 1, 50, 51);  slice_scatter_1345 = copy_457 = None
        slice_6849 = torch.ops.aten.slice.Tensor(slice_scatter_1348, 1, 50, 51)
        copy_458 = torch.ops.aten.copy.default(slice_6849, add_400);  slice_6849 = None
        slice_scatter_1375 = torch.ops.aten.slice_scatter.default(slice_scatter_1348, copy_458, 1, 50, 51);  slice_scatter_1348 = copy_458 = None
        clamp_min_255 = torch.ops.aten.clamp_min.default(exp_101, 1e-06)
        slice_6860 = torch.ops.aten.slice.Tensor(primals_1, 1, 51, 52)
        slice_6863 = torch.ops.aten.slice.Tensor(primals_3, 1, 51, 52)
        slice_6866 = torch.ops.aten.slice.Tensor(primals_4, 1, 51, 52)
        div_102 = torch.ops.aten.div.Tensor(slice_6860, clamp_min_255);  slice_6860 = None
        mul_714 = torch.ops.aten.mul.Tensor(add_400, 0.95)
        mul_715 = torch.ops.aten.mul.Tensor(slice_6863, 0.05);  slice_6863 = None
        add_408 = torch.ops.aten.add.Tensor(mul_714, mul_715);  mul_714 = mul_715 = None
        mul_716 = torch.ops.aten.mul.Tensor(add_401, 0.95);  add_401 = None
        mul_717 = torch.ops.aten.mul.Tensor(div_102, 0.05)
        add_409 = torch.ops.aten.add.Tensor(mul_716, mul_717);  mul_716 = mul_717 = None
        sub_204 = torch.ops.aten.sub.Tensor(div_102, 1.0)
        mul_718 = torch.ops.aten.mul.Tensor(clamp_min_251, 0.95);  clamp_min_251 = None
        mul_719 = torch.ops.aten.mul.Tensor(sub_204, sub_204)
        mul_720 = torch.ops.aten.mul.Tensor(mul_719, 0.05);  mul_719 = None
        add_410 = torch.ops.aten.add.Tensor(mul_718, mul_720);  mul_718 = mul_720 = None
        clamp_min_256 = torch.ops.aten.clamp_min.default(add_410, 0.0)
        sub_205 = torch.ops.aten.sub.Tensor(add_409, 1.5)
        mul_721 = torch.ops.aten.mul.Tensor(sub_205, 4.0);  sub_205 = None
        sub_206 = torch.ops.aten.sub.Tensor(clamp_min_256, 0.1)
        mul_722 = torch.ops.aten.mul.Tensor(sub_206, 2.0);  sub_206 = None
        add_411 = torch.ops.aten.add.Tensor(mul_721, mul_722);  mul_721 = mul_722 = None
        sigmoid_51 = torch.ops.aten.sigmoid.default(add_411);  add_411 = None
        mul_723 = torch.ops.aten.mul.Tensor(sigmoid_51, 0.25)
        add_412 = torch.ops.aten.add.Tensor(mul_723, 0.01);  mul_723 = None
        add_413 = torch.ops.aten.add.Tensor(clamp_min_254, add_412);  clamp_min_254 = add_412 = None
        add_414 = torch.ops.aten.add.Tensor(add_413, clamp_min_255)
        clamp_min_257 = torch.ops.aten.clamp_min.default(add_414, 1e-06);  add_414 = None
        div_103 = torch.ops.aten.div.Tensor(add_413, clamp_min_257);  clamp_min_257 = None
        mul_724 = torch.ops.aten.mul.Tensor(add_408, slice_6866);  slice_6866 = None
        mul_725 = torch.ops.aten.mul.Tensor(mul_724, sub_204);  mul_724 = sub_204 = None
        mul_726 = torch.ops.aten.mul.Tensor(mul_725, 0.02);  mul_725 = None
        add_415 = torch.ops.aten.add.Tensor(clamp_max_50, mul_726);  clamp_max_50 = mul_726 = None
        clamp_min_258 = torch.ops.aten.clamp_min.default(add_415, -8.0)
        clamp_max_51 = torch.ops.aten.clamp_max.default(clamp_min_258, 8.0);  clamp_min_258 = None
        exp_103 = torch.ops.aten.exp.default(clamp_max_51)
        sub_207 = torch.ops.aten.sub.Tensor(1.0, div_103)
        mul_727 = torch.ops.aten.mul.Tensor(sub_207, add_413);  sub_207 = None
        clamp_min_259 = torch.ops.aten.clamp_min.default(mul_727, 1e-06);  mul_727 = None
        slice_6872 = torch.ops.aten.slice.Tensor(slice_scatter_1351, 1, 51, 52)
        copy_459 = torch.ops.aten.copy.default(slice_6872, div_103);  slice_6872 = div_103 = None
        slice_scatter_1378 = torch.ops.aten.slice_scatter.default(slice_scatter_1351, copy_459, 1, 51, 52);  slice_scatter_1351 = copy_459 = None
        slice_6886 = torch.ops.aten.slice.Tensor(slice_scatter_1354, 1, 51, 52)
        copy_460 = torch.ops.aten.copy.default(slice_6886, div_102);  slice_6886 = None
        slice_scatter_1381 = torch.ops.aten.slice_scatter.default(slice_scatter_1354, copy_460, 1, 51, 52);  slice_scatter_1354 = copy_460 = None
        slice_6900 = torch.ops.aten.slice.Tensor(slice_scatter_1357, 1, 51, 52)
        copy_461 = torch.ops.aten.copy.default(slice_6900, sigmoid_51);  slice_6900 = None
        slice_scatter_1384 = torch.ops.aten.slice_scatter.default(slice_scatter_1357, copy_461, 1, 51, 52);  slice_scatter_1357 = copy_461 = None
        slice_6914 = torch.ops.aten.slice.Tensor(slice_scatter_1360, 1, 51, 52)
        copy_462 = torch.ops.aten.copy.default(slice_6914, clamp_min_255);  slice_6914 = None
        slice_scatter_1387 = torch.ops.aten.slice_scatter.default(slice_scatter_1360, copy_462, 1, 51, 52);  slice_scatter_1360 = copy_462 = None
        slice_6928 = torch.ops.aten.slice.Tensor(slice_scatter_1363, 1, 51, 52)
        copy_463 = torch.ops.aten.copy.default(slice_6928, exp_103);  slice_6928 = None
        slice_scatter_1390 = torch.ops.aten.slice_scatter.default(slice_scatter_1363, copy_463, 1, 51, 52);  slice_scatter_1363 = copy_463 = None
        slice_6942 = torch.ops.aten.slice.Tensor(slice_scatter_1366, 1, 51, 52)
        copy_464 = torch.ops.aten.copy.default(slice_6942, clamp_min_259);  slice_6942 = None
        slice_scatter_1393 = torch.ops.aten.slice_scatter.default(slice_scatter_1366, copy_464, 1, 51, 52);  slice_scatter_1366 = copy_464 = None
        slice_6956 = torch.ops.aten.slice.Tensor(slice_scatter_1369, 1, 51, 52)
        copy_465 = torch.ops.aten.copy.default(slice_6956, add_409);  slice_6956 = None
        slice_scatter_1396 = torch.ops.aten.slice_scatter.default(slice_scatter_1369, copy_465, 1, 51, 52);  slice_scatter_1369 = copy_465 = None
        slice_6970 = torch.ops.aten.slice.Tensor(slice_scatter_1372, 1, 51, 52)
        copy_466 = torch.ops.aten.copy.default(slice_6970, clamp_min_256);  slice_6970 = None
        slice_scatter_1399 = torch.ops.aten.slice_scatter.default(slice_scatter_1372, copy_466, 1, 51, 52);  slice_scatter_1372 = copy_466 = None
        slice_6984 = torch.ops.aten.slice.Tensor(slice_scatter_1375, 1, 51, 52)
        copy_467 = torch.ops.aten.copy.default(slice_6984, add_408);  slice_6984 = None
        slice_scatter_1402 = torch.ops.aten.slice_scatter.default(slice_scatter_1375, copy_467, 1, 51, 52);  slice_scatter_1375 = copy_467 = None
        clamp_min_260 = torch.ops.aten.clamp_min.default(exp_103, 1e-06)
        slice_6995 = torch.ops.aten.slice.Tensor(primals_1, 1, 52, 53)
        slice_6998 = torch.ops.aten.slice.Tensor(primals_3, 1, 52, 53)
        slice_7001 = torch.ops.aten.slice.Tensor(primals_4, 1, 52, 53)
        div_104 = torch.ops.aten.div.Tensor(slice_6995, clamp_min_260);  slice_6995 = None
        mul_728 = torch.ops.aten.mul.Tensor(add_408, 0.95)
        mul_729 = torch.ops.aten.mul.Tensor(slice_6998, 0.05);  slice_6998 = None
        add_416 = torch.ops.aten.add.Tensor(mul_728, mul_729);  mul_728 = mul_729 = None
        mul_730 = torch.ops.aten.mul.Tensor(add_409, 0.95);  add_409 = None
        mul_731 = torch.ops.aten.mul.Tensor(div_104, 0.05)
        add_417 = torch.ops.aten.add.Tensor(mul_730, mul_731);  mul_730 = mul_731 = None
        sub_208 = torch.ops.aten.sub.Tensor(div_104, 1.0)
        mul_732 = torch.ops.aten.mul.Tensor(clamp_min_256, 0.95);  clamp_min_256 = None
        mul_733 = torch.ops.aten.mul.Tensor(sub_208, sub_208)
        mul_734 = torch.ops.aten.mul.Tensor(mul_733, 0.05);  mul_733 = None
        add_418 = torch.ops.aten.add.Tensor(mul_732, mul_734);  mul_732 = mul_734 = None
        clamp_min_261 = torch.ops.aten.clamp_min.default(add_418, 0.0)
        sub_209 = torch.ops.aten.sub.Tensor(add_417, 1.5)
        mul_735 = torch.ops.aten.mul.Tensor(sub_209, 4.0);  sub_209 = None
        sub_210 = torch.ops.aten.sub.Tensor(clamp_min_261, 0.1)
        mul_736 = torch.ops.aten.mul.Tensor(sub_210, 2.0);  sub_210 = None
        add_419 = torch.ops.aten.add.Tensor(mul_735, mul_736);  mul_735 = mul_736 = None
        sigmoid_52 = torch.ops.aten.sigmoid.default(add_419);  add_419 = None
        mul_737 = torch.ops.aten.mul.Tensor(sigmoid_52, 0.25)
        add_420 = torch.ops.aten.add.Tensor(mul_737, 0.01);  mul_737 = None
        add_421 = torch.ops.aten.add.Tensor(clamp_min_259, add_420);  clamp_min_259 = add_420 = None
        add_422 = torch.ops.aten.add.Tensor(add_421, clamp_min_260)
        clamp_min_262 = torch.ops.aten.clamp_min.default(add_422, 1e-06);  add_422 = None
        div_105 = torch.ops.aten.div.Tensor(add_421, clamp_min_262);  clamp_min_262 = None
        mul_738 = torch.ops.aten.mul.Tensor(add_416, slice_7001);  slice_7001 = None
        mul_739 = torch.ops.aten.mul.Tensor(mul_738, sub_208);  mul_738 = sub_208 = None
        mul_740 = torch.ops.aten.mul.Tensor(mul_739, 0.02);  mul_739 = None
        add_423 = torch.ops.aten.add.Tensor(clamp_max_51, mul_740);  clamp_max_51 = mul_740 = None
        clamp_min_263 = torch.ops.aten.clamp_min.default(add_423, -8.0)
        clamp_max_52 = torch.ops.aten.clamp_max.default(clamp_min_263, 8.0);  clamp_min_263 = None
        exp_105 = torch.ops.aten.exp.default(clamp_max_52)
        sub_211 = torch.ops.aten.sub.Tensor(1.0, div_105)
        mul_741 = torch.ops.aten.mul.Tensor(sub_211, add_421);  sub_211 = None
        clamp_min_264 = torch.ops.aten.clamp_min.default(mul_741, 1e-06);  mul_741 = None
        slice_7007 = torch.ops.aten.slice.Tensor(slice_scatter_1378, 1, 52, 53)
        copy_468 = torch.ops.aten.copy.default(slice_7007, div_105);  slice_7007 = div_105 = None
        slice_scatter_1405 = torch.ops.aten.slice_scatter.default(slice_scatter_1378, copy_468, 1, 52, 53);  slice_scatter_1378 = copy_468 = None
        slice_7021 = torch.ops.aten.slice.Tensor(slice_scatter_1381, 1, 52, 53)
        copy_469 = torch.ops.aten.copy.default(slice_7021, div_104);  slice_7021 = None
        slice_scatter_1408 = torch.ops.aten.slice_scatter.default(slice_scatter_1381, copy_469, 1, 52, 53);  slice_scatter_1381 = copy_469 = None
        slice_7035 = torch.ops.aten.slice.Tensor(slice_scatter_1384, 1, 52, 53)
        copy_470 = torch.ops.aten.copy.default(slice_7035, sigmoid_52);  slice_7035 = None
        slice_scatter_1411 = torch.ops.aten.slice_scatter.default(slice_scatter_1384, copy_470, 1, 52, 53);  slice_scatter_1384 = copy_470 = None
        slice_7049 = torch.ops.aten.slice.Tensor(slice_scatter_1387, 1, 52, 53)
        copy_471 = torch.ops.aten.copy.default(slice_7049, clamp_min_260);  slice_7049 = None
        slice_scatter_1414 = torch.ops.aten.slice_scatter.default(slice_scatter_1387, copy_471, 1, 52, 53);  slice_scatter_1387 = copy_471 = None
        slice_7063 = torch.ops.aten.slice.Tensor(slice_scatter_1390, 1, 52, 53)
        copy_472 = torch.ops.aten.copy.default(slice_7063, exp_105);  slice_7063 = None
        slice_scatter_1417 = torch.ops.aten.slice_scatter.default(slice_scatter_1390, copy_472, 1, 52, 53);  slice_scatter_1390 = copy_472 = None
        slice_7077 = torch.ops.aten.slice.Tensor(slice_scatter_1393, 1, 52, 53)
        copy_473 = torch.ops.aten.copy.default(slice_7077, clamp_min_264);  slice_7077 = None
        slice_scatter_1420 = torch.ops.aten.slice_scatter.default(slice_scatter_1393, copy_473, 1, 52, 53);  slice_scatter_1393 = copy_473 = None
        slice_7091 = torch.ops.aten.slice.Tensor(slice_scatter_1396, 1, 52, 53)
        copy_474 = torch.ops.aten.copy.default(slice_7091, add_417);  slice_7091 = None
        slice_scatter_1423 = torch.ops.aten.slice_scatter.default(slice_scatter_1396, copy_474, 1, 52, 53);  slice_scatter_1396 = copy_474 = None
        slice_7105 = torch.ops.aten.slice.Tensor(slice_scatter_1399, 1, 52, 53)
        copy_475 = torch.ops.aten.copy.default(slice_7105, clamp_min_261);  slice_7105 = None
        slice_scatter_1426 = torch.ops.aten.slice_scatter.default(slice_scatter_1399, copy_475, 1, 52, 53);  slice_scatter_1399 = copy_475 = None
        slice_7119 = torch.ops.aten.slice.Tensor(slice_scatter_1402, 1, 52, 53)
        copy_476 = torch.ops.aten.copy.default(slice_7119, add_416);  slice_7119 = None
        slice_scatter_1429 = torch.ops.aten.slice_scatter.default(slice_scatter_1402, copy_476, 1, 52, 53);  slice_scatter_1402 = copy_476 = None
        clamp_min_265 = torch.ops.aten.clamp_min.default(exp_105, 1e-06)
        slice_7130 = torch.ops.aten.slice.Tensor(primals_1, 1, 53, 54)
        slice_7133 = torch.ops.aten.slice.Tensor(primals_3, 1, 53, 54)
        slice_7136 = torch.ops.aten.slice.Tensor(primals_4, 1, 53, 54)
        div_106 = torch.ops.aten.div.Tensor(slice_7130, clamp_min_265);  slice_7130 = None
        mul_742 = torch.ops.aten.mul.Tensor(add_416, 0.95)
        mul_743 = torch.ops.aten.mul.Tensor(slice_7133, 0.05);  slice_7133 = None
        add_424 = torch.ops.aten.add.Tensor(mul_742, mul_743);  mul_742 = mul_743 = None
        mul_744 = torch.ops.aten.mul.Tensor(add_417, 0.95);  add_417 = None
        mul_745 = torch.ops.aten.mul.Tensor(div_106, 0.05)
        add_425 = torch.ops.aten.add.Tensor(mul_744, mul_745);  mul_744 = mul_745 = None
        sub_212 = torch.ops.aten.sub.Tensor(div_106, 1.0)
        mul_746 = torch.ops.aten.mul.Tensor(clamp_min_261, 0.95);  clamp_min_261 = None
        mul_747 = torch.ops.aten.mul.Tensor(sub_212, sub_212)
        mul_748 = torch.ops.aten.mul.Tensor(mul_747, 0.05);  mul_747 = None
        add_426 = torch.ops.aten.add.Tensor(mul_746, mul_748);  mul_746 = mul_748 = None
        clamp_min_266 = torch.ops.aten.clamp_min.default(add_426, 0.0)
        sub_213 = torch.ops.aten.sub.Tensor(add_425, 1.5)
        mul_749 = torch.ops.aten.mul.Tensor(sub_213, 4.0);  sub_213 = None
        sub_214 = torch.ops.aten.sub.Tensor(clamp_min_266, 0.1)
        mul_750 = torch.ops.aten.mul.Tensor(sub_214, 2.0);  sub_214 = None
        add_427 = torch.ops.aten.add.Tensor(mul_749, mul_750);  mul_749 = mul_750 = None
        sigmoid_53 = torch.ops.aten.sigmoid.default(add_427);  add_427 = None
        mul_751 = torch.ops.aten.mul.Tensor(sigmoid_53, 0.25)
        add_428 = torch.ops.aten.add.Tensor(mul_751, 0.01);  mul_751 = None
        add_429 = torch.ops.aten.add.Tensor(clamp_min_264, add_428);  clamp_min_264 = add_428 = None
        add_430 = torch.ops.aten.add.Tensor(add_429, clamp_min_265)
        clamp_min_267 = torch.ops.aten.clamp_min.default(add_430, 1e-06);  add_430 = None
        div_107 = torch.ops.aten.div.Tensor(add_429, clamp_min_267);  clamp_min_267 = None
        mul_752 = torch.ops.aten.mul.Tensor(add_424, slice_7136);  slice_7136 = None
        mul_753 = torch.ops.aten.mul.Tensor(mul_752, sub_212);  mul_752 = sub_212 = None
        mul_754 = torch.ops.aten.mul.Tensor(mul_753, 0.02);  mul_753 = None
        add_431 = torch.ops.aten.add.Tensor(clamp_max_52, mul_754);  clamp_max_52 = mul_754 = None
        clamp_min_268 = torch.ops.aten.clamp_min.default(add_431, -8.0)
        clamp_max_53 = torch.ops.aten.clamp_max.default(clamp_min_268, 8.0);  clamp_min_268 = None
        exp_107 = torch.ops.aten.exp.default(clamp_max_53)
        sub_215 = torch.ops.aten.sub.Tensor(1.0, div_107)
        mul_755 = torch.ops.aten.mul.Tensor(sub_215, add_429);  sub_215 = None
        clamp_min_269 = torch.ops.aten.clamp_min.default(mul_755, 1e-06);  mul_755 = None
        slice_7142 = torch.ops.aten.slice.Tensor(slice_scatter_1405, 1, 53, 54)
        copy_477 = torch.ops.aten.copy.default(slice_7142, div_107);  slice_7142 = div_107 = None
        slice_scatter_1432 = torch.ops.aten.slice_scatter.default(slice_scatter_1405, copy_477, 1, 53, 54);  slice_scatter_1405 = copy_477 = None
        slice_7156 = torch.ops.aten.slice.Tensor(slice_scatter_1408, 1, 53, 54)
        copy_478 = torch.ops.aten.copy.default(slice_7156, div_106);  slice_7156 = None
        slice_scatter_1435 = torch.ops.aten.slice_scatter.default(slice_scatter_1408, copy_478, 1, 53, 54);  slice_scatter_1408 = copy_478 = None
        slice_7170 = torch.ops.aten.slice.Tensor(slice_scatter_1411, 1, 53, 54)
        copy_479 = torch.ops.aten.copy.default(slice_7170, sigmoid_53);  slice_7170 = None
        slice_scatter_1438 = torch.ops.aten.slice_scatter.default(slice_scatter_1411, copy_479, 1, 53, 54);  slice_scatter_1411 = copy_479 = None
        slice_7184 = torch.ops.aten.slice.Tensor(slice_scatter_1414, 1, 53, 54)
        copy_480 = torch.ops.aten.copy.default(slice_7184, clamp_min_265);  slice_7184 = None
        slice_scatter_1441 = torch.ops.aten.slice_scatter.default(slice_scatter_1414, copy_480, 1, 53, 54);  slice_scatter_1414 = copy_480 = None
        slice_7198 = torch.ops.aten.slice.Tensor(slice_scatter_1417, 1, 53, 54)
        copy_481 = torch.ops.aten.copy.default(slice_7198, exp_107);  slice_7198 = None
        slice_scatter_1444 = torch.ops.aten.slice_scatter.default(slice_scatter_1417, copy_481, 1, 53, 54);  slice_scatter_1417 = copy_481 = None
        slice_7212 = torch.ops.aten.slice.Tensor(slice_scatter_1420, 1, 53, 54)
        copy_482 = torch.ops.aten.copy.default(slice_7212, clamp_min_269);  slice_7212 = None
        slice_scatter_1447 = torch.ops.aten.slice_scatter.default(slice_scatter_1420, copy_482, 1, 53, 54);  slice_scatter_1420 = copy_482 = None
        slice_7226 = torch.ops.aten.slice.Tensor(slice_scatter_1423, 1, 53, 54)
        copy_483 = torch.ops.aten.copy.default(slice_7226, add_425);  slice_7226 = None
        slice_scatter_1450 = torch.ops.aten.slice_scatter.default(slice_scatter_1423, copy_483, 1, 53, 54);  slice_scatter_1423 = copy_483 = None
        slice_7240 = torch.ops.aten.slice.Tensor(slice_scatter_1426, 1, 53, 54)
        copy_484 = torch.ops.aten.copy.default(slice_7240, clamp_min_266);  slice_7240 = None
        slice_scatter_1453 = torch.ops.aten.slice_scatter.default(slice_scatter_1426, copy_484, 1, 53, 54);  slice_scatter_1426 = copy_484 = None
        slice_7254 = torch.ops.aten.slice.Tensor(slice_scatter_1429, 1, 53, 54)
        copy_485 = torch.ops.aten.copy.default(slice_7254, add_424);  slice_7254 = None
        slice_scatter_1456 = torch.ops.aten.slice_scatter.default(slice_scatter_1429, copy_485, 1, 53, 54);  slice_scatter_1429 = copy_485 = None
        clamp_min_270 = torch.ops.aten.clamp_min.default(exp_107, 1e-06)
        slice_7265 = torch.ops.aten.slice.Tensor(primals_1, 1, 54, 55)
        slice_7268 = torch.ops.aten.slice.Tensor(primals_3, 1, 54, 55)
        slice_7271 = torch.ops.aten.slice.Tensor(primals_4, 1, 54, 55)
        div_108 = torch.ops.aten.div.Tensor(slice_7265, clamp_min_270);  slice_7265 = None
        mul_756 = torch.ops.aten.mul.Tensor(add_424, 0.95)
        mul_757 = torch.ops.aten.mul.Tensor(slice_7268, 0.05);  slice_7268 = None
        add_432 = torch.ops.aten.add.Tensor(mul_756, mul_757);  mul_756 = mul_757 = None
        mul_758 = torch.ops.aten.mul.Tensor(add_425, 0.95);  add_425 = None
        mul_759 = torch.ops.aten.mul.Tensor(div_108, 0.05)
        add_433 = torch.ops.aten.add.Tensor(mul_758, mul_759);  mul_758 = mul_759 = None
        sub_216 = torch.ops.aten.sub.Tensor(div_108, 1.0)
        mul_760 = torch.ops.aten.mul.Tensor(clamp_min_266, 0.95);  clamp_min_266 = None
        mul_761 = torch.ops.aten.mul.Tensor(sub_216, sub_216)
        mul_762 = torch.ops.aten.mul.Tensor(mul_761, 0.05);  mul_761 = None
        add_434 = torch.ops.aten.add.Tensor(mul_760, mul_762);  mul_760 = mul_762 = None
        clamp_min_271 = torch.ops.aten.clamp_min.default(add_434, 0.0)
        sub_217 = torch.ops.aten.sub.Tensor(add_433, 1.5)
        mul_763 = torch.ops.aten.mul.Tensor(sub_217, 4.0);  sub_217 = None
        sub_218 = torch.ops.aten.sub.Tensor(clamp_min_271, 0.1)
        mul_764 = torch.ops.aten.mul.Tensor(sub_218, 2.0);  sub_218 = None
        add_435 = torch.ops.aten.add.Tensor(mul_763, mul_764);  mul_763 = mul_764 = None
        sigmoid_54 = torch.ops.aten.sigmoid.default(add_435);  add_435 = None
        mul_765 = torch.ops.aten.mul.Tensor(sigmoid_54, 0.25)
        add_436 = torch.ops.aten.add.Tensor(mul_765, 0.01);  mul_765 = None
        add_437 = torch.ops.aten.add.Tensor(clamp_min_269, add_436);  clamp_min_269 = add_436 = None
        add_438 = torch.ops.aten.add.Tensor(add_437, clamp_min_270)
        clamp_min_272 = torch.ops.aten.clamp_min.default(add_438, 1e-06);  add_438 = None
        div_109 = torch.ops.aten.div.Tensor(add_437, clamp_min_272);  clamp_min_272 = None
        mul_766 = torch.ops.aten.mul.Tensor(add_432, slice_7271);  slice_7271 = None
        mul_767 = torch.ops.aten.mul.Tensor(mul_766, sub_216);  mul_766 = sub_216 = None
        mul_768 = torch.ops.aten.mul.Tensor(mul_767, 0.02);  mul_767 = None
        add_439 = torch.ops.aten.add.Tensor(clamp_max_53, mul_768);  clamp_max_53 = mul_768 = None
        clamp_min_273 = torch.ops.aten.clamp_min.default(add_439, -8.0)
        clamp_max_54 = torch.ops.aten.clamp_max.default(clamp_min_273, 8.0);  clamp_min_273 = None
        exp_109 = torch.ops.aten.exp.default(clamp_max_54)
        sub_219 = torch.ops.aten.sub.Tensor(1.0, div_109)
        mul_769 = torch.ops.aten.mul.Tensor(sub_219, add_437);  sub_219 = None
        clamp_min_274 = torch.ops.aten.clamp_min.default(mul_769, 1e-06);  mul_769 = None
        slice_7277 = torch.ops.aten.slice.Tensor(slice_scatter_1432, 1, 54, 55)
        copy_486 = torch.ops.aten.copy.default(slice_7277, div_109);  slice_7277 = div_109 = None
        slice_scatter_1459 = torch.ops.aten.slice_scatter.default(slice_scatter_1432, copy_486, 1, 54, 55);  slice_scatter_1432 = copy_486 = None
        slice_7291 = torch.ops.aten.slice.Tensor(slice_scatter_1435, 1, 54, 55)
        copy_487 = torch.ops.aten.copy.default(slice_7291, div_108);  slice_7291 = None
        slice_scatter_1462 = torch.ops.aten.slice_scatter.default(slice_scatter_1435, copy_487, 1, 54, 55);  slice_scatter_1435 = copy_487 = None
        slice_7305 = torch.ops.aten.slice.Tensor(slice_scatter_1438, 1, 54, 55)
        copy_488 = torch.ops.aten.copy.default(slice_7305, sigmoid_54);  slice_7305 = None
        slice_scatter_1465 = torch.ops.aten.slice_scatter.default(slice_scatter_1438, copy_488, 1, 54, 55);  slice_scatter_1438 = copy_488 = None
        slice_7319 = torch.ops.aten.slice.Tensor(slice_scatter_1441, 1, 54, 55)
        copy_489 = torch.ops.aten.copy.default(slice_7319, clamp_min_270);  slice_7319 = None
        slice_scatter_1468 = torch.ops.aten.slice_scatter.default(slice_scatter_1441, copy_489, 1, 54, 55);  slice_scatter_1441 = copy_489 = None
        slice_7333 = torch.ops.aten.slice.Tensor(slice_scatter_1444, 1, 54, 55)
        copy_490 = torch.ops.aten.copy.default(slice_7333, exp_109);  slice_7333 = None
        slice_scatter_1471 = torch.ops.aten.slice_scatter.default(slice_scatter_1444, copy_490, 1, 54, 55);  slice_scatter_1444 = copy_490 = None
        slice_7347 = torch.ops.aten.slice.Tensor(slice_scatter_1447, 1, 54, 55)
        copy_491 = torch.ops.aten.copy.default(slice_7347, clamp_min_274);  slice_7347 = None
        slice_scatter_1474 = torch.ops.aten.slice_scatter.default(slice_scatter_1447, copy_491, 1, 54, 55);  slice_scatter_1447 = copy_491 = None
        slice_7361 = torch.ops.aten.slice.Tensor(slice_scatter_1450, 1, 54, 55)
        copy_492 = torch.ops.aten.copy.default(slice_7361, add_433);  slice_7361 = None
        slice_scatter_1477 = torch.ops.aten.slice_scatter.default(slice_scatter_1450, copy_492, 1, 54, 55);  slice_scatter_1450 = copy_492 = None
        slice_7375 = torch.ops.aten.slice.Tensor(slice_scatter_1453, 1, 54, 55)
        copy_493 = torch.ops.aten.copy.default(slice_7375, clamp_min_271);  slice_7375 = None
        slice_scatter_1480 = torch.ops.aten.slice_scatter.default(slice_scatter_1453, copy_493, 1, 54, 55);  slice_scatter_1453 = copy_493 = None
        slice_7389 = torch.ops.aten.slice.Tensor(slice_scatter_1456, 1, 54, 55)
        copy_494 = torch.ops.aten.copy.default(slice_7389, add_432);  slice_7389 = None
        slice_scatter_1483 = torch.ops.aten.slice_scatter.default(slice_scatter_1456, copy_494, 1, 54, 55);  slice_scatter_1456 = copy_494 = None
        clamp_min_275 = torch.ops.aten.clamp_min.default(exp_109, 1e-06)
        slice_7400 = torch.ops.aten.slice.Tensor(primals_1, 1, 55, 56)
        slice_7403 = torch.ops.aten.slice.Tensor(primals_3, 1, 55, 56)
        slice_7406 = torch.ops.aten.slice.Tensor(primals_4, 1, 55, 56)
        div_110 = torch.ops.aten.div.Tensor(slice_7400, clamp_min_275);  slice_7400 = None
        mul_770 = torch.ops.aten.mul.Tensor(add_432, 0.95)
        mul_771 = torch.ops.aten.mul.Tensor(slice_7403, 0.05);  slice_7403 = None
        add_440 = torch.ops.aten.add.Tensor(mul_770, mul_771);  mul_770 = mul_771 = None
        mul_772 = torch.ops.aten.mul.Tensor(add_433, 0.95);  add_433 = None
        mul_773 = torch.ops.aten.mul.Tensor(div_110, 0.05)
        add_441 = torch.ops.aten.add.Tensor(mul_772, mul_773);  mul_772 = mul_773 = None
        sub_220 = torch.ops.aten.sub.Tensor(div_110, 1.0)
        mul_774 = torch.ops.aten.mul.Tensor(clamp_min_271, 0.95);  clamp_min_271 = None
        mul_775 = torch.ops.aten.mul.Tensor(sub_220, sub_220)
        mul_776 = torch.ops.aten.mul.Tensor(mul_775, 0.05);  mul_775 = None
        add_442 = torch.ops.aten.add.Tensor(mul_774, mul_776);  mul_774 = mul_776 = None
        clamp_min_276 = torch.ops.aten.clamp_min.default(add_442, 0.0)
        sub_221 = torch.ops.aten.sub.Tensor(add_441, 1.5)
        mul_777 = torch.ops.aten.mul.Tensor(sub_221, 4.0);  sub_221 = None
        sub_222 = torch.ops.aten.sub.Tensor(clamp_min_276, 0.1)
        mul_778 = torch.ops.aten.mul.Tensor(sub_222, 2.0);  sub_222 = None
        add_443 = torch.ops.aten.add.Tensor(mul_777, mul_778);  mul_777 = mul_778 = None
        sigmoid_55 = torch.ops.aten.sigmoid.default(add_443);  add_443 = None
        mul_779 = torch.ops.aten.mul.Tensor(sigmoid_55, 0.25)
        add_444 = torch.ops.aten.add.Tensor(mul_779, 0.01);  mul_779 = None
        add_445 = torch.ops.aten.add.Tensor(clamp_min_274, add_444);  clamp_min_274 = add_444 = None
        add_446 = torch.ops.aten.add.Tensor(add_445, clamp_min_275)
        clamp_min_277 = torch.ops.aten.clamp_min.default(add_446, 1e-06);  add_446 = None
        div_111 = torch.ops.aten.div.Tensor(add_445, clamp_min_277);  clamp_min_277 = None
        mul_780 = torch.ops.aten.mul.Tensor(add_440, slice_7406);  slice_7406 = None
        mul_781 = torch.ops.aten.mul.Tensor(mul_780, sub_220);  mul_780 = sub_220 = None
        mul_782 = torch.ops.aten.mul.Tensor(mul_781, 0.02);  mul_781 = None
        add_447 = torch.ops.aten.add.Tensor(clamp_max_54, mul_782);  clamp_max_54 = mul_782 = None
        clamp_min_278 = torch.ops.aten.clamp_min.default(add_447, -8.0)
        clamp_max_55 = torch.ops.aten.clamp_max.default(clamp_min_278, 8.0);  clamp_min_278 = None
        exp_111 = torch.ops.aten.exp.default(clamp_max_55)
        sub_223 = torch.ops.aten.sub.Tensor(1.0, div_111)
        mul_783 = torch.ops.aten.mul.Tensor(sub_223, add_445);  sub_223 = None
        clamp_min_279 = torch.ops.aten.clamp_min.default(mul_783, 1e-06);  mul_783 = None
        slice_7412 = torch.ops.aten.slice.Tensor(slice_scatter_1459, 1, 55, 56)
        copy_495 = torch.ops.aten.copy.default(slice_7412, div_111);  slice_7412 = div_111 = None
        slice_scatter_1486 = torch.ops.aten.slice_scatter.default(slice_scatter_1459, copy_495, 1, 55, 56);  slice_scatter_1459 = copy_495 = None
        slice_7426 = torch.ops.aten.slice.Tensor(slice_scatter_1462, 1, 55, 56)
        copy_496 = torch.ops.aten.copy.default(slice_7426, div_110);  slice_7426 = None
        slice_scatter_1489 = torch.ops.aten.slice_scatter.default(slice_scatter_1462, copy_496, 1, 55, 56);  slice_scatter_1462 = copy_496 = None
        slice_7440 = torch.ops.aten.slice.Tensor(slice_scatter_1465, 1, 55, 56)
        copy_497 = torch.ops.aten.copy.default(slice_7440, sigmoid_55);  slice_7440 = None
        slice_scatter_1492 = torch.ops.aten.slice_scatter.default(slice_scatter_1465, copy_497, 1, 55, 56);  slice_scatter_1465 = copy_497 = None
        slice_7454 = torch.ops.aten.slice.Tensor(slice_scatter_1468, 1, 55, 56)
        copy_498 = torch.ops.aten.copy.default(slice_7454, clamp_min_275);  slice_7454 = None
        slice_scatter_1495 = torch.ops.aten.slice_scatter.default(slice_scatter_1468, copy_498, 1, 55, 56);  slice_scatter_1468 = copy_498 = None
        slice_7468 = torch.ops.aten.slice.Tensor(slice_scatter_1471, 1, 55, 56)
        copy_499 = torch.ops.aten.copy.default(slice_7468, exp_111);  slice_7468 = None
        slice_scatter_1498 = torch.ops.aten.slice_scatter.default(slice_scatter_1471, copy_499, 1, 55, 56);  slice_scatter_1471 = copy_499 = None
        slice_7482 = torch.ops.aten.slice.Tensor(slice_scatter_1474, 1, 55, 56)
        copy_500 = torch.ops.aten.copy.default(slice_7482, clamp_min_279);  slice_7482 = None
        slice_scatter_1501 = torch.ops.aten.slice_scatter.default(slice_scatter_1474, copy_500, 1, 55, 56);  slice_scatter_1474 = copy_500 = None
        slice_7496 = torch.ops.aten.slice.Tensor(slice_scatter_1477, 1, 55, 56)
        copy_501 = torch.ops.aten.copy.default(slice_7496, add_441);  slice_7496 = None
        slice_scatter_1504 = torch.ops.aten.slice_scatter.default(slice_scatter_1477, copy_501, 1, 55, 56);  slice_scatter_1477 = copy_501 = None
        slice_7510 = torch.ops.aten.slice.Tensor(slice_scatter_1480, 1, 55, 56)
        copy_502 = torch.ops.aten.copy.default(slice_7510, clamp_min_276);  slice_7510 = None
        slice_scatter_1507 = torch.ops.aten.slice_scatter.default(slice_scatter_1480, copy_502, 1, 55, 56);  slice_scatter_1480 = copy_502 = None
        slice_7524 = torch.ops.aten.slice.Tensor(slice_scatter_1483, 1, 55, 56)
        copy_503 = torch.ops.aten.copy.default(slice_7524, add_440);  slice_7524 = None
        slice_scatter_1510 = torch.ops.aten.slice_scatter.default(slice_scatter_1483, copy_503, 1, 55, 56);  slice_scatter_1483 = copy_503 = None
        clamp_min_280 = torch.ops.aten.clamp_min.default(exp_111, 1e-06)
        slice_7535 = torch.ops.aten.slice.Tensor(primals_1, 1, 56, 57)
        slice_7538 = torch.ops.aten.slice.Tensor(primals_3, 1, 56, 57)
        slice_7541 = torch.ops.aten.slice.Tensor(primals_4, 1, 56, 57)
        div_112 = torch.ops.aten.div.Tensor(slice_7535, clamp_min_280);  slice_7535 = None
        mul_784 = torch.ops.aten.mul.Tensor(add_440, 0.95)
        mul_785 = torch.ops.aten.mul.Tensor(slice_7538, 0.05);  slice_7538 = None
        add_448 = torch.ops.aten.add.Tensor(mul_784, mul_785);  mul_784 = mul_785 = None
        mul_786 = torch.ops.aten.mul.Tensor(add_441, 0.95);  add_441 = None
        mul_787 = torch.ops.aten.mul.Tensor(div_112, 0.05)
        add_449 = torch.ops.aten.add.Tensor(mul_786, mul_787);  mul_786 = mul_787 = None
        sub_224 = torch.ops.aten.sub.Tensor(div_112, 1.0)
        mul_788 = torch.ops.aten.mul.Tensor(clamp_min_276, 0.95);  clamp_min_276 = None
        mul_789 = torch.ops.aten.mul.Tensor(sub_224, sub_224)
        mul_790 = torch.ops.aten.mul.Tensor(mul_789, 0.05);  mul_789 = None
        add_450 = torch.ops.aten.add.Tensor(mul_788, mul_790);  mul_788 = mul_790 = None
        clamp_min_281 = torch.ops.aten.clamp_min.default(add_450, 0.0)
        sub_225 = torch.ops.aten.sub.Tensor(add_449, 1.5)
        mul_791 = torch.ops.aten.mul.Tensor(sub_225, 4.0);  sub_225 = None
        sub_226 = torch.ops.aten.sub.Tensor(clamp_min_281, 0.1)
        mul_792 = torch.ops.aten.mul.Tensor(sub_226, 2.0);  sub_226 = None
        add_451 = torch.ops.aten.add.Tensor(mul_791, mul_792);  mul_791 = mul_792 = None
        sigmoid_56 = torch.ops.aten.sigmoid.default(add_451);  add_451 = None
        mul_793 = torch.ops.aten.mul.Tensor(sigmoid_56, 0.25)
        add_452 = torch.ops.aten.add.Tensor(mul_793, 0.01);  mul_793 = None
        add_453 = torch.ops.aten.add.Tensor(clamp_min_279, add_452);  clamp_min_279 = add_452 = None
        add_454 = torch.ops.aten.add.Tensor(add_453, clamp_min_280)
        clamp_min_282 = torch.ops.aten.clamp_min.default(add_454, 1e-06);  add_454 = None
        div_113 = torch.ops.aten.div.Tensor(add_453, clamp_min_282);  clamp_min_282 = None
        mul_794 = torch.ops.aten.mul.Tensor(add_448, slice_7541);  slice_7541 = None
        mul_795 = torch.ops.aten.mul.Tensor(mul_794, sub_224);  mul_794 = sub_224 = None
        mul_796 = torch.ops.aten.mul.Tensor(mul_795, 0.02);  mul_795 = None
        add_455 = torch.ops.aten.add.Tensor(clamp_max_55, mul_796);  clamp_max_55 = mul_796 = None
        clamp_min_283 = torch.ops.aten.clamp_min.default(add_455, -8.0)
        clamp_max_56 = torch.ops.aten.clamp_max.default(clamp_min_283, 8.0);  clamp_min_283 = None
        exp_113 = torch.ops.aten.exp.default(clamp_max_56)
        sub_227 = torch.ops.aten.sub.Tensor(1.0, div_113)
        mul_797 = torch.ops.aten.mul.Tensor(sub_227, add_453);  sub_227 = None
        clamp_min_284 = torch.ops.aten.clamp_min.default(mul_797, 1e-06);  mul_797 = None
        slice_7547 = torch.ops.aten.slice.Tensor(slice_scatter_1486, 1, 56, 57)
        copy_504 = torch.ops.aten.copy.default(slice_7547, div_113);  slice_7547 = div_113 = None
        slice_scatter_1513 = torch.ops.aten.slice_scatter.default(slice_scatter_1486, copy_504, 1, 56, 57);  slice_scatter_1486 = copy_504 = None
        slice_7561 = torch.ops.aten.slice.Tensor(slice_scatter_1489, 1, 56, 57)
        copy_505 = torch.ops.aten.copy.default(slice_7561, div_112);  slice_7561 = None
        slice_scatter_1516 = torch.ops.aten.slice_scatter.default(slice_scatter_1489, copy_505, 1, 56, 57);  slice_scatter_1489 = copy_505 = None
        slice_7575 = torch.ops.aten.slice.Tensor(slice_scatter_1492, 1, 56, 57)
        copy_506 = torch.ops.aten.copy.default(slice_7575, sigmoid_56);  slice_7575 = None
        slice_scatter_1519 = torch.ops.aten.slice_scatter.default(slice_scatter_1492, copy_506, 1, 56, 57);  slice_scatter_1492 = copy_506 = None
        slice_7589 = torch.ops.aten.slice.Tensor(slice_scatter_1495, 1, 56, 57)
        copy_507 = torch.ops.aten.copy.default(slice_7589, clamp_min_280);  slice_7589 = None
        slice_scatter_1522 = torch.ops.aten.slice_scatter.default(slice_scatter_1495, copy_507, 1, 56, 57);  slice_scatter_1495 = copy_507 = None
        slice_7603 = torch.ops.aten.slice.Tensor(slice_scatter_1498, 1, 56, 57)
        copy_508 = torch.ops.aten.copy.default(slice_7603, exp_113);  slice_7603 = None
        slice_scatter_1525 = torch.ops.aten.slice_scatter.default(slice_scatter_1498, copy_508, 1, 56, 57);  slice_scatter_1498 = copy_508 = None
        slice_7617 = torch.ops.aten.slice.Tensor(slice_scatter_1501, 1, 56, 57)
        copy_509 = torch.ops.aten.copy.default(slice_7617, clamp_min_284);  slice_7617 = None
        slice_scatter_1528 = torch.ops.aten.slice_scatter.default(slice_scatter_1501, copy_509, 1, 56, 57);  slice_scatter_1501 = copy_509 = None
        slice_7631 = torch.ops.aten.slice.Tensor(slice_scatter_1504, 1, 56, 57)
        copy_510 = torch.ops.aten.copy.default(slice_7631, add_449);  slice_7631 = None
        slice_scatter_1531 = torch.ops.aten.slice_scatter.default(slice_scatter_1504, copy_510, 1, 56, 57);  slice_scatter_1504 = copy_510 = None
        slice_7645 = torch.ops.aten.slice.Tensor(slice_scatter_1507, 1, 56, 57)
        copy_511 = torch.ops.aten.copy.default(slice_7645, clamp_min_281);  slice_7645 = None
        slice_scatter_1534 = torch.ops.aten.slice_scatter.default(slice_scatter_1507, copy_511, 1, 56, 57);  slice_scatter_1507 = copy_511 = None
        slice_7659 = torch.ops.aten.slice.Tensor(slice_scatter_1510, 1, 56, 57)
        copy_512 = torch.ops.aten.copy.default(slice_7659, add_448);  slice_7659 = None
        slice_scatter_1537 = torch.ops.aten.slice_scatter.default(slice_scatter_1510, copy_512, 1, 56, 57);  slice_scatter_1510 = copy_512 = None
        clamp_min_285 = torch.ops.aten.clamp_min.default(exp_113, 1e-06)
        slice_7670 = torch.ops.aten.slice.Tensor(primals_1, 1, 57, 58)
        slice_7673 = torch.ops.aten.slice.Tensor(primals_3, 1, 57, 58)
        slice_7676 = torch.ops.aten.slice.Tensor(primals_4, 1, 57, 58)
        div_114 = torch.ops.aten.div.Tensor(slice_7670, clamp_min_285);  slice_7670 = None
        mul_798 = torch.ops.aten.mul.Tensor(add_448, 0.95)
        mul_799 = torch.ops.aten.mul.Tensor(slice_7673, 0.05);  slice_7673 = None
        add_456 = torch.ops.aten.add.Tensor(mul_798, mul_799);  mul_798 = mul_799 = None
        mul_800 = torch.ops.aten.mul.Tensor(add_449, 0.95);  add_449 = None
        mul_801 = torch.ops.aten.mul.Tensor(div_114, 0.05)
        add_457 = torch.ops.aten.add.Tensor(mul_800, mul_801);  mul_800 = mul_801 = None
        sub_228 = torch.ops.aten.sub.Tensor(div_114, 1.0)
        mul_802 = torch.ops.aten.mul.Tensor(clamp_min_281, 0.95);  clamp_min_281 = None
        mul_803 = torch.ops.aten.mul.Tensor(sub_228, sub_228)
        mul_804 = torch.ops.aten.mul.Tensor(mul_803, 0.05);  mul_803 = None
        add_458 = torch.ops.aten.add.Tensor(mul_802, mul_804);  mul_802 = mul_804 = None
        clamp_min_286 = torch.ops.aten.clamp_min.default(add_458, 0.0)
        sub_229 = torch.ops.aten.sub.Tensor(add_457, 1.5)
        mul_805 = torch.ops.aten.mul.Tensor(sub_229, 4.0);  sub_229 = None
        sub_230 = torch.ops.aten.sub.Tensor(clamp_min_286, 0.1)
        mul_806 = torch.ops.aten.mul.Tensor(sub_230, 2.0);  sub_230 = None
        add_459 = torch.ops.aten.add.Tensor(mul_805, mul_806);  mul_805 = mul_806 = None
        sigmoid_57 = torch.ops.aten.sigmoid.default(add_459);  add_459 = None
        mul_807 = torch.ops.aten.mul.Tensor(sigmoid_57, 0.25)
        add_460 = torch.ops.aten.add.Tensor(mul_807, 0.01);  mul_807 = None
        add_461 = torch.ops.aten.add.Tensor(clamp_min_284, add_460);  clamp_min_284 = add_460 = None
        add_462 = torch.ops.aten.add.Tensor(add_461, clamp_min_285)
        clamp_min_287 = torch.ops.aten.clamp_min.default(add_462, 1e-06);  add_462 = None
        div_115 = torch.ops.aten.div.Tensor(add_461, clamp_min_287);  clamp_min_287 = None
        mul_808 = torch.ops.aten.mul.Tensor(add_456, slice_7676);  slice_7676 = None
        mul_809 = torch.ops.aten.mul.Tensor(mul_808, sub_228);  mul_808 = sub_228 = None
        mul_810 = torch.ops.aten.mul.Tensor(mul_809, 0.02);  mul_809 = None
        add_463 = torch.ops.aten.add.Tensor(clamp_max_56, mul_810);  clamp_max_56 = mul_810 = None
        clamp_min_288 = torch.ops.aten.clamp_min.default(add_463, -8.0)
        clamp_max_57 = torch.ops.aten.clamp_max.default(clamp_min_288, 8.0);  clamp_min_288 = None
        exp_115 = torch.ops.aten.exp.default(clamp_max_57)
        sub_231 = torch.ops.aten.sub.Tensor(1.0, div_115)
        mul_811 = torch.ops.aten.mul.Tensor(sub_231, add_461);  sub_231 = None
        clamp_min_289 = torch.ops.aten.clamp_min.default(mul_811, 1e-06);  mul_811 = None
        slice_7682 = torch.ops.aten.slice.Tensor(slice_scatter_1513, 1, 57, 58)
        copy_513 = torch.ops.aten.copy.default(slice_7682, div_115);  slice_7682 = div_115 = None
        slice_scatter_1540 = torch.ops.aten.slice_scatter.default(slice_scatter_1513, copy_513, 1, 57, 58);  slice_scatter_1513 = copy_513 = None
        slice_7696 = torch.ops.aten.slice.Tensor(slice_scatter_1516, 1, 57, 58)
        copy_514 = torch.ops.aten.copy.default(slice_7696, div_114);  slice_7696 = None
        slice_scatter_1543 = torch.ops.aten.slice_scatter.default(slice_scatter_1516, copy_514, 1, 57, 58);  slice_scatter_1516 = copy_514 = None
        slice_7710 = torch.ops.aten.slice.Tensor(slice_scatter_1519, 1, 57, 58)
        copy_515 = torch.ops.aten.copy.default(slice_7710, sigmoid_57);  slice_7710 = None
        slice_scatter_1546 = torch.ops.aten.slice_scatter.default(slice_scatter_1519, copy_515, 1, 57, 58);  slice_scatter_1519 = copy_515 = None
        slice_7724 = torch.ops.aten.slice.Tensor(slice_scatter_1522, 1, 57, 58)
        copy_516 = torch.ops.aten.copy.default(slice_7724, clamp_min_285);  slice_7724 = None
        slice_scatter_1549 = torch.ops.aten.slice_scatter.default(slice_scatter_1522, copy_516, 1, 57, 58);  slice_scatter_1522 = copy_516 = None
        slice_7738 = torch.ops.aten.slice.Tensor(slice_scatter_1525, 1, 57, 58)
        copy_517 = torch.ops.aten.copy.default(slice_7738, exp_115);  slice_7738 = None
        slice_scatter_1552 = torch.ops.aten.slice_scatter.default(slice_scatter_1525, copy_517, 1, 57, 58);  slice_scatter_1525 = copy_517 = None
        slice_7752 = torch.ops.aten.slice.Tensor(slice_scatter_1528, 1, 57, 58)
        copy_518 = torch.ops.aten.copy.default(slice_7752, clamp_min_289);  slice_7752 = None
        slice_scatter_1555 = torch.ops.aten.slice_scatter.default(slice_scatter_1528, copy_518, 1, 57, 58);  slice_scatter_1528 = copy_518 = None
        slice_7766 = torch.ops.aten.slice.Tensor(slice_scatter_1531, 1, 57, 58)
        copy_519 = torch.ops.aten.copy.default(slice_7766, add_457);  slice_7766 = None
        slice_scatter_1558 = torch.ops.aten.slice_scatter.default(slice_scatter_1531, copy_519, 1, 57, 58);  slice_scatter_1531 = copy_519 = None
        slice_7780 = torch.ops.aten.slice.Tensor(slice_scatter_1534, 1, 57, 58)
        copy_520 = torch.ops.aten.copy.default(slice_7780, clamp_min_286);  slice_7780 = None
        slice_scatter_1561 = torch.ops.aten.slice_scatter.default(slice_scatter_1534, copy_520, 1, 57, 58);  slice_scatter_1534 = copy_520 = None
        slice_7794 = torch.ops.aten.slice.Tensor(slice_scatter_1537, 1, 57, 58)
        copy_521 = torch.ops.aten.copy.default(slice_7794, add_456);  slice_7794 = None
        slice_scatter_1564 = torch.ops.aten.slice_scatter.default(slice_scatter_1537, copy_521, 1, 57, 58);  slice_scatter_1537 = copy_521 = None
        clamp_min_290 = torch.ops.aten.clamp_min.default(exp_115, 1e-06)
        slice_7805 = torch.ops.aten.slice.Tensor(primals_1, 1, 58, 59)
        slice_7808 = torch.ops.aten.slice.Tensor(primals_3, 1, 58, 59)
        slice_7811 = torch.ops.aten.slice.Tensor(primals_4, 1, 58, 59)
        div_116 = torch.ops.aten.div.Tensor(slice_7805, clamp_min_290);  slice_7805 = None
        mul_812 = torch.ops.aten.mul.Tensor(add_456, 0.95)
        mul_813 = torch.ops.aten.mul.Tensor(slice_7808, 0.05);  slice_7808 = None
        add_464 = torch.ops.aten.add.Tensor(mul_812, mul_813);  mul_812 = mul_813 = None
        mul_814 = torch.ops.aten.mul.Tensor(add_457, 0.95);  add_457 = None
        mul_815 = torch.ops.aten.mul.Tensor(div_116, 0.05)
        add_465 = torch.ops.aten.add.Tensor(mul_814, mul_815);  mul_814 = mul_815 = None
        sub_232 = torch.ops.aten.sub.Tensor(div_116, 1.0)
        mul_816 = torch.ops.aten.mul.Tensor(clamp_min_286, 0.95);  clamp_min_286 = None
        mul_817 = torch.ops.aten.mul.Tensor(sub_232, sub_232)
        mul_818 = torch.ops.aten.mul.Tensor(mul_817, 0.05);  mul_817 = None
        add_466 = torch.ops.aten.add.Tensor(mul_816, mul_818);  mul_816 = mul_818 = None
        clamp_min_291 = torch.ops.aten.clamp_min.default(add_466, 0.0)
        sub_233 = torch.ops.aten.sub.Tensor(add_465, 1.5)
        mul_819 = torch.ops.aten.mul.Tensor(sub_233, 4.0);  sub_233 = None
        sub_234 = torch.ops.aten.sub.Tensor(clamp_min_291, 0.1)
        mul_820 = torch.ops.aten.mul.Tensor(sub_234, 2.0);  sub_234 = None
        add_467 = torch.ops.aten.add.Tensor(mul_819, mul_820);  mul_819 = mul_820 = None
        sigmoid_58 = torch.ops.aten.sigmoid.default(add_467);  add_467 = None
        mul_821 = torch.ops.aten.mul.Tensor(sigmoid_58, 0.25)
        add_468 = torch.ops.aten.add.Tensor(mul_821, 0.01);  mul_821 = None
        add_469 = torch.ops.aten.add.Tensor(clamp_min_289, add_468);  clamp_min_289 = add_468 = None
        add_470 = torch.ops.aten.add.Tensor(add_469, clamp_min_290)
        clamp_min_292 = torch.ops.aten.clamp_min.default(add_470, 1e-06);  add_470 = None
        div_117 = torch.ops.aten.div.Tensor(add_469, clamp_min_292);  clamp_min_292 = None
        mul_822 = torch.ops.aten.mul.Tensor(add_464, slice_7811);  slice_7811 = None
        mul_823 = torch.ops.aten.mul.Tensor(mul_822, sub_232);  mul_822 = sub_232 = None
        mul_824 = torch.ops.aten.mul.Tensor(mul_823, 0.02);  mul_823 = None
        add_471 = torch.ops.aten.add.Tensor(clamp_max_57, mul_824);  clamp_max_57 = mul_824 = None
        clamp_min_293 = torch.ops.aten.clamp_min.default(add_471, -8.0)
        clamp_max_58 = torch.ops.aten.clamp_max.default(clamp_min_293, 8.0);  clamp_min_293 = None
        exp_117 = torch.ops.aten.exp.default(clamp_max_58)
        sub_235 = torch.ops.aten.sub.Tensor(1.0, div_117)
        mul_825 = torch.ops.aten.mul.Tensor(sub_235, add_469);  sub_235 = None
        clamp_min_294 = torch.ops.aten.clamp_min.default(mul_825, 1e-06);  mul_825 = None
        slice_7817 = torch.ops.aten.slice.Tensor(slice_scatter_1540, 1, 58, 59)
        copy_522 = torch.ops.aten.copy.default(slice_7817, div_117);  slice_7817 = div_117 = None
        slice_scatter_1567 = torch.ops.aten.slice_scatter.default(slice_scatter_1540, copy_522, 1, 58, 59);  slice_scatter_1540 = copy_522 = None
        slice_7831 = torch.ops.aten.slice.Tensor(slice_scatter_1543, 1, 58, 59)
        copy_523 = torch.ops.aten.copy.default(slice_7831, div_116);  slice_7831 = None
        slice_scatter_1570 = torch.ops.aten.slice_scatter.default(slice_scatter_1543, copy_523, 1, 58, 59);  slice_scatter_1543 = copy_523 = None
        slice_7845 = torch.ops.aten.slice.Tensor(slice_scatter_1546, 1, 58, 59)
        copy_524 = torch.ops.aten.copy.default(slice_7845, sigmoid_58);  slice_7845 = None
        slice_scatter_1573 = torch.ops.aten.slice_scatter.default(slice_scatter_1546, copy_524, 1, 58, 59);  slice_scatter_1546 = copy_524 = None
        slice_7859 = torch.ops.aten.slice.Tensor(slice_scatter_1549, 1, 58, 59)
        copy_525 = torch.ops.aten.copy.default(slice_7859, clamp_min_290);  slice_7859 = None
        slice_scatter_1576 = torch.ops.aten.slice_scatter.default(slice_scatter_1549, copy_525, 1, 58, 59);  slice_scatter_1549 = copy_525 = None
        slice_7873 = torch.ops.aten.slice.Tensor(slice_scatter_1552, 1, 58, 59)
        copy_526 = torch.ops.aten.copy.default(slice_7873, exp_117);  slice_7873 = None
        slice_scatter_1579 = torch.ops.aten.slice_scatter.default(slice_scatter_1552, copy_526, 1, 58, 59);  slice_scatter_1552 = copy_526 = None
        slice_7887 = torch.ops.aten.slice.Tensor(slice_scatter_1555, 1, 58, 59)
        copy_527 = torch.ops.aten.copy.default(slice_7887, clamp_min_294);  slice_7887 = None
        slice_scatter_1582 = torch.ops.aten.slice_scatter.default(slice_scatter_1555, copy_527, 1, 58, 59);  slice_scatter_1555 = copy_527 = None
        slice_7901 = torch.ops.aten.slice.Tensor(slice_scatter_1558, 1, 58, 59)
        copy_528 = torch.ops.aten.copy.default(slice_7901, add_465);  slice_7901 = None
        slice_scatter_1585 = torch.ops.aten.slice_scatter.default(slice_scatter_1558, copy_528, 1, 58, 59);  slice_scatter_1558 = copy_528 = None
        slice_7915 = torch.ops.aten.slice.Tensor(slice_scatter_1561, 1, 58, 59)
        copy_529 = torch.ops.aten.copy.default(slice_7915, clamp_min_291);  slice_7915 = None
        slice_scatter_1588 = torch.ops.aten.slice_scatter.default(slice_scatter_1561, copy_529, 1, 58, 59);  slice_scatter_1561 = copy_529 = None
        slice_7929 = torch.ops.aten.slice.Tensor(slice_scatter_1564, 1, 58, 59)
        copy_530 = torch.ops.aten.copy.default(slice_7929, add_464);  slice_7929 = None
        slice_scatter_1591 = torch.ops.aten.slice_scatter.default(slice_scatter_1564, copy_530, 1, 58, 59);  slice_scatter_1564 = copy_530 = None
        clamp_min_295 = torch.ops.aten.clamp_min.default(exp_117, 1e-06)
        slice_7940 = torch.ops.aten.slice.Tensor(primals_1, 1, 59, 60)
        slice_7943 = torch.ops.aten.slice.Tensor(primals_3, 1, 59, 60)
        slice_7946 = torch.ops.aten.slice.Tensor(primals_4, 1, 59, 60)
        div_118 = torch.ops.aten.div.Tensor(slice_7940, clamp_min_295);  slice_7940 = None
        mul_826 = torch.ops.aten.mul.Tensor(add_464, 0.95)
        mul_827 = torch.ops.aten.mul.Tensor(slice_7943, 0.05);  slice_7943 = None
        add_472 = torch.ops.aten.add.Tensor(mul_826, mul_827);  mul_826 = mul_827 = None
        mul_828 = torch.ops.aten.mul.Tensor(add_465, 0.95);  add_465 = None
        mul_829 = torch.ops.aten.mul.Tensor(div_118, 0.05)
        add_473 = torch.ops.aten.add.Tensor(mul_828, mul_829);  mul_828 = mul_829 = None
        sub_236 = torch.ops.aten.sub.Tensor(div_118, 1.0)
        mul_830 = torch.ops.aten.mul.Tensor(clamp_min_291, 0.95);  clamp_min_291 = None
        mul_831 = torch.ops.aten.mul.Tensor(sub_236, sub_236)
        mul_832 = torch.ops.aten.mul.Tensor(mul_831, 0.05);  mul_831 = None
        add_474 = torch.ops.aten.add.Tensor(mul_830, mul_832);  mul_830 = mul_832 = None
        clamp_min_296 = torch.ops.aten.clamp_min.default(add_474, 0.0)
        sub_237 = torch.ops.aten.sub.Tensor(add_473, 1.5)
        mul_833 = torch.ops.aten.mul.Tensor(sub_237, 4.0);  sub_237 = None
        sub_238 = torch.ops.aten.sub.Tensor(clamp_min_296, 0.1)
        mul_834 = torch.ops.aten.mul.Tensor(sub_238, 2.0);  sub_238 = None
        add_475 = torch.ops.aten.add.Tensor(mul_833, mul_834);  mul_833 = mul_834 = None
        sigmoid_59 = torch.ops.aten.sigmoid.default(add_475);  add_475 = None
        mul_835 = torch.ops.aten.mul.Tensor(sigmoid_59, 0.25)
        add_476 = torch.ops.aten.add.Tensor(mul_835, 0.01);  mul_835 = None
        add_477 = torch.ops.aten.add.Tensor(clamp_min_294, add_476);  clamp_min_294 = add_476 = None
        add_478 = torch.ops.aten.add.Tensor(add_477, clamp_min_295)
        clamp_min_297 = torch.ops.aten.clamp_min.default(add_478, 1e-06);  add_478 = None
        div_119 = torch.ops.aten.div.Tensor(add_477, clamp_min_297);  clamp_min_297 = None
        mul_836 = torch.ops.aten.mul.Tensor(add_472, slice_7946);  slice_7946 = None
        mul_837 = torch.ops.aten.mul.Tensor(mul_836, sub_236);  mul_836 = sub_236 = None
        mul_838 = torch.ops.aten.mul.Tensor(mul_837, 0.02);  mul_837 = None
        add_479 = torch.ops.aten.add.Tensor(clamp_max_58, mul_838);  clamp_max_58 = mul_838 = None
        clamp_min_298 = torch.ops.aten.clamp_min.default(add_479, -8.0)
        clamp_max_59 = torch.ops.aten.clamp_max.default(clamp_min_298, 8.0);  clamp_min_298 = None
        exp_119 = torch.ops.aten.exp.default(clamp_max_59)
        sub_239 = torch.ops.aten.sub.Tensor(1.0, div_119)
        mul_839 = torch.ops.aten.mul.Tensor(sub_239, add_477);  sub_239 = None
        clamp_min_299 = torch.ops.aten.clamp_min.default(mul_839, 1e-06);  mul_839 = None
        slice_7952 = torch.ops.aten.slice.Tensor(slice_scatter_1567, 1, 59, 60)
        copy_531 = torch.ops.aten.copy.default(slice_7952, div_119);  slice_7952 = div_119 = None
        slice_scatter_1594 = torch.ops.aten.slice_scatter.default(slice_scatter_1567, copy_531, 1, 59, 60);  slice_scatter_1567 = copy_531 = None
        slice_7966 = torch.ops.aten.slice.Tensor(slice_scatter_1570, 1, 59, 60)
        copy_532 = torch.ops.aten.copy.default(slice_7966, div_118);  slice_7966 = None
        slice_scatter_1597 = torch.ops.aten.slice_scatter.default(slice_scatter_1570, copy_532, 1, 59, 60);  slice_scatter_1570 = copy_532 = None
        slice_7980 = torch.ops.aten.slice.Tensor(slice_scatter_1573, 1, 59, 60)
        copy_533 = torch.ops.aten.copy.default(slice_7980, sigmoid_59);  slice_7980 = None
        slice_scatter_1600 = torch.ops.aten.slice_scatter.default(slice_scatter_1573, copy_533, 1, 59, 60);  slice_scatter_1573 = copy_533 = None
        slice_7994 = torch.ops.aten.slice.Tensor(slice_scatter_1576, 1, 59, 60)
        copy_534 = torch.ops.aten.copy.default(slice_7994, clamp_min_295);  slice_7994 = None
        slice_scatter_1603 = torch.ops.aten.slice_scatter.default(slice_scatter_1576, copy_534, 1, 59, 60);  slice_scatter_1576 = copy_534 = None
        slice_8008 = torch.ops.aten.slice.Tensor(slice_scatter_1579, 1, 59, 60)
        copy_535 = torch.ops.aten.copy.default(slice_8008, exp_119);  slice_8008 = None
        slice_scatter_1606 = torch.ops.aten.slice_scatter.default(slice_scatter_1579, copy_535, 1, 59, 60);  slice_scatter_1579 = copy_535 = None
        slice_8022 = torch.ops.aten.slice.Tensor(slice_scatter_1582, 1, 59, 60)
        copy_536 = torch.ops.aten.copy.default(slice_8022, clamp_min_299);  slice_8022 = None
        slice_scatter_1609 = torch.ops.aten.slice_scatter.default(slice_scatter_1582, copy_536, 1, 59, 60);  slice_scatter_1582 = copy_536 = None
        slice_8036 = torch.ops.aten.slice.Tensor(slice_scatter_1585, 1, 59, 60)
        copy_537 = torch.ops.aten.copy.default(slice_8036, add_473);  slice_8036 = None
        slice_scatter_1612 = torch.ops.aten.slice_scatter.default(slice_scatter_1585, copy_537, 1, 59, 60);  slice_scatter_1585 = copy_537 = None
        slice_8050 = torch.ops.aten.slice.Tensor(slice_scatter_1588, 1, 59, 60)
        copy_538 = torch.ops.aten.copy.default(slice_8050, clamp_min_296);  slice_8050 = None
        slice_scatter_1615 = torch.ops.aten.slice_scatter.default(slice_scatter_1588, copy_538, 1, 59, 60);  slice_scatter_1588 = copy_538 = None
        slice_8064 = torch.ops.aten.slice.Tensor(slice_scatter_1591, 1, 59, 60)
        copy_539 = torch.ops.aten.copy.default(slice_8064, add_472);  slice_8064 = None
        slice_scatter_1618 = torch.ops.aten.slice_scatter.default(slice_scatter_1591, copy_539, 1, 59, 60);  slice_scatter_1591 = copy_539 = None
        clamp_min_300 = torch.ops.aten.clamp_min.default(exp_119, 1e-06)
        slice_8075 = torch.ops.aten.slice.Tensor(primals_1, 1, 60, 61)
        slice_8078 = torch.ops.aten.slice.Tensor(primals_3, 1, 60, 61)
        slice_8081 = torch.ops.aten.slice.Tensor(primals_4, 1, 60, 61)
        div_120 = torch.ops.aten.div.Tensor(slice_8075, clamp_min_300);  slice_8075 = None
        mul_840 = torch.ops.aten.mul.Tensor(add_472, 0.95)
        mul_841 = torch.ops.aten.mul.Tensor(slice_8078, 0.05);  slice_8078 = None
        add_480 = torch.ops.aten.add.Tensor(mul_840, mul_841);  mul_840 = mul_841 = None
        mul_842 = torch.ops.aten.mul.Tensor(add_473, 0.95);  add_473 = None
        mul_843 = torch.ops.aten.mul.Tensor(div_120, 0.05)
        add_481 = torch.ops.aten.add.Tensor(mul_842, mul_843);  mul_842 = mul_843 = None
        sub_240 = torch.ops.aten.sub.Tensor(div_120, 1.0)
        mul_844 = torch.ops.aten.mul.Tensor(clamp_min_296, 0.95);  clamp_min_296 = None
        mul_845 = torch.ops.aten.mul.Tensor(sub_240, sub_240)
        mul_846 = torch.ops.aten.mul.Tensor(mul_845, 0.05);  mul_845 = None
        add_482 = torch.ops.aten.add.Tensor(mul_844, mul_846);  mul_844 = mul_846 = None
        clamp_min_301 = torch.ops.aten.clamp_min.default(add_482, 0.0)
        sub_241 = torch.ops.aten.sub.Tensor(add_481, 1.5)
        mul_847 = torch.ops.aten.mul.Tensor(sub_241, 4.0);  sub_241 = None
        sub_242 = torch.ops.aten.sub.Tensor(clamp_min_301, 0.1)
        mul_848 = torch.ops.aten.mul.Tensor(sub_242, 2.0);  sub_242 = None
        add_483 = torch.ops.aten.add.Tensor(mul_847, mul_848);  mul_847 = mul_848 = None
        sigmoid_60 = torch.ops.aten.sigmoid.default(add_483);  add_483 = None
        mul_849 = torch.ops.aten.mul.Tensor(sigmoid_60, 0.25)
        add_484 = torch.ops.aten.add.Tensor(mul_849, 0.01);  mul_849 = None
        add_485 = torch.ops.aten.add.Tensor(clamp_min_299, add_484);  clamp_min_299 = add_484 = None
        add_486 = torch.ops.aten.add.Tensor(add_485, clamp_min_300)
        clamp_min_302 = torch.ops.aten.clamp_min.default(add_486, 1e-06);  add_486 = None
        div_121 = torch.ops.aten.div.Tensor(add_485, clamp_min_302);  clamp_min_302 = None
        mul_850 = torch.ops.aten.mul.Tensor(add_480, slice_8081);  slice_8081 = None
        mul_851 = torch.ops.aten.mul.Tensor(mul_850, sub_240);  mul_850 = sub_240 = None
        mul_852 = torch.ops.aten.mul.Tensor(mul_851, 0.02);  mul_851 = None
        add_487 = torch.ops.aten.add.Tensor(clamp_max_59, mul_852);  clamp_max_59 = mul_852 = None
        clamp_min_303 = torch.ops.aten.clamp_min.default(add_487, -8.0)
        clamp_max_60 = torch.ops.aten.clamp_max.default(clamp_min_303, 8.0);  clamp_min_303 = None
        exp_121 = torch.ops.aten.exp.default(clamp_max_60)
        sub_243 = torch.ops.aten.sub.Tensor(1.0, div_121)
        mul_853 = torch.ops.aten.mul.Tensor(sub_243, add_485);  sub_243 = None
        clamp_min_304 = torch.ops.aten.clamp_min.default(mul_853, 1e-06);  mul_853 = None
        slice_8087 = torch.ops.aten.slice.Tensor(slice_scatter_1594, 1, 60, 61)
        copy_540 = torch.ops.aten.copy.default(slice_8087, div_121);  slice_8087 = div_121 = None
        slice_scatter_1621 = torch.ops.aten.slice_scatter.default(slice_scatter_1594, copy_540, 1, 60, 61);  slice_scatter_1594 = copy_540 = None
        slice_8101 = torch.ops.aten.slice.Tensor(slice_scatter_1597, 1, 60, 61)
        copy_541 = torch.ops.aten.copy.default(slice_8101, div_120);  slice_8101 = None
        slice_scatter_1624 = torch.ops.aten.slice_scatter.default(slice_scatter_1597, copy_541, 1, 60, 61);  slice_scatter_1597 = copy_541 = None
        slice_8115 = torch.ops.aten.slice.Tensor(slice_scatter_1600, 1, 60, 61)
        copy_542 = torch.ops.aten.copy.default(slice_8115, sigmoid_60);  slice_8115 = None
        slice_scatter_1627 = torch.ops.aten.slice_scatter.default(slice_scatter_1600, copy_542, 1, 60, 61);  slice_scatter_1600 = copy_542 = None
        slice_8129 = torch.ops.aten.slice.Tensor(slice_scatter_1603, 1, 60, 61)
        copy_543 = torch.ops.aten.copy.default(slice_8129, clamp_min_300);  slice_8129 = None
        slice_scatter_1630 = torch.ops.aten.slice_scatter.default(slice_scatter_1603, copy_543, 1, 60, 61);  slice_scatter_1603 = copy_543 = None
        slice_8143 = torch.ops.aten.slice.Tensor(slice_scatter_1606, 1, 60, 61)
        copy_544 = torch.ops.aten.copy.default(slice_8143, exp_121);  slice_8143 = None
        slice_scatter_1633 = torch.ops.aten.slice_scatter.default(slice_scatter_1606, copy_544, 1, 60, 61);  slice_scatter_1606 = copy_544 = None
        slice_8157 = torch.ops.aten.slice.Tensor(slice_scatter_1609, 1, 60, 61)
        copy_545 = torch.ops.aten.copy.default(slice_8157, clamp_min_304);  slice_8157 = None
        slice_scatter_1636 = torch.ops.aten.slice_scatter.default(slice_scatter_1609, copy_545, 1, 60, 61);  slice_scatter_1609 = copy_545 = None
        slice_8171 = torch.ops.aten.slice.Tensor(slice_scatter_1612, 1, 60, 61)
        copy_546 = torch.ops.aten.copy.default(slice_8171, add_481);  slice_8171 = None
        slice_scatter_1639 = torch.ops.aten.slice_scatter.default(slice_scatter_1612, copy_546, 1, 60, 61);  slice_scatter_1612 = copy_546 = None
        slice_8185 = torch.ops.aten.slice.Tensor(slice_scatter_1615, 1, 60, 61)
        copy_547 = torch.ops.aten.copy.default(slice_8185, clamp_min_301);  slice_8185 = None
        slice_scatter_1642 = torch.ops.aten.slice_scatter.default(slice_scatter_1615, copy_547, 1, 60, 61);  slice_scatter_1615 = copy_547 = None
        slice_8199 = torch.ops.aten.slice.Tensor(slice_scatter_1618, 1, 60, 61)
        copy_548 = torch.ops.aten.copy.default(slice_8199, add_480);  slice_8199 = None
        slice_scatter_1645 = torch.ops.aten.slice_scatter.default(slice_scatter_1618, copy_548, 1, 60, 61);  slice_scatter_1618 = copy_548 = None
        clamp_min_305 = torch.ops.aten.clamp_min.default(exp_121, 1e-06)
        slice_8210 = torch.ops.aten.slice.Tensor(primals_1, 1, 61, 62)
        slice_8213 = torch.ops.aten.slice.Tensor(primals_3, 1, 61, 62)
        slice_8216 = torch.ops.aten.slice.Tensor(primals_4, 1, 61, 62)
        div_122 = torch.ops.aten.div.Tensor(slice_8210, clamp_min_305);  slice_8210 = None
        mul_854 = torch.ops.aten.mul.Tensor(add_480, 0.95)
        mul_855 = torch.ops.aten.mul.Tensor(slice_8213, 0.05);  slice_8213 = None
        add_488 = torch.ops.aten.add.Tensor(mul_854, mul_855);  mul_854 = mul_855 = None
        mul_856 = torch.ops.aten.mul.Tensor(add_481, 0.95);  add_481 = None
        mul_857 = torch.ops.aten.mul.Tensor(div_122, 0.05)
        add_489 = torch.ops.aten.add.Tensor(mul_856, mul_857);  mul_856 = mul_857 = None
        sub_244 = torch.ops.aten.sub.Tensor(div_122, 1.0)
        mul_858 = torch.ops.aten.mul.Tensor(clamp_min_301, 0.95);  clamp_min_301 = None
        mul_859 = torch.ops.aten.mul.Tensor(sub_244, sub_244)
        mul_860 = torch.ops.aten.mul.Tensor(mul_859, 0.05);  mul_859 = None
        add_490 = torch.ops.aten.add.Tensor(mul_858, mul_860);  mul_858 = mul_860 = None
        clamp_min_306 = torch.ops.aten.clamp_min.default(add_490, 0.0)
        sub_245 = torch.ops.aten.sub.Tensor(add_489, 1.5)
        mul_861 = torch.ops.aten.mul.Tensor(sub_245, 4.0);  sub_245 = None
        sub_246 = torch.ops.aten.sub.Tensor(clamp_min_306, 0.1)
        mul_862 = torch.ops.aten.mul.Tensor(sub_246, 2.0);  sub_246 = None
        add_491 = torch.ops.aten.add.Tensor(mul_861, mul_862);  mul_861 = mul_862 = None
        sigmoid_61 = torch.ops.aten.sigmoid.default(add_491);  add_491 = None
        mul_863 = torch.ops.aten.mul.Tensor(sigmoid_61, 0.25)
        add_492 = torch.ops.aten.add.Tensor(mul_863, 0.01);  mul_863 = None
        add_493 = torch.ops.aten.add.Tensor(clamp_min_304, add_492);  clamp_min_304 = add_492 = None
        add_494 = torch.ops.aten.add.Tensor(add_493, clamp_min_305)
        clamp_min_307 = torch.ops.aten.clamp_min.default(add_494, 1e-06);  add_494 = None
        div_123 = torch.ops.aten.div.Tensor(add_493, clamp_min_307);  clamp_min_307 = None
        mul_864 = torch.ops.aten.mul.Tensor(add_488, slice_8216);  slice_8216 = None
        mul_865 = torch.ops.aten.mul.Tensor(mul_864, sub_244);  mul_864 = sub_244 = None
        mul_866 = torch.ops.aten.mul.Tensor(mul_865, 0.02);  mul_865 = None
        add_495 = torch.ops.aten.add.Tensor(clamp_max_60, mul_866);  clamp_max_60 = mul_866 = None
        clamp_min_308 = torch.ops.aten.clamp_min.default(add_495, -8.0)
        clamp_max_61 = torch.ops.aten.clamp_max.default(clamp_min_308, 8.0);  clamp_min_308 = None
        exp_123 = torch.ops.aten.exp.default(clamp_max_61)
        sub_247 = torch.ops.aten.sub.Tensor(1.0, div_123)
        mul_867 = torch.ops.aten.mul.Tensor(sub_247, add_493);  sub_247 = None
        clamp_min_309 = torch.ops.aten.clamp_min.default(mul_867, 1e-06);  mul_867 = None
        slice_8222 = torch.ops.aten.slice.Tensor(slice_scatter_1621, 1, 61, 62)
        copy_549 = torch.ops.aten.copy.default(slice_8222, div_123);  slice_8222 = div_123 = None
        slice_scatter_1648 = torch.ops.aten.slice_scatter.default(slice_scatter_1621, copy_549, 1, 61, 62);  slice_scatter_1621 = copy_549 = None
        slice_8236 = torch.ops.aten.slice.Tensor(slice_scatter_1624, 1, 61, 62)
        copy_550 = torch.ops.aten.copy.default(slice_8236, div_122);  slice_8236 = None
        slice_scatter_1651 = torch.ops.aten.slice_scatter.default(slice_scatter_1624, copy_550, 1, 61, 62);  slice_scatter_1624 = copy_550 = None
        slice_8250 = torch.ops.aten.slice.Tensor(slice_scatter_1627, 1, 61, 62)
        copy_551 = torch.ops.aten.copy.default(slice_8250, sigmoid_61);  slice_8250 = None
        slice_scatter_1654 = torch.ops.aten.slice_scatter.default(slice_scatter_1627, copy_551, 1, 61, 62);  slice_scatter_1627 = copy_551 = None
        slice_8264 = torch.ops.aten.slice.Tensor(slice_scatter_1630, 1, 61, 62)
        copy_552 = torch.ops.aten.copy.default(slice_8264, clamp_min_305);  slice_8264 = None
        slice_scatter_1657 = torch.ops.aten.slice_scatter.default(slice_scatter_1630, copy_552, 1, 61, 62);  slice_scatter_1630 = copy_552 = None
        slice_8278 = torch.ops.aten.slice.Tensor(slice_scatter_1633, 1, 61, 62)
        copy_553 = torch.ops.aten.copy.default(slice_8278, exp_123);  slice_8278 = None
        slice_scatter_1660 = torch.ops.aten.slice_scatter.default(slice_scatter_1633, copy_553, 1, 61, 62);  slice_scatter_1633 = copy_553 = None
        slice_8292 = torch.ops.aten.slice.Tensor(slice_scatter_1636, 1, 61, 62)
        copy_554 = torch.ops.aten.copy.default(slice_8292, clamp_min_309);  slice_8292 = None
        slice_scatter_1663 = torch.ops.aten.slice_scatter.default(slice_scatter_1636, copy_554, 1, 61, 62);  slice_scatter_1636 = copy_554 = None
        slice_8306 = torch.ops.aten.slice.Tensor(slice_scatter_1639, 1, 61, 62)
        copy_555 = torch.ops.aten.copy.default(slice_8306, add_489);  slice_8306 = None
        slice_scatter_1666 = torch.ops.aten.slice_scatter.default(slice_scatter_1639, copy_555, 1, 61, 62);  slice_scatter_1639 = copy_555 = None
        slice_8320 = torch.ops.aten.slice.Tensor(slice_scatter_1642, 1, 61, 62)
        copy_556 = torch.ops.aten.copy.default(slice_8320, clamp_min_306);  slice_8320 = None
        slice_scatter_1669 = torch.ops.aten.slice_scatter.default(slice_scatter_1642, copy_556, 1, 61, 62);  slice_scatter_1642 = copy_556 = None
        slice_8334 = torch.ops.aten.slice.Tensor(slice_scatter_1645, 1, 61, 62)
        copy_557 = torch.ops.aten.copy.default(slice_8334, add_488);  slice_8334 = None
        slice_scatter_1672 = torch.ops.aten.slice_scatter.default(slice_scatter_1645, copy_557, 1, 61, 62);  slice_scatter_1645 = copy_557 = None
        clamp_min_310 = torch.ops.aten.clamp_min.default(exp_123, 1e-06)
        slice_8345 = torch.ops.aten.slice.Tensor(primals_1, 1, 62, 63)
        slice_8348 = torch.ops.aten.slice.Tensor(primals_3, 1, 62, 63)
        slice_8351 = torch.ops.aten.slice.Tensor(primals_4, 1, 62, 63)
        div_124 = torch.ops.aten.div.Tensor(slice_8345, clamp_min_310);  slice_8345 = None
        mul_868 = torch.ops.aten.mul.Tensor(add_488, 0.95)
        mul_869 = torch.ops.aten.mul.Tensor(slice_8348, 0.05);  slice_8348 = None
        add_496 = torch.ops.aten.add.Tensor(mul_868, mul_869);  mul_868 = mul_869 = None
        mul_870 = torch.ops.aten.mul.Tensor(add_489, 0.95);  add_489 = None
        mul_871 = torch.ops.aten.mul.Tensor(div_124, 0.05)
        add_497 = torch.ops.aten.add.Tensor(mul_870, mul_871);  mul_870 = mul_871 = None
        sub_248 = torch.ops.aten.sub.Tensor(div_124, 1.0)
        mul_872 = torch.ops.aten.mul.Tensor(clamp_min_306, 0.95);  clamp_min_306 = None
        mul_873 = torch.ops.aten.mul.Tensor(sub_248, sub_248)
        mul_874 = torch.ops.aten.mul.Tensor(mul_873, 0.05);  mul_873 = None
        add_498 = torch.ops.aten.add.Tensor(mul_872, mul_874);  mul_872 = mul_874 = None
        clamp_min_311 = torch.ops.aten.clamp_min.default(add_498, 0.0)
        sub_249 = torch.ops.aten.sub.Tensor(add_497, 1.5)
        mul_875 = torch.ops.aten.mul.Tensor(sub_249, 4.0);  sub_249 = None
        sub_250 = torch.ops.aten.sub.Tensor(clamp_min_311, 0.1)
        mul_876 = torch.ops.aten.mul.Tensor(sub_250, 2.0);  sub_250 = None
        add_499 = torch.ops.aten.add.Tensor(mul_875, mul_876);  mul_875 = mul_876 = None
        sigmoid_62 = torch.ops.aten.sigmoid.default(add_499);  add_499 = None
        mul_877 = torch.ops.aten.mul.Tensor(sigmoid_62, 0.25)
        add_500 = torch.ops.aten.add.Tensor(mul_877, 0.01);  mul_877 = None
        add_501 = torch.ops.aten.add.Tensor(clamp_min_309, add_500);  clamp_min_309 = add_500 = None
        add_502 = torch.ops.aten.add.Tensor(add_501, clamp_min_310)
        clamp_min_312 = torch.ops.aten.clamp_min.default(add_502, 1e-06);  add_502 = None
        div_125 = torch.ops.aten.div.Tensor(add_501, clamp_min_312);  clamp_min_312 = None
        mul_878 = torch.ops.aten.mul.Tensor(add_496, slice_8351);  slice_8351 = None
        mul_879 = torch.ops.aten.mul.Tensor(mul_878, sub_248);  mul_878 = sub_248 = None
        mul_880 = torch.ops.aten.mul.Tensor(mul_879, 0.02);  mul_879 = None
        add_503 = torch.ops.aten.add.Tensor(clamp_max_61, mul_880);  clamp_max_61 = mul_880 = None
        clamp_min_313 = torch.ops.aten.clamp_min.default(add_503, -8.0)
        clamp_max_62 = torch.ops.aten.clamp_max.default(clamp_min_313, 8.0);  clamp_min_313 = None
        exp_125 = torch.ops.aten.exp.default(clamp_max_62)
        sub_251 = torch.ops.aten.sub.Tensor(1.0, div_125)
        mul_881 = torch.ops.aten.mul.Tensor(sub_251, add_501);  sub_251 = None
        clamp_min_314 = torch.ops.aten.clamp_min.default(mul_881, 1e-06);  mul_881 = None
        slice_8357 = torch.ops.aten.slice.Tensor(slice_scatter_1648, 1, 62, 63)
        copy_558 = torch.ops.aten.copy.default(slice_8357, div_125);  slice_8357 = div_125 = None
        slice_scatter_1675 = torch.ops.aten.slice_scatter.default(slice_scatter_1648, copy_558, 1, 62, 63);  slice_scatter_1648 = copy_558 = None
        slice_8371 = torch.ops.aten.slice.Tensor(slice_scatter_1651, 1, 62, 63)
        copy_559 = torch.ops.aten.copy.default(slice_8371, div_124);  slice_8371 = None
        slice_scatter_1678 = torch.ops.aten.slice_scatter.default(slice_scatter_1651, copy_559, 1, 62, 63);  slice_scatter_1651 = copy_559 = None
        slice_8385 = torch.ops.aten.slice.Tensor(slice_scatter_1654, 1, 62, 63)
        copy_560 = torch.ops.aten.copy.default(slice_8385, sigmoid_62);  slice_8385 = None
        slice_scatter_1681 = torch.ops.aten.slice_scatter.default(slice_scatter_1654, copy_560, 1, 62, 63);  slice_scatter_1654 = copy_560 = None
        slice_8399 = torch.ops.aten.slice.Tensor(slice_scatter_1657, 1, 62, 63)
        copy_561 = torch.ops.aten.copy.default(slice_8399, clamp_min_310);  slice_8399 = None
        slice_scatter_1684 = torch.ops.aten.slice_scatter.default(slice_scatter_1657, copy_561, 1, 62, 63);  slice_scatter_1657 = copy_561 = None
        slice_8413 = torch.ops.aten.slice.Tensor(slice_scatter_1660, 1, 62, 63)
        copy_562 = torch.ops.aten.copy.default(slice_8413, exp_125);  slice_8413 = None
        slice_scatter_1687 = torch.ops.aten.slice_scatter.default(slice_scatter_1660, copy_562, 1, 62, 63);  slice_scatter_1660 = copy_562 = None
        slice_8427 = torch.ops.aten.slice.Tensor(slice_scatter_1663, 1, 62, 63)
        copy_563 = torch.ops.aten.copy.default(slice_8427, clamp_min_314);  slice_8427 = None
        slice_scatter_1690 = torch.ops.aten.slice_scatter.default(slice_scatter_1663, copy_563, 1, 62, 63);  slice_scatter_1663 = copy_563 = None
        slice_8441 = torch.ops.aten.slice.Tensor(slice_scatter_1666, 1, 62, 63)
        copy_564 = torch.ops.aten.copy.default(slice_8441, add_497);  slice_8441 = None
        slice_scatter_1693 = torch.ops.aten.slice_scatter.default(slice_scatter_1666, copy_564, 1, 62, 63);  slice_scatter_1666 = copy_564 = None
        slice_8455 = torch.ops.aten.slice.Tensor(slice_scatter_1669, 1, 62, 63)
        copy_565 = torch.ops.aten.copy.default(slice_8455, clamp_min_311);  slice_8455 = None
        slice_scatter_1696 = torch.ops.aten.slice_scatter.default(slice_scatter_1669, copy_565, 1, 62, 63);  slice_scatter_1669 = copy_565 = None
        slice_8469 = torch.ops.aten.slice.Tensor(slice_scatter_1672, 1, 62, 63)
        copy_566 = torch.ops.aten.copy.default(slice_8469, add_496);  slice_8469 = None
        slice_scatter_1699 = torch.ops.aten.slice_scatter.default(slice_scatter_1672, copy_566, 1, 62, 63);  slice_scatter_1672 = copy_566 = None
        clamp_min_315 = torch.ops.aten.clamp_min.default(exp_125, 1e-06)
        slice_8480 = torch.ops.aten.slice.Tensor(primals_1, 1, 63, 64);  primals_1 = None
        slice_8483 = torch.ops.aten.slice.Tensor(primals_3, 1, 63, 64);  primals_3 = None
        slice_8486 = torch.ops.aten.slice.Tensor(primals_4, 1, 63, 64)
        div_126 = torch.ops.aten.div.Tensor(slice_8480, clamp_min_315);  slice_8480 = None
        mul_882 = torch.ops.aten.mul.Tensor(add_496, 0.95)
        mul_883 = torch.ops.aten.mul.Tensor(slice_8483, 0.05);  slice_8483 = None
        add_504 = torch.ops.aten.add.Tensor(mul_882, mul_883);  mul_882 = mul_883 = None
        mul_884 = torch.ops.aten.mul.Tensor(add_497, 0.95);  add_497 = None
        mul_885 = torch.ops.aten.mul.Tensor(div_126, 0.05)
        add_505 = torch.ops.aten.add.Tensor(mul_884, mul_885);  mul_884 = mul_885 = None
        sub_252 = torch.ops.aten.sub.Tensor(div_126, 1.0)
        mul_886 = torch.ops.aten.mul.Tensor(clamp_min_311, 0.95);  clamp_min_311 = None
        mul_887 = torch.ops.aten.mul.Tensor(sub_252, sub_252)
        mul_888 = torch.ops.aten.mul.Tensor(mul_887, 0.05);  mul_887 = None
        add_506 = torch.ops.aten.add.Tensor(mul_886, mul_888);  mul_886 = mul_888 = None
        clamp_min_316 = torch.ops.aten.clamp_min.default(add_506, 0.0)
        sub_253 = torch.ops.aten.sub.Tensor(add_505, 1.5)
        mul_889 = torch.ops.aten.mul.Tensor(sub_253, 4.0);  sub_253 = None
        sub_254 = torch.ops.aten.sub.Tensor(clamp_min_316, 0.1)
        mul_890 = torch.ops.aten.mul.Tensor(sub_254, 2.0);  sub_254 = None
        add_507 = torch.ops.aten.add.Tensor(mul_889, mul_890);  mul_889 = mul_890 = None
        sigmoid_63 = torch.ops.aten.sigmoid.default(add_507);  add_507 = None
        mul_891 = torch.ops.aten.mul.Tensor(sigmoid_63, 0.25)
        add_508 = torch.ops.aten.add.Tensor(mul_891, 0.01);  mul_891 = None
        add_509 = torch.ops.aten.add.Tensor(clamp_min_314, add_508);  clamp_min_314 = add_508 = None
        add_510 = torch.ops.aten.add.Tensor(add_509, clamp_min_315)
        clamp_min_317 = torch.ops.aten.clamp_min.default(add_510, 1e-06);  add_510 = None
        div_127 = torch.ops.aten.div.Tensor(add_509, clamp_min_317);  clamp_min_317 = None
        mul_892 = torch.ops.aten.mul.Tensor(add_504, slice_8486);  slice_8486 = None
        mul_893 = torch.ops.aten.mul.Tensor(mul_892, sub_252);  mul_892 = sub_252 = None
        mul_894 = torch.ops.aten.mul.Tensor(mul_893, 0.02);  mul_893 = None
        add_511 = torch.ops.aten.add.Tensor(clamp_max_62, mul_894);  clamp_max_62 = mul_894 = None
        clamp_min_318 = torch.ops.aten.clamp_min.default(add_511, -8.0)
        clamp_max_63 = torch.ops.aten.clamp_max.default(clamp_min_318, 8.0);  clamp_min_318 = None
        exp_127 = torch.ops.aten.exp.default(clamp_max_63)
        sub_255 = torch.ops.aten.sub.Tensor(1.0, div_127)
        mul_895 = torch.ops.aten.mul.Tensor(sub_255, add_509);  sub_255 = None
        clamp_min_319 = torch.ops.aten.clamp_min.default(mul_895, 1e-06);  mul_895 = None
        slice_8492 = torch.ops.aten.slice.Tensor(slice_scatter_1675, 1, 63, 64)
        copy_567 = torch.ops.aten.copy.default(slice_8492, div_127);  slice_8492 = div_127 = None
        slice_scatter_1702 = torch.ops.aten.slice_scatter.default(slice_scatter_1675, copy_567, 1, 63, 64);  slice_scatter_1675 = copy_567 = None
        slice_8506 = torch.ops.aten.slice.Tensor(slice_scatter_1678, 1, 63, 64)
        copy_568 = torch.ops.aten.copy.default(slice_8506, div_126);  slice_8506 = None
        slice_scatter_1705 = torch.ops.aten.slice_scatter.default(slice_scatter_1678, copy_568, 1, 63, 64);  slice_scatter_1678 = copy_568 = None
        slice_8520 = torch.ops.aten.slice.Tensor(slice_scatter_1681, 1, 63, 64)
        copy_569 = torch.ops.aten.copy.default(slice_8520, sigmoid_63);  slice_8520 = None
        slice_scatter_1708 = torch.ops.aten.slice_scatter.default(slice_scatter_1681, copy_569, 1, 63, 64);  slice_scatter_1681 = copy_569 = None
        slice_8534 = torch.ops.aten.slice.Tensor(slice_scatter_1684, 1, 63, 64)
        copy_570 = torch.ops.aten.copy.default(slice_8534, clamp_min_315);  slice_8534 = None
        slice_scatter_1711 = torch.ops.aten.slice_scatter.default(slice_scatter_1684, copy_570, 1, 63, 64);  slice_scatter_1684 = copy_570 = None
        slice_8548 = torch.ops.aten.slice.Tensor(slice_scatter_1687, 1, 63, 64)
        copy_571 = torch.ops.aten.copy.default(slice_8548, exp_127);  slice_8548 = None
        slice_scatter_1714 = torch.ops.aten.slice_scatter.default(slice_scatter_1687, copy_571, 1, 63, 64);  slice_scatter_1687 = copy_571 = None
        slice_8562 = torch.ops.aten.slice.Tensor(slice_scatter_1690, 1, 63, 64)
        copy_572 = torch.ops.aten.copy.default(slice_8562, clamp_min_319);  slice_8562 = None
        slice_scatter_1717 = torch.ops.aten.slice_scatter.default(slice_scatter_1690, copy_572, 1, 63, 64);  slice_scatter_1690 = copy_572 = None
        slice_8576 = torch.ops.aten.slice.Tensor(slice_scatter_1693, 1, 63, 64)
        copy_573 = torch.ops.aten.copy.default(slice_8576, add_505);  slice_8576 = None
        slice_scatter_1720 = torch.ops.aten.slice_scatter.default(slice_scatter_1693, copy_573, 1, 63, 64);  slice_scatter_1693 = copy_573 = None
        slice_8590 = torch.ops.aten.slice.Tensor(slice_scatter_1696, 1, 63, 64)
        copy_574 = torch.ops.aten.copy.default(slice_8590, clamp_min_316);  slice_8590 = None
        slice_scatter_1723 = torch.ops.aten.slice_scatter.default(slice_scatter_1696, copy_574, 1, 63, 64);  slice_scatter_1696 = copy_574 = None
        slice_8604 = torch.ops.aten.slice.Tensor(slice_scatter_1699, 1, 63, 64)
        copy_575 = torch.ops.aten.copy.default(slice_8604, add_504);  slice_8604 = None
        slice_scatter_1726 = torch.ops.aten.slice_scatter.default(slice_scatter_1699, copy_575, 1, 63, 64);  slice_scatter_1699 = copy_575 = None
        ge_1 = torch.ops.aten.ge.Scalar(add_511, -8.0)
        le = torch.ops.aten.le.Scalar(add_511, 8.0);  add_511 = None
        logical_and = torch.ops.aten.logical_and.default(ge_1, le);  ge_1 = le = None
        ge_3 = torch.ops.aten.ge.Scalar(add_506, 0.0);  add_506 = None
        ge_6 = torch.ops.aten.ge.Scalar(add_503, -8.0)
        le_1 = torch.ops.aten.le.Scalar(add_503, 8.0);  add_503 = None
        logical_and_1 = torch.ops.aten.logical_and.default(ge_6, le_1);  ge_6 = le_1 = None
        ge_8 = torch.ops.aten.ge.Scalar(add_498, 0.0);  add_498 = None
        ge_11 = torch.ops.aten.ge.Scalar(add_495, -8.0)
        le_2 = torch.ops.aten.le.Scalar(add_495, 8.0);  add_495 = None
        logical_and_2 = torch.ops.aten.logical_and.default(ge_11, le_2);  ge_11 = le_2 = None
        ge_13 = torch.ops.aten.ge.Scalar(add_490, 0.0);  add_490 = None
        ge_16 = torch.ops.aten.ge.Scalar(add_487, -8.0)
        le_3 = torch.ops.aten.le.Scalar(add_487, 8.0);  add_487 = None
        logical_and_3 = torch.ops.aten.logical_and.default(ge_16, le_3);  ge_16 = le_3 = None
        ge_18 = torch.ops.aten.ge.Scalar(add_482, 0.0);  add_482 = None
        ge_21 = torch.ops.aten.ge.Scalar(add_479, -8.0)
        le_4 = torch.ops.aten.le.Scalar(add_479, 8.0);  add_479 = None
        logical_and_4 = torch.ops.aten.logical_and.default(ge_21, le_4);  ge_21 = le_4 = None
        ge_23 = torch.ops.aten.ge.Scalar(add_474, 0.0);  add_474 = None
        ge_26 = torch.ops.aten.ge.Scalar(add_471, -8.0)
        le_5 = torch.ops.aten.le.Scalar(add_471, 8.0);  add_471 = None
        logical_and_5 = torch.ops.aten.logical_and.default(ge_26, le_5);  ge_26 = le_5 = None
        ge_28 = torch.ops.aten.ge.Scalar(add_466, 0.0);  add_466 = None
        ge_31 = torch.ops.aten.ge.Scalar(add_463, -8.0)
        le_6 = torch.ops.aten.le.Scalar(add_463, 8.0);  add_463 = None
        logical_and_6 = torch.ops.aten.logical_and.default(ge_31, le_6);  ge_31 = le_6 = None
        ge_33 = torch.ops.aten.ge.Scalar(add_458, 0.0);  add_458 = None
        ge_36 = torch.ops.aten.ge.Scalar(add_455, -8.0)
        le_7 = torch.ops.aten.le.Scalar(add_455, 8.0);  add_455 = None
        logical_and_7 = torch.ops.aten.logical_and.default(ge_36, le_7);  ge_36 = le_7 = None
        ge_38 = torch.ops.aten.ge.Scalar(add_450, 0.0);  add_450 = None
        ge_41 = torch.ops.aten.ge.Scalar(add_447, -8.0)
        le_8 = torch.ops.aten.le.Scalar(add_447, 8.0);  add_447 = None
        logical_and_8 = torch.ops.aten.logical_and.default(ge_41, le_8);  ge_41 = le_8 = None
        ge_43 = torch.ops.aten.ge.Scalar(add_442, 0.0);  add_442 = None
        ge_46 = torch.ops.aten.ge.Scalar(add_439, -8.0)
        le_9 = torch.ops.aten.le.Scalar(add_439, 8.0);  add_439 = None
        logical_and_9 = torch.ops.aten.logical_and.default(ge_46, le_9);  ge_46 = le_9 = None
        ge_48 = torch.ops.aten.ge.Scalar(add_434, 0.0);  add_434 = None
        ge_51 = torch.ops.aten.ge.Scalar(add_431, -8.0)
        le_10 = torch.ops.aten.le.Scalar(add_431, 8.0);  add_431 = None
        logical_and_10 = torch.ops.aten.logical_and.default(ge_51, le_10);  ge_51 = le_10 = None
        ge_53 = torch.ops.aten.ge.Scalar(add_426, 0.0);  add_426 = None
        ge_56 = torch.ops.aten.ge.Scalar(add_423, -8.0)
        le_11 = torch.ops.aten.le.Scalar(add_423, 8.0);  add_423 = None
        logical_and_11 = torch.ops.aten.logical_and.default(ge_56, le_11);  ge_56 = le_11 = None
        ge_58 = torch.ops.aten.ge.Scalar(add_418, 0.0);  add_418 = None
        ge_61 = torch.ops.aten.ge.Scalar(add_415, -8.0)
        le_12 = torch.ops.aten.le.Scalar(add_415, 8.0);  add_415 = None
        logical_and_12 = torch.ops.aten.logical_and.default(ge_61, le_12);  ge_61 = le_12 = None
        ge_63 = torch.ops.aten.ge.Scalar(add_410, 0.0);  add_410 = None
        ge_66 = torch.ops.aten.ge.Scalar(add_407, -8.0)
        le_13 = torch.ops.aten.le.Scalar(add_407, 8.0);  add_407 = None
        logical_and_13 = torch.ops.aten.logical_and.default(ge_66, le_13);  ge_66 = le_13 = None
        ge_68 = torch.ops.aten.ge.Scalar(add_402, 0.0);  add_402 = None
        ge_71 = torch.ops.aten.ge.Scalar(add_399, -8.0)
        le_14 = torch.ops.aten.le.Scalar(add_399, 8.0);  add_399 = None
        logical_and_14 = torch.ops.aten.logical_and.default(ge_71, le_14);  ge_71 = le_14 = None
        ge_73 = torch.ops.aten.ge.Scalar(add_394, 0.0);  add_394 = None
        ge_76 = torch.ops.aten.ge.Scalar(add_391, -8.0)
        le_15 = torch.ops.aten.le.Scalar(add_391, 8.0);  add_391 = None
        logical_and_15 = torch.ops.aten.logical_and.default(ge_76, le_15);  ge_76 = le_15 = None
        ge_78 = torch.ops.aten.ge.Scalar(add_386, 0.0);  add_386 = None
        ge_81 = torch.ops.aten.ge.Scalar(add_383, -8.0)
        le_16 = torch.ops.aten.le.Scalar(add_383, 8.0);  add_383 = None
        logical_and_16 = torch.ops.aten.logical_and.default(ge_81, le_16);  ge_81 = le_16 = None
        ge_83 = torch.ops.aten.ge.Scalar(add_378, 0.0);  add_378 = None
        ge_86 = torch.ops.aten.ge.Scalar(add_375, -8.0)
        le_17 = torch.ops.aten.le.Scalar(add_375, 8.0);  add_375 = None
        logical_and_17 = torch.ops.aten.logical_and.default(ge_86, le_17);  ge_86 = le_17 = None
        ge_88 = torch.ops.aten.ge.Scalar(add_370, 0.0);  add_370 = None
        ge_91 = torch.ops.aten.ge.Scalar(add_367, -8.0)
        le_18 = torch.ops.aten.le.Scalar(add_367, 8.0);  add_367 = None
        logical_and_18 = torch.ops.aten.logical_and.default(ge_91, le_18);  ge_91 = le_18 = None
        ge_93 = torch.ops.aten.ge.Scalar(add_362, 0.0);  add_362 = None
        ge_96 = torch.ops.aten.ge.Scalar(add_359, -8.0)
        le_19 = torch.ops.aten.le.Scalar(add_359, 8.0);  add_359 = None
        logical_and_19 = torch.ops.aten.logical_and.default(ge_96, le_19);  ge_96 = le_19 = None
        ge_98 = torch.ops.aten.ge.Scalar(add_354, 0.0);  add_354 = None
        ge_101 = torch.ops.aten.ge.Scalar(add_351, -8.0)
        le_20 = torch.ops.aten.le.Scalar(add_351, 8.0);  add_351 = None
        logical_and_20 = torch.ops.aten.logical_and.default(ge_101, le_20);  ge_101 = le_20 = None
        ge_103 = torch.ops.aten.ge.Scalar(add_346, 0.0);  add_346 = None
        ge_106 = torch.ops.aten.ge.Scalar(add_343, -8.0)
        le_21 = torch.ops.aten.le.Scalar(add_343, 8.0);  add_343 = None
        logical_and_21 = torch.ops.aten.logical_and.default(ge_106, le_21);  ge_106 = le_21 = None
        ge_108 = torch.ops.aten.ge.Scalar(add_338, 0.0);  add_338 = None
        ge_111 = torch.ops.aten.ge.Scalar(add_335, -8.0)
        le_22 = torch.ops.aten.le.Scalar(add_335, 8.0);  add_335 = None
        logical_and_22 = torch.ops.aten.logical_and.default(ge_111, le_22);  ge_111 = le_22 = None
        ge_113 = torch.ops.aten.ge.Scalar(add_330, 0.0);  add_330 = None
        ge_116 = torch.ops.aten.ge.Scalar(add_327, -8.0)
        le_23 = torch.ops.aten.le.Scalar(add_327, 8.0);  add_327 = None
        logical_and_23 = torch.ops.aten.logical_and.default(ge_116, le_23);  ge_116 = le_23 = None
        ge_118 = torch.ops.aten.ge.Scalar(add_322, 0.0);  add_322 = None
        ge_121 = torch.ops.aten.ge.Scalar(add_319, -8.0)
        le_24 = torch.ops.aten.le.Scalar(add_319, 8.0);  add_319 = None
        logical_and_24 = torch.ops.aten.logical_and.default(ge_121, le_24);  ge_121 = le_24 = None
        ge_123 = torch.ops.aten.ge.Scalar(add_314, 0.0);  add_314 = None
        ge_126 = torch.ops.aten.ge.Scalar(add_311, -8.0)
        le_25 = torch.ops.aten.le.Scalar(add_311, 8.0);  add_311 = None
        logical_and_25 = torch.ops.aten.logical_and.default(ge_126, le_25);  ge_126 = le_25 = None
        ge_128 = torch.ops.aten.ge.Scalar(add_306, 0.0);  add_306 = None
        ge_131 = torch.ops.aten.ge.Scalar(add_303, -8.0)
        le_26 = torch.ops.aten.le.Scalar(add_303, 8.0);  add_303 = None
        logical_and_26 = torch.ops.aten.logical_and.default(ge_131, le_26);  ge_131 = le_26 = None
        ge_133 = torch.ops.aten.ge.Scalar(add_298, 0.0);  add_298 = None
        ge_136 = torch.ops.aten.ge.Scalar(add_295, -8.0)
        le_27 = torch.ops.aten.le.Scalar(add_295, 8.0);  add_295 = None
        logical_and_27 = torch.ops.aten.logical_and.default(ge_136, le_27);  ge_136 = le_27 = None
        ge_138 = torch.ops.aten.ge.Scalar(add_290, 0.0);  add_290 = None
        ge_141 = torch.ops.aten.ge.Scalar(add_287, -8.0)
        le_28 = torch.ops.aten.le.Scalar(add_287, 8.0);  add_287 = None
        logical_and_28 = torch.ops.aten.logical_and.default(ge_141, le_28);  ge_141 = le_28 = None
        ge_143 = torch.ops.aten.ge.Scalar(add_282, 0.0);  add_282 = None
        ge_146 = torch.ops.aten.ge.Scalar(add_279, -8.0)
        le_29 = torch.ops.aten.le.Scalar(add_279, 8.0);  add_279 = None
        logical_and_29 = torch.ops.aten.logical_and.default(ge_146, le_29);  ge_146 = le_29 = None
        ge_148 = torch.ops.aten.ge.Scalar(add_274, 0.0);  add_274 = None
        ge_151 = torch.ops.aten.ge.Scalar(add_271, -8.0)
        le_30 = torch.ops.aten.le.Scalar(add_271, 8.0);  add_271 = None
        logical_and_30 = torch.ops.aten.logical_and.default(ge_151, le_30);  ge_151 = le_30 = None
        ge_153 = torch.ops.aten.ge.Scalar(add_266, 0.0);  add_266 = None
        ge_156 = torch.ops.aten.ge.Scalar(add_263, -8.0)
        le_31 = torch.ops.aten.le.Scalar(add_263, 8.0);  add_263 = None
        logical_and_31 = torch.ops.aten.logical_and.default(ge_156, le_31);  ge_156 = le_31 = None
        ge_158 = torch.ops.aten.ge.Scalar(add_258, 0.0);  add_258 = None
        ge_161 = torch.ops.aten.ge.Scalar(add_255, -8.0)
        le_32 = torch.ops.aten.le.Scalar(add_255, 8.0);  add_255 = None
        logical_and_32 = torch.ops.aten.logical_and.default(ge_161, le_32);  ge_161 = le_32 = None
        ge_163 = torch.ops.aten.ge.Scalar(add_250, 0.0);  add_250 = None
        ge_166 = torch.ops.aten.ge.Scalar(add_247, -8.0)
        le_33 = torch.ops.aten.le.Scalar(add_247, 8.0);  add_247 = None
        logical_and_33 = torch.ops.aten.logical_and.default(ge_166, le_33);  ge_166 = le_33 = None
        ge_168 = torch.ops.aten.ge.Scalar(add_242, 0.0);  add_242 = None
        ge_171 = torch.ops.aten.ge.Scalar(add_239, -8.0)
        le_34 = torch.ops.aten.le.Scalar(add_239, 8.0);  add_239 = None
        logical_and_34 = torch.ops.aten.logical_and.default(ge_171, le_34);  ge_171 = le_34 = None
        ge_173 = torch.ops.aten.ge.Scalar(add_234, 0.0);  add_234 = None
        ge_176 = torch.ops.aten.ge.Scalar(add_231, -8.0)
        le_35 = torch.ops.aten.le.Scalar(add_231, 8.0);  add_231 = None
        logical_and_35 = torch.ops.aten.logical_and.default(ge_176, le_35);  ge_176 = le_35 = None
        ge_178 = torch.ops.aten.ge.Scalar(add_226, 0.0);  add_226 = None
        ge_181 = torch.ops.aten.ge.Scalar(add_223, -8.0)
        le_36 = torch.ops.aten.le.Scalar(add_223, 8.0);  add_223 = None
        logical_and_36 = torch.ops.aten.logical_and.default(ge_181, le_36);  ge_181 = le_36 = None
        ge_183 = torch.ops.aten.ge.Scalar(add_218, 0.0);  add_218 = None
        ge_186 = torch.ops.aten.ge.Scalar(add_215, -8.0)
        le_37 = torch.ops.aten.le.Scalar(add_215, 8.0);  add_215 = None
        logical_and_37 = torch.ops.aten.logical_and.default(ge_186, le_37);  ge_186 = le_37 = None
        ge_188 = torch.ops.aten.ge.Scalar(add_210, 0.0);  add_210 = None
        ge_191 = torch.ops.aten.ge.Scalar(add_207, -8.0)
        le_38 = torch.ops.aten.le.Scalar(add_207, 8.0);  add_207 = None
        logical_and_38 = torch.ops.aten.logical_and.default(ge_191, le_38);  ge_191 = le_38 = None
        ge_193 = torch.ops.aten.ge.Scalar(add_202, 0.0);  add_202 = None
        ge_196 = torch.ops.aten.ge.Scalar(add_199, -8.0)
        le_39 = torch.ops.aten.le.Scalar(add_199, 8.0);  add_199 = None
        logical_and_39 = torch.ops.aten.logical_and.default(ge_196, le_39);  ge_196 = le_39 = None
        ge_198 = torch.ops.aten.ge.Scalar(add_194, 0.0);  add_194 = None
        ge_201 = torch.ops.aten.ge.Scalar(add_191, -8.0)
        le_40 = torch.ops.aten.le.Scalar(add_191, 8.0);  add_191 = None
        logical_and_40 = torch.ops.aten.logical_and.default(ge_201, le_40);  ge_201 = le_40 = None
        ge_203 = torch.ops.aten.ge.Scalar(add_186, 0.0);  add_186 = None
        ge_206 = torch.ops.aten.ge.Scalar(add_183, -8.0)
        le_41 = torch.ops.aten.le.Scalar(add_183, 8.0);  add_183 = None
        logical_and_41 = torch.ops.aten.logical_and.default(ge_206, le_41);  ge_206 = le_41 = None
        ge_208 = torch.ops.aten.ge.Scalar(add_178, 0.0);  add_178 = None
        ge_211 = torch.ops.aten.ge.Scalar(add_175, -8.0)
        le_42 = torch.ops.aten.le.Scalar(add_175, 8.0);  add_175 = None
        logical_and_42 = torch.ops.aten.logical_and.default(ge_211, le_42);  ge_211 = le_42 = None
        ge_213 = torch.ops.aten.ge.Scalar(add_170, 0.0);  add_170 = None
        ge_216 = torch.ops.aten.ge.Scalar(add_167, -8.0)
        le_43 = torch.ops.aten.le.Scalar(add_167, 8.0);  add_167 = None
        logical_and_43 = torch.ops.aten.logical_and.default(ge_216, le_43);  ge_216 = le_43 = None
        ge_218 = torch.ops.aten.ge.Scalar(add_162, 0.0);  add_162 = None
        ge_221 = torch.ops.aten.ge.Scalar(add_159, -8.0)
        le_44 = torch.ops.aten.le.Scalar(add_159, 8.0);  add_159 = None
        logical_and_44 = torch.ops.aten.logical_and.default(ge_221, le_44);  ge_221 = le_44 = None
        ge_223 = torch.ops.aten.ge.Scalar(add_154, 0.0);  add_154 = None
        ge_226 = torch.ops.aten.ge.Scalar(add_151, -8.0)
        le_45 = torch.ops.aten.le.Scalar(add_151, 8.0);  add_151 = None
        logical_and_45 = torch.ops.aten.logical_and.default(ge_226, le_45);  ge_226 = le_45 = None
        ge_228 = torch.ops.aten.ge.Scalar(add_146, 0.0);  add_146 = None
        ge_231 = torch.ops.aten.ge.Scalar(add_143, -8.0)
        le_46 = torch.ops.aten.le.Scalar(add_143, 8.0);  add_143 = None
        logical_and_46 = torch.ops.aten.logical_and.default(ge_231, le_46);  ge_231 = le_46 = None
        ge_233 = torch.ops.aten.ge.Scalar(add_138, 0.0);  add_138 = None
        ge_236 = torch.ops.aten.ge.Scalar(add_135, -8.0)
        le_47 = torch.ops.aten.le.Scalar(add_135, 8.0);  add_135 = None
        logical_and_47 = torch.ops.aten.logical_and.default(ge_236, le_47);  ge_236 = le_47 = None
        ge_238 = torch.ops.aten.ge.Scalar(add_130, 0.0);  add_130 = None
        ge_241 = torch.ops.aten.ge.Scalar(add_127, -8.0)
        le_48 = torch.ops.aten.le.Scalar(add_127, 8.0);  add_127 = None
        logical_and_48 = torch.ops.aten.logical_and.default(ge_241, le_48);  ge_241 = le_48 = None
        ge_243 = torch.ops.aten.ge.Scalar(add_122, 0.0);  add_122 = None
        ge_246 = torch.ops.aten.ge.Scalar(add_119, -8.0)
        le_49 = torch.ops.aten.le.Scalar(add_119, 8.0);  add_119 = None
        logical_and_49 = torch.ops.aten.logical_and.default(ge_246, le_49);  ge_246 = le_49 = None
        ge_248 = torch.ops.aten.ge.Scalar(add_114, 0.0);  add_114 = None
        ge_251 = torch.ops.aten.ge.Scalar(add_111, -8.0)
        le_50 = torch.ops.aten.le.Scalar(add_111, 8.0);  add_111 = None
        logical_and_50 = torch.ops.aten.logical_and.default(ge_251, le_50);  ge_251 = le_50 = None
        ge_253 = torch.ops.aten.ge.Scalar(add_106, 0.0);  add_106 = None
        ge_256 = torch.ops.aten.ge.Scalar(add_103, -8.0)
        le_51 = torch.ops.aten.le.Scalar(add_103, 8.0);  add_103 = None
        logical_and_51 = torch.ops.aten.logical_and.default(ge_256, le_51);  ge_256 = le_51 = None
        ge_258 = torch.ops.aten.ge.Scalar(add_98, 0.0);  add_98 = None
        ge_261 = torch.ops.aten.ge.Scalar(add_95, -8.0)
        le_52 = torch.ops.aten.le.Scalar(add_95, 8.0);  add_95 = None
        logical_and_52 = torch.ops.aten.logical_and.default(ge_261, le_52);  ge_261 = le_52 = None
        ge_263 = torch.ops.aten.ge.Scalar(add_90, 0.0);  add_90 = None
        ge_266 = torch.ops.aten.ge.Scalar(add_87, -8.0)
        le_53 = torch.ops.aten.le.Scalar(add_87, 8.0);  add_87 = None
        logical_and_53 = torch.ops.aten.logical_and.default(ge_266, le_53);  ge_266 = le_53 = None
        ge_268 = torch.ops.aten.ge.Scalar(add_82, 0.0);  add_82 = None
        ge_271 = torch.ops.aten.ge.Scalar(add_79, -8.0)
        le_54 = torch.ops.aten.le.Scalar(add_79, 8.0);  add_79 = None
        logical_and_54 = torch.ops.aten.logical_and.default(ge_271, le_54);  ge_271 = le_54 = None
        ge_273 = torch.ops.aten.ge.Scalar(add_74, 0.0);  add_74 = None
        ge_276 = torch.ops.aten.ge.Scalar(add_71, -8.0)
        le_55 = torch.ops.aten.le.Scalar(add_71, 8.0);  add_71 = None
        logical_and_55 = torch.ops.aten.logical_and.default(ge_276, le_55);  ge_276 = le_55 = None
        ge_278 = torch.ops.aten.ge.Scalar(add_66, 0.0);  add_66 = None
        ge_281 = torch.ops.aten.ge.Scalar(add_63, -8.0)
        le_56 = torch.ops.aten.le.Scalar(add_63, 8.0);  add_63 = None
        logical_and_56 = torch.ops.aten.logical_and.default(ge_281, le_56);  ge_281 = le_56 = None
        ge_283 = torch.ops.aten.ge.Scalar(add_58, 0.0);  add_58 = None
        ge_286 = torch.ops.aten.ge.Scalar(add_55, -8.0)
        le_57 = torch.ops.aten.le.Scalar(add_55, 8.0);  add_55 = None
        logical_and_57 = torch.ops.aten.logical_and.default(ge_286, le_57);  ge_286 = le_57 = None
        ge_288 = torch.ops.aten.ge.Scalar(add_50, 0.0);  add_50 = None
        ge_291 = torch.ops.aten.ge.Scalar(add_47, -8.0)
        le_58 = torch.ops.aten.le.Scalar(add_47, 8.0);  add_47 = None
        logical_and_58 = torch.ops.aten.logical_and.default(ge_291, le_58);  ge_291 = le_58 = None
        ge_293 = torch.ops.aten.ge.Scalar(add_42, 0.0);  add_42 = None
        ge_296 = torch.ops.aten.ge.Scalar(add_39, -8.0)
        le_59 = torch.ops.aten.le.Scalar(add_39, 8.0);  add_39 = None
        logical_and_59 = torch.ops.aten.logical_and.default(ge_296, le_59);  ge_296 = le_59 = None
        ge_298 = torch.ops.aten.ge.Scalar(add_34, 0.0);  add_34 = None
        ge_301 = torch.ops.aten.ge.Scalar(add_31, -8.0)
        le_60 = torch.ops.aten.le.Scalar(add_31, 8.0);  add_31 = None
        logical_and_60 = torch.ops.aten.logical_and.default(ge_301, le_60);  ge_301 = le_60 = None
        ge_303 = torch.ops.aten.ge.Scalar(add_26, 0.0);  add_26 = None
        ge_306 = torch.ops.aten.ge.Scalar(add_23, -8.0)
        le_61 = torch.ops.aten.le.Scalar(add_23, 8.0);  add_23 = None
        logical_and_61 = torch.ops.aten.logical_and.default(ge_306, le_61);  ge_306 = le_61 = None
        ge_308 = torch.ops.aten.ge.Scalar(add_18, 0.0);  add_18 = None
        ge_311 = torch.ops.aten.ge.Scalar(add_15, -8.0)
        le_62 = torch.ops.aten.le.Scalar(add_15, 8.0);  add_15 = None
        logical_and_62 = torch.ops.aten.logical_and.default(ge_311, le_62);  ge_311 = le_62 = None
        ge_313 = torch.ops.aten.ge.Scalar(add_10, 0.0);  add_10 = None
        ge_318 = torch.ops.aten.ge.Scalar(add_2, 0.0);  add_2 = None
        return (slice_scatter_1702, slice_scatter_1705, slice_scatter_1708, slice_scatter_1711, slice_scatter_1714, slice_scatter_1717, slice_scatter_1720, slice_scatter_1723, slice_scatter_1726, clamp_max_63, clamp_min_319, add_505, clamp_min_316, add_504, primals_2, primals_4, primals_8, div, add, sigmoid, clamp_min_5, div_2, add_8, sigmoid_1, add_13, exp_3, clamp_min_10, div_4, add_16, sigmoid_2, add_21, exp_5, clamp_min_15, div_6, add_24, sigmoid_3, add_29, exp_7, clamp_min_20, div_8, add_32, sigmoid_4, add_37, exp_9, clamp_min_25, div_10, add_40, sigmoid_5, add_45, exp_11, clamp_min_30, div_12, add_48, sigmoid_6, add_53, exp_13, clamp_min_35, div_14, add_56, sigmoid_7, add_61, exp_15, clamp_min_40, div_16, add_64, sigmoid_8, add_69, exp_17, clamp_min_45, div_18, add_72, sigmoid_9, add_77, exp_19, clamp_min_50, div_20, add_80, sigmoid_10, add_85, exp_21, clamp_min_55, div_22, add_88, sigmoid_11, add_93, exp_23, clamp_min_60, div_24, add_96, sigmoid_12, add_101, exp_25, clamp_min_65, div_26, add_104, sigmoid_13, add_109, exp_27, clamp_min_70, div_28, add_112, sigmoid_14, add_117, exp_29, clamp_min_75, div_30, add_120, sigmoid_15, add_125, exp_31, clamp_min_80, div_32, add_128, sigmoid_16, add_133, exp_33, clamp_min_85, div_34, add_136, sigmoid_17, add_141, exp_35, clamp_min_90, div_36, add_144, sigmoid_18, add_149, exp_37, clamp_min_95, div_38, add_152, sigmoid_19, add_157, exp_39, clamp_min_100, div_40, add_160, sigmoid_20, add_165, exp_41, clamp_min_105, div_42, add_168, sigmoid_21, add_173, exp_43, clamp_min_110, div_44, add_176, sigmoid_22, add_181, exp_45, clamp_min_115, div_46, add_184, sigmoid_23, add_189, exp_47, clamp_min_120, div_48, add_192, sigmoid_24, add_197, exp_49, clamp_min_125, div_50, add_200, sigmoid_25, add_205, exp_51, clamp_min_130, div_52, add_208, sigmoid_26, add_213, exp_53, clamp_min_135, div_54, add_216, sigmoid_27, add_221, exp_55, clamp_min_140, div_56, add_224, sigmoid_28, add_229, exp_57, clamp_min_145, div_58, add_232, sigmoid_29, add_237, exp_59, clamp_min_150, div_60, add_240, sigmoid_30, add_245, exp_61, clamp_min_155, div_62, add_248, sigmoid_31, add_253, exp_63, clamp_min_160, div_64, add_256, sigmoid_32, add_261, exp_65, clamp_min_165, div_66, add_264, sigmoid_33, add_269, exp_67, clamp_min_170, div_68, add_272, sigmoid_34, add_277, exp_69, clamp_min_175, div_70, add_280, sigmoid_35, add_285, exp_71, clamp_min_180, div_72, add_288, sigmoid_36, add_293, exp_73, clamp_min_185, div_74, add_296, sigmoid_37, add_301, exp_75, clamp_min_190, div_76, add_304, sigmoid_38, add_309, exp_77, clamp_min_195, div_78, add_312, sigmoid_39, add_317, exp_79, clamp_min_200, div_80, add_320, sigmoid_40, add_325, exp_81, clamp_min_205, div_82, add_328, sigmoid_41, add_333, exp_83, clamp_min_210, div_84, add_336, sigmoid_42, add_341, exp_85, clamp_min_215, div_86, add_344, sigmoid_43, add_349, exp_87, clamp_min_220, div_88, add_352, sigmoid_44, add_357, exp_89, clamp_min_225, div_90, add_360, sigmoid_45, add_365, exp_91, clamp_min_230, div_92, add_368, sigmoid_46, add_373, exp_93, clamp_min_235, div_94, add_376, sigmoid_47, add_381, exp_95, clamp_min_240, div_96, add_384, sigmoid_48, add_389, exp_97, clamp_min_245, div_98, add_392, sigmoid_49, add_397, exp_99, clamp_min_250, div_100, add_400, sigmoid_50, add_405, exp_101, clamp_min_255, div_102, add_408, sigmoid_51, add_413, exp_103, clamp_min_260, div_104, add_416, sigmoid_52, add_421, exp_105, clamp_min_265, div_106, add_424, sigmoid_53, add_429, exp_107, clamp_min_270, div_108, add_432, sigmoid_54, add_437, exp_109, clamp_min_275, div_110, add_440, sigmoid_55, add_445, exp_111, clamp_min_280, div_112, add_448, sigmoid_56, add_453, exp_113, clamp_min_285, div_114, add_456, sigmoid_57, add_461, exp_115, clamp_min_290, div_116, add_464, sigmoid_58, add_469, exp_117, clamp_min_295, div_118, add_472, sigmoid_59, add_477, exp_119, clamp_min_300, div_120, add_480, sigmoid_60, add_485, exp_121, clamp_min_305, div_122, add_488, sigmoid_61, add_493, exp_123, clamp_min_310, div_124, add_496, sigmoid_62, add_501, exp_125, clamp_min_315, div_126, add_504, sigmoid_63, add_509, exp_127, logical_and, ge_3, logical_and_1, ge_8, logical_and_2, ge_13, logical_and_3, ge_18, logical_and_4, ge_23, logical_and_5, ge_28, logical_and_6, ge_33, logical_and_7, ge_38, logical_and_8, ge_43, logical_and_9, ge_48, logical_and_10, ge_53, logical_and_11, ge_58, logical_and_12, ge_63, logical_and_13, ge_68, logical_and_14, ge_73, logical_and_15, ge_78, logical_and_16, ge_83, logical_and_17, ge_88, logical_and_18, ge_93, logical_and_19, ge_98, logical_and_20, ge_103, logical_and_21, ge_108, logical_and_22, ge_113, logical_and_23, ge_118, logical_and_24, ge_123, logical_and_25, ge_128, logical_and_26, ge_133, logical_and_27, ge_138, logical_and_28, ge_143, logical_and_29, ge_148, logical_and_30, ge_153, logical_and_31, ge_158, logical_and_32, ge_163, logical_and_33, ge_168, logical_and_34, ge_173, logical_and_35, ge_178, logical_and_36, ge_183, logical_and_37, ge_188, logical_and_38, ge_193, logical_and_39, ge_198, logical_and_40, ge_203, logical_and_41, ge_208, logical_and_42, ge_213, logical_and_43, ge_218, logical_and_44, ge_223, logical_and_45, ge_228, logical_and_46, ge_233, logical_and_47, ge_238, logical_and_48, ge_243, logical_and_49, ge_248, logical_and_50, ge_253, logical_and_51, ge_258, logical_and_52, ge_263, logical_and_53, ge_268, logical_and_54, ge_273, logical_and_55, ge_278, logical_and_56, ge_283, logical_and_57, ge_288, logical_and_58, ge_293, logical_and_59, ge_298, logical_and_60, ge_303, logical_and_61, ge_308, logical_and_62, ge_313, ge_318)
        
def load_args(reader):
    buf0 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf0, (2, 64, 1), (132, 1, 1), storage_offset=64, is_leaf=True)  # primals_1
    buf1 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf1, (2, 1, 1), is_leaf=True)  # primals_2
    buf2 = reader.storage(None, 528, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf2, (2, 64, 1), (132, 1, 1), dtype=torch.bfloat16, storage_offset=64, is_leaf=True)  # primals_3
    buf3 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf3, (2, 64, 1), (132, 1, 1), storage_offset=64, is_leaf=True)  # primals_4
    buf4 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf4, (2, 1, 1), is_leaf=True)  # primals_5
    buf5 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf5, (2, 1, 1), is_leaf=True)  # primals_6
    buf6 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf6, (2, 1, 1), is_leaf=True)  # primals_7
    buf7 = reader.storage(None, 8, device=device(type='cuda', index=0))
    reader.tensor(buf7, (2, 1, 1), is_leaf=True)  # primals_8
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)