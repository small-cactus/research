class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[2, 132, 256]", primals_2: "f32[256]", getitem_1: "f32[2, 132, 1]", rsqrt: "f32[2, 132, 1]", view: "bf16[264, 256]", addmm: "bf16[264, 256]", view_2: "bf16[264, 256]", gt: "b8[2, 132, 256]", view_4: "bf16[264, 256]", permute_5: "bf16[256, 256]", permute_7: "bf16[256, 256]", permute_11: "bf16[256, 256]", tangents_1: "bf16[2, 132, 256]", tangents_2: "bf16[2, 132, 256]"):
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        view_6: "bf16[264, 256]" = torch.ops.aten.view.default(tangents_2, [264, 256]);  tangents_2 = None
        permute_3: "bf16[256, 264]" = torch.ops.aten.permute.default(view_6, [1, 0])
        mm_1: "bf16[256, 256]" = torch.ops.aten.mm.default(permute_3, view_4);  permute_3 = view_4 = None
        permute_4: "bf16[256, 256]" = torch.ops.aten.permute.default(mm_1, [1, 0]);  mm_1 = None
        mm_2: "bf16[264, 256]" = torch.ops.aten.mm.default(view_6, permute_5);  view_6 = permute_5 = None
        view_7: "bf16[2, 132, 256]" = torch.ops.aten.view.default(mm_2, [2, 132, 256]);  mm_2 = None
        permute_6: "bf16[256, 256]" = torch.ops.aten.permute.default(permute_4, [1, 0]);  permute_4 = None
        convert_element_type_21: "f32[2, 132, 256]" = torch.ops.prims.convert_element_type.default(view_7, torch.float32);  view_7 = None
        convert_element_type_22: "f32[256, 256]" = torch.ops.prims.convert_element_type.default(permute_6, torch.float32);  permute_6 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\dropout.py:70 in forward, code: return F.dropout(input, self.p, self.training, self.inplace)
        convert_element_type_23: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(gt, torch.bfloat16);  gt = None
        mul_7: "bf16[2, 132, 256]" = torch.ops.aten.mul.Tensor(convert_element_type_23, 1.1111111111111112);  convert_element_type_23 = None
        mul_8: "bf16[2, 132, 256]" = torch.ops.aten.mul.Tensor(tangents_1, mul_7);  tangents_1 = mul_7 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        view_8: "bf16[264, 256]" = torch.ops.aten.view.default(mul_8, [264, 256]);  mul_8 = None
        mm_3: "bf16[264, 256]" = torch.ops.aten.mm.default(view_8, permute_7);  permute_7 = None
        permute_8: "bf16[256, 264]" = torch.ops.aten.permute.default(view_8, [1, 0])
        mm_4: "bf16[256, 256]" = torch.ops.aten.mm.default(permute_8, view_2);  permute_8 = view_2 = None
        permute_9: "bf16[256, 256]" = torch.ops.aten.permute.default(mm_4, [1, 0]);  mm_4 = None
        sum_1: "f32[1, 256]" = torch.ops.aten.sum.dim_IntList(view_8, [0], True, dtype = torch.float32);  view_8 = None
        view_9: "f32[256]" = torch.ops.aten.view.default(sum_1, [256]);  sum_1 = None
        permute_10: "bf16[256, 256]" = torch.ops.aten.permute.default(permute_9, [1, 0]);  permute_9 = None
        view_10: "bf16[2, 132, 256]" = torch.ops.aten.view.default(mm_3, [2, 132, 256]);  mm_3 = None
        convert_element_type_29: "f32[256, 256]" = torch.ops.prims.convert_element_type.default(permute_10, torch.float32);  permute_10 = None
        convert_element_type_default_1: "f32[256]" = torch.ops.prims.convert_element_type.default(view_9, torch.float32);  view_9 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\activation.py:734 in forward, code: return F.gelu(input, approximate=self.approximate)
        convert_element_type_31: "f32[2, 132, 256]" = torch.ops.prims.convert_element_type.default(view_10, torch.float32);  view_10 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        view_1: "bf16[2, 132, 256]" = torch.ops.aten.view.default(addmm, [2, 132, 256]);  addmm = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\activation.py:734 in forward, code: return F.gelu(input, approximate=self.approximate)
        convert_element_type_32: "f32[2, 132, 256]" = torch.ops.prims.convert_element_type.default(view_1, torch.float32);  view_1 = None
        mul_9: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(convert_element_type_32, 0.7071067811865476)
        erf_1: "f32[2, 132, 256]" = torch.ops.aten.erf.default(mul_9);  mul_9 = None
        add_3: "f32[2, 132, 256]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_10: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(add_3, 0.5);  add_3 = None
        mul_11: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(convert_element_type_32, convert_element_type_32)
        mul_12: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(mul_11, -0.5);  mul_11 = None
        exp: "f32[2, 132, 256]" = torch.ops.aten.exp.default(mul_12);  mul_12 = None
        mul_13: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(exp, 0.3989422804014327);  exp = None
        mul_14: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(convert_element_type_32, mul_13);  convert_element_type_32 = mul_13 = None
        add_4: "f32[2, 132, 256]" = torch.ops.aten.add.Tensor(mul_10, mul_14);  mul_10 = mul_14 = None
        mul_15: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(convert_element_type_31, add_4);  convert_element_type_31 = add_4 = None
        convert_element_type_33: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(mul_15, torch.bfloat16);  mul_15 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        view_11: "bf16[264, 256]" = torch.ops.aten.view.default(convert_element_type_33, [264, 256]);  convert_element_type_33 = None
        mm_5: "bf16[264, 256]" = torch.ops.aten.mm.default(view_11, permute_11);  permute_11 = None
        permute_12: "bf16[256, 264]" = torch.ops.aten.permute.default(view_11, [1, 0])
        mm_6: "bf16[256, 256]" = torch.ops.aten.mm.default(permute_12, view);  permute_12 = view = None
        permute_13: "bf16[256, 256]" = torch.ops.aten.permute.default(mm_6, [1, 0]);  mm_6 = None
        sum_2: "f32[1, 256]" = torch.ops.aten.sum.dim_IntList(view_11, [0], True, dtype = torch.float32);  view_11 = None
        view_12: "f32[256]" = torch.ops.aten.view.default(sum_2, [256]);  sum_2 = None
        permute_14: "bf16[256, 256]" = torch.ops.aten.permute.default(permute_13, [1, 0]);  permute_13 = None
        view_13: "bf16[2, 132, 256]" = torch.ops.aten.view.default(mm_5, [2, 132, 256]);  mm_5 = None
        convert_element_type_39: "f32[2, 132, 256]" = torch.ops.prims.convert_element_type.default(view_13, torch.float32);  view_13 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        add_5: "f32[2, 132, 256]" = torch.ops.aten.add.Tensor(convert_element_type_21, convert_element_type_39);  convert_element_type_21 = convert_element_type_39 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        convert_element_type_40: "f32[256, 256]" = torch.ops.prims.convert_element_type.default(permute_14, torch.float32);  permute_14 = None
        convert_element_type_default: "f32[256]" = torch.ops.prims.convert_element_type.default(view_12, torch.float32);  view_12 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\normalization.py:217 in forward, code: return F.layer_norm(
        sub_1: "f32[2, 132, 256]" = torch.ops.aten.sub.Tensor(primals_1, getitem_1);  primals_1 = getitem_1 = None
        mul_16: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt);  sub_1 = None
        mul_17: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(add_5, primals_2);  primals_2 = None
        mul_18: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(mul_17, 256)
        sum_3: "f32[2, 132, 1]" = torch.ops.aten.sum.dim_IntList(mul_17, [2], True)
        mul_19: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(mul_17, mul_16);  mul_17 = None
        sum_4: "f32[2, 132, 1]" = torch.ops.aten.sum.dim_IntList(mul_19, [2], True);  mul_19 = None
        mul_20: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(mul_16, sum_4);  sum_4 = None
        sub_2: "f32[2, 132, 256]" = torch.ops.aten.sub.Tensor(mul_18, sum_3);  mul_18 = sum_3 = None
        sub_3: "f32[2, 132, 256]" = torch.ops.aten.sub.Tensor(sub_2, mul_20);  sub_2 = mul_20 = None
        div: "f32[2, 132, 1]" = torch.ops.aten.div.Tensor(rsqrt, 256);  rsqrt = None
        mul_21: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(div, sub_3);  div = sub_3 = None
        mul_22: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(add_5, mul_16);  mul_16 = None
        sum_5: "f32[256]" = torch.ops.aten.sum.dim_IntList(mul_22, [0, 1]);  mul_22 = None
        sum_6: "f32[256]" = torch.ops.aten.sum.dim_IntList(add_5, [0, 1]);  add_5 = None
        return (mul_21, sum_5, sum_6, convert_element_type_40, convert_element_type_default, convert_element_type_29, convert_element_type_default_1, convert_element_type_22)
        