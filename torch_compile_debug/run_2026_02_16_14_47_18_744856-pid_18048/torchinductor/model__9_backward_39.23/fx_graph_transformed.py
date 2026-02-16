class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[2, 132, 256]", primals_2: "f32[256]", getitem_1: "f32[2, 132, 1]", rsqrt: "f32[2, 132, 1]", view: "bf16[264, 256]", permute_1: "bf16[2, 8, 132, 32]", permute_2: "bf16[2, 8, 132, 32]", permute_3: "bf16[2, 8, 132, 32]", getitem_5: "bf16[2, 8, 132, 32]", getitem_6: "f32[2, 8, 160]", getitem_7: "i64[]", getitem_8: "i64[]", gt: "b8[2, 132, 256]", view_8: "bf16[264, 256]", permute_9: "bf16[256, 256]", permute_13: "bf16[256, 256]", permute_21: "bf16[768, 256]", tangents_1: "bf16[2, 132, 256]", tangents_2: "bf16[2, 132, 256]", tangents_3: "f32[2, 132, 256]"):
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        view_10: "bf16[264, 256]" = torch.ops.aten.reshape.default(tangents_2, [264, 256]);  tangents_2 = None
        permute_7: "bf16[256, 264]" = torch.ops.aten.permute.default(view_10, [1, 0])
        mm_3: "bf16[256, 256]" = torch.ops.aten.mm.default(permute_7, view_8);  permute_7 = view_8 = None
        permute_8: "bf16[256, 256]" = torch.ops.aten.permute.default(mm_3, [1, 0]);  mm_3 = None
        mm_4: "bf16[264, 256]" = torch.ops.aten.mm.default(view_10, permute_9);  view_10 = permute_9 = None
        view_11: "bf16[2, 132, 256]" = torch.ops.aten.reshape.default(mm_4, [2, 132, 256]);  mm_4 = None
        permute_10: "bf16[256, 256]" = torch.ops.aten.permute.default(permute_8, [1, 0]);  permute_8 = None
        convert_element_type_15: "f32[2, 132, 256]" = torch.ops.prims.convert_element_type.default(view_11, torch.float32);  view_11 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        add_2: "f32[2, 132, 256]" = torch.ops.aten.add.Tensor(tangents_3, convert_element_type_15);  tangents_3 = convert_element_type_15 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        convert_element_type_16: "f32[256, 256]" = torch.ops.prims.convert_element_type.default(permute_10, torch.float32);  permute_10 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\dropout.py:70 in forward, code: return F.dropout(input, self.p, self.training, self.inplace)
        convert_element_type_17: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(gt, torch.bfloat16);  gt = None
        mul_4: "bf16[2, 132, 256]" = torch.ops.aten.mul.Tensor(convert_element_type_17, 1.1111111111111112);  convert_element_type_17 = None
        mul_5: "bf16[2, 132, 256]" = torch.ops.aten.mul.Tensor(tangents_1, mul_4);  tangents_1 = mul_4 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        view_12: "bf16[264, 256]" = torch.ops.aten.reshape.default(mul_5, [264, 256]);  mul_5 = None
        permute_11: "bf16[256, 264]" = torch.ops.aten.permute.default(view_12, [1, 0])
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:475 in forward, code: out = out.transpose(1, 2).contiguous().view(B, T, D)
        permute_4: "bf16[2, 132, 8, 32]" = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3])
        view_5: "bf16[2, 132, 256]" = torch.ops.aten.reshape.default(permute_4, [2, 132, 256]);  permute_4 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        view_6: "bf16[264, 256]" = torch.ops.aten.reshape.default(view_5, [264, 256]);  view_5 = None
        mm_5: "bf16[256, 256]" = torch.ops.aten.mm.default(permute_11, view_6);  permute_11 = view_6 = None
        permute_12: "bf16[256, 256]" = torch.ops.aten.permute.default(mm_5, [1, 0]);  mm_5 = None
        mm_6: "bf16[264, 256]" = torch.ops.aten.mm.default(view_12, permute_13);  view_12 = permute_13 = None
        view_13: "bf16[2, 132, 256]" = torch.ops.aten.reshape.default(mm_6, [2, 132, 256]);  mm_6 = None
        permute_14: "bf16[256, 256]" = torch.ops.aten.permute.default(permute_12, [1, 0]);  permute_12 = None
        convert_element_type_22: "f32[256, 256]" = torch.ops.prims.convert_element_type.default(permute_14, torch.float32);  permute_14 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:475 in forward, code: out = out.transpose(1, 2).contiguous().view(B, T, D)
        view_14: "bf16[2, 132, 8, 32]" = torch.ops.aten.reshape.default(view_13, [2, 132, 8, 32]);  view_13 = None
        permute_15: "bf16[2, 8, 132, 32]" = torch.ops.aten.permute.default(view_14, [0, 2, 1, 3]);  view_14 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:469 in forward, code: out = F.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_backward = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_15, permute_1, permute_2, permute_3, None, getitem_5, getitem_6, getitem_7, getitem_8, 0.1, [True, True, True, False], True);  permute_15 = permute_1 = permute_2 = permute_3 = getitem_5 = getitem_6 = getitem_7 = getitem_8 = None
        getitem_9: "bf16[2, 8, 132, 32]" = _scaled_dot_product_efficient_attention_backward[0]
        getitem_10: "bf16[2, 8, 132, 32]" = _scaled_dot_product_efficient_attention_backward[1]
        getitem_11: "bf16[2, 8, 132, 32]" = _scaled_dot_product_efficient_attention_backward[2];  _scaled_dot_product_efficient_attention_backward = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:465 in forward, code: v = v.view(B, T, H, self.d_head).transpose(1, 2)
        permute_16: "bf16[2, 132, 8, 32]" = torch.ops.aten.permute.default(getitem_11, [0, 2, 1, 3]);  getitem_11 = None
        view_15: "bf16[2, 132, 256]" = torch.ops.aten.reshape.default(permute_16, [2, 132, 256]);  permute_16 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:464 in forward, code: k = k.view(B, T, H, self.d_head).transpose(1, 2)
        permute_17: "bf16[2, 132, 8, 32]" = torch.ops.aten.permute.default(getitem_10, [0, 2, 1, 3]);  getitem_10 = None
        view_16: "bf16[2, 132, 256]" = torch.ops.aten.reshape.default(permute_17, [2, 132, 256]);  permute_17 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:463 in forward, code: q = q.view(B, T, H, self.d_head).transpose(1, 2)
        permute_18: "bf16[2, 132, 8, 32]" = torch.ops.aten.permute.default(getitem_9, [0, 2, 1, 3]);  getitem_9 = None
        view_17: "bf16[2, 132, 256]" = torch.ops.aten.reshape.default(permute_18, [2, 132, 256]);  permute_18 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:460 in forward, code: q, k, v = qkv.split(D, dim=-1)
        cat: "bf16[2, 132, 768]" = torch.ops.aten.cat.default([view_17, view_16, view_15], 2);  view_17 = view_16 = view_15 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        view_18: "bf16[264, 768]" = torch.ops.aten.reshape.default(cat, [264, 768]);  cat = None
        permute_19: "bf16[768, 264]" = torch.ops.aten.permute.default(view_18, [1, 0])
        mm_7: "bf16[768, 256]" = torch.ops.aten.mm.default(permute_19, view);  permute_19 = view = None
        permute_20: "bf16[256, 768]" = torch.ops.aten.permute.default(mm_7, [1, 0]);  mm_7 = None
        mm_8: "bf16[264, 256]" = torch.ops.aten.mm.default(view_18, permute_21);  view_18 = permute_21 = None
        view_19: "bf16[2, 132, 256]" = torch.ops.aten.reshape.default(mm_8, [2, 132, 256]);  mm_8 = None
        permute_22: "bf16[768, 256]" = torch.ops.aten.permute.default(permute_20, [1, 0]);  permute_20 = None
        convert_element_type_27: "f32[2, 132, 256]" = torch.ops.prims.convert_element_type.default(view_19, torch.float32);  view_19 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        add_3: "f32[2, 132, 256]" = torch.ops.aten.add.Tensor(add_2, convert_element_type_27);  add_2 = convert_element_type_27 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        convert_element_type_28: "f32[768, 256]" = torch.ops.prims.convert_element_type.default(permute_22, torch.float32);  permute_22 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\normalization.py:217 in forward, code: return F.layer_norm(
        sub_1: "f32[2, 132, 256]" = torch.ops.aten.sub.Tensor(primals_1, getitem_1);  primals_1 = getitem_1 = None
        mul_6: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt);  sub_1 = None
        mul_7: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(add_3, primals_2);  primals_2 = None
        mul_8: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(mul_7, 256)
        sum_1: "f32[2, 132, 1]" = torch.ops.aten.sum.dim_IntList(mul_7, [2], True)
        mul_9: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(mul_7, mul_6);  mul_7 = None
        sum_2: "f32[2, 132, 1]" = torch.ops.aten.sum.dim_IntList(mul_9, [2], True);  mul_9 = None
        mul_10: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(mul_6, sum_2);  sum_2 = None
        sub_2: "f32[2, 132, 256]" = torch.ops.aten.sub.Tensor(mul_8, sum_1);  mul_8 = sum_1 = None
        sub_3: "f32[2, 132, 256]" = torch.ops.aten.sub.Tensor(sub_2, mul_10);  sub_2 = mul_10 = None
        div: "f32[2, 132, 1]" = torch.ops.aten.div.Tensor(rsqrt, 256);  rsqrt = None
        mul_11: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(div, sub_3);  div = sub_3 = None
        mul_12: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(add_3, mul_6);  mul_6 = None
        sum_3: "f32[256]" = torch.ops.aten.sum.dim_IntList(mul_12, [0, 1]);  mul_12 = None
        sum_4: "f32[256]" = torch.ops.aten.sum.dim_IntList(add_3, [0, 1]);  add_3 = None
        return (mul_11, sum_3, sum_4, convert_element_type_28, convert_element_type_22, convert_element_type_16)
        