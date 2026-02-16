class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[2, 132, 256]", primals_2: "f32[256]", primals_3: "f32[256]", primals_4: "f32[768, 256]", primals_5: "f32[256, 256]", primals_6: "f32[256, 256]"):
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\normalization.py:217 in forward, code: return F.layer_norm(
        var_mean = torch.ops.aten.var_mean.correction(primals_1, [2], correction = 0, keepdim = True)
        getitem: "f32[2, 132, 1]" = var_mean[0]
        getitem_1: "f32[2, 132, 1]" = var_mean[1];  var_mean = None
        add: "f32[2, 132, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[2, 132, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        sub: "f32[2, 132, 256]" = torch.ops.aten.sub.Tensor(primals_1, getitem_1)
        mul: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_1: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(mul, primals_2);  mul = None
        add_1: "f32[2, 132, 256]" = torch.ops.aten.add.Tensor(mul_1, primals_3);  mul_1 = primals_3 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        convert_element_type: "bf16[768, 256]" = torch.ops.prims.convert_element_type.default(primals_4, torch.bfloat16);  primals_4 = None
        convert_element_type_1: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16)
        permute: "bf16[256, 768]" = torch.ops.aten.permute.default(convert_element_type, [1, 0]);  convert_element_type = None
        view: "bf16[264, 256]" = torch.ops.aten.reshape.default(convert_element_type_1, [264, 256]);  convert_element_type_1 = None
        mm: "bf16[264, 768]" = torch.ops.aten.mm.default(view, permute)
        view_1: "bf16[2, 132, 768]" = torch.ops.aten.reshape.default(mm, [2, 132, 768]);  mm = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:460 in forward, code: q, k, v = qkv.split(D, dim=-1)
        split = torch.ops.aten.split.Tensor(view_1, 256, -1);  view_1 = None
        getitem_2: "bf16[2, 132, 256]" = split[0]
        getitem_3: "bf16[2, 132, 256]" = split[1]
        getitem_4: "bf16[2, 132, 256]" = split[2];  split = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:463 in forward, code: q = q.view(B, T, H, self.d_head).transpose(1, 2)
        view_2: "bf16[2, 132, 8, 32]" = torch.ops.aten.reshape.default(getitem_2, [2, 132, 8, 32]);  getitem_2 = None
        permute_1: "bf16[2, 8, 132, 32]" = torch.ops.aten.permute.default(view_2, [0, 2, 1, 3]);  view_2 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:464 in forward, code: k = k.view(B, T, H, self.d_head).transpose(1, 2)
        view_3: "bf16[2, 132, 8, 32]" = torch.ops.aten.reshape.default(getitem_3, [2, 132, 8, 32]);  getitem_3 = None
        permute_2: "bf16[2, 8, 132, 32]" = torch.ops.aten.permute.default(view_3, [0, 2, 1, 3]);  view_3 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:465 in forward, code: v = v.view(B, T, H, self.d_head).transpose(1, 2)
        view_4: "bf16[2, 132, 8, 32]" = torch.ops.aten.reshape.default(getitem_4, [2, 132, 8, 32]);  getitem_4 = None
        permute_3: "bf16[2, 8, 132, 32]" = torch.ops.aten.permute.default(view_4, [0, 2, 1, 3]);  view_4 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:469 in forward, code: out = F.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_1, permute_2, permute_3, None, True, 0.1, True)
        getitem_5: "bf16[2, 8, 132, 32]" = _scaled_dot_product_efficient_attention[0]
        getitem_6: "f32[2, 8, 160]" = _scaled_dot_product_efficient_attention[1]
        getitem_7: "i64[]" = _scaled_dot_product_efficient_attention[2]
        getitem_8: "i64[]" = _scaled_dot_product_efficient_attention[3];  _scaled_dot_product_efficient_attention = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:475 in forward, code: out = out.transpose(1, 2).contiguous().view(B, T, D)
        permute_4: "bf16[2, 132, 8, 32]" = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3])
        view_5: "bf16[2, 132, 256]" = torch.ops.aten.reshape.default(permute_4, [2, 132, 256]);  permute_4 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        convert_element_type_4: "bf16[256, 256]" = torch.ops.prims.convert_element_type.default(primals_5, torch.bfloat16);  primals_5 = None
        permute_5: "bf16[256, 256]" = torch.ops.aten.permute.default(convert_element_type_4, [1, 0]);  convert_element_type_4 = None
        view_6: "bf16[264, 256]" = torch.ops.aten.reshape.default(view_5, [264, 256]);  view_5 = None
        mm_1: "bf16[264, 256]" = torch.ops.aten.mm.default(view_6, permute_5);  view_6 = None
        view_7: "bf16[2, 132, 256]" = torch.ops.aten.reshape.default(mm_1, [2, 132, 256]);  mm_1 = None
        
        # No stacktrace found for following nodes
        inductor_seeds_default: "i64[1]" = torch.ops.prims.inductor_seeds.default(1, device(type='cuda', index=0))
        inductor_lookup_seed_default: "i64[]" = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 0);  inductor_seeds_default = None
        inductor_random_default: "f32[2, 132, 256]" = torch.ops.prims.inductor_random.default([2, 132, 256], inductor_lookup_seed_default, 'rand');  inductor_lookup_seed_default = None
        convert_element_type_default: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(inductor_random_default, torch.bfloat16);  inductor_random_default = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\dropout.py:70 in forward, code: return F.dropout(input, self.p, self.training, self.inplace)
        gt: "b8[2, 132, 256]" = torch.ops.aten.gt.Scalar(convert_element_type_default, 0.1);  convert_element_type_default = None
        mul_2: "bf16[2, 132, 256]" = torch.ops.aten.mul.Tensor(gt, view_7);  view_7 = None
        mul_3: "bf16[2, 132, 256]" = torch.ops.aten.mul.Tensor(mul_2, 1.1111111111111112);  mul_2 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        convert_element_type_7: "bf16[256, 256]" = torch.ops.prims.convert_element_type.default(primals_6, torch.bfloat16);  primals_6 = None
        convert_element_type_8: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16)
        permute_6: "bf16[256, 256]" = torch.ops.aten.permute.default(convert_element_type_7, [1, 0]);  convert_element_type_7 = None
        view_8: "bf16[264, 256]" = torch.ops.aten.reshape.default(convert_element_type_8, [264, 256]);  convert_element_type_8 = None
        mm_2: "bf16[264, 256]" = torch.ops.aten.mm.default(view_8, permute_6)
        view_9: "bf16[2, 132, 256]" = torch.ops.aten.reshape.default(mm_2, [2, 132, 256]);  mm_2 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:717 in forward, code: "R": torch.full((B, 1, 1), float(self.cfg.R0), device=device, dtype=dtype),
        full_default: "f32[2, 1, 1]" = torch.ops.aten.full.default([2, 1, 1], 1.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:718 in forward, code: "P": torch.full((B, 1, 1), float(self.cfg.P0), device=device, dtype=dtype),
        full_default_1: "f32[2, 1, 1]" = torch.ops.aten.full.default([2, 1, 1], 1.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:719 in forward, code: "M": torch.full((B, 1, 1), float(self.cfg.M0), device=device, dtype=dtype),
        full_default_2: "f32[2, 1, 1]" = torch.ops.aten.full.default([2, 1, 1], 1.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:720 in forward, code: "V": torch.full((B, 1, 1), float(self.cfg.V0), device=device, dtype=dtype),
        full_default_3: "f32[2, 1, 1]" = torch.ops.aten.full.default([2, 1, 1], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:721 in forward, code: "E": torch.full((B, 1, 1), float(self.cfg.E0), device=device, dtype=dtype),
        full_default_4: "f32[2, 1, 1]" = torch.ops.aten.full.default([2, 1, 1], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        permute_9: "bf16[256, 256]" = torch.ops.aten.permute.default(permute_6, [1, 0]);  permute_6 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        permute_13: "bf16[256, 256]" = torch.ops.aten.permute.default(permute_5, [1, 0]);  permute_5 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        permute_21: "bf16[768, 256]" = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        return (mul_3, view_9, full_default, full_default_1, full_default_2, full_default_3, full_default_4, add_1, primals_1, primals_2, getitem_1, rsqrt, view, permute_1, permute_2, permute_3, getitem_5, getitem_6, getitem_7, getitem_8, gt, view_8, permute_9, permute_13, permute_21)
        