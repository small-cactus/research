class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[2, 132, 256]", primals_2: "f32[256]", primals_3: "f32[256]", primals_4: "f32[256, 256]", primals_5: "f32[256]", primals_6: "f32[256, 256]", primals_7: "f32[256]", primals_8: "f32[256, 256]"):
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
        convert_element_type: "bf16[256]" = torch.ops.prims.convert_element_type.default(primals_5, torch.bfloat16);  primals_5 = None
        convert_element_type_1: "bf16[256, 256]" = torch.ops.prims.convert_element_type.default(primals_4, torch.bfloat16);  primals_4 = None
        convert_element_type_2: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16)
        view: "bf16[264, 256]" = torch.ops.aten.reshape.default(convert_element_type_2, [264, 256]);  convert_element_type_2 = None
        permute: "bf16[256, 256]" = torch.ops.aten.permute.default(convert_element_type_1, [1, 0]);  convert_element_type_1 = None
        addmm: "bf16[264, 256]" = torch.ops.aten.addmm.default(convert_element_type, view, permute);  convert_element_type = None
        view_1: "bf16[2, 132, 256]" = torch.ops.aten.reshape.default(addmm, [2, 132, 256])
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\activation.py:734 in forward, code: return F.gelu(input, approximate=self.approximate)
        convert_element_type_6: "f32[2, 132, 256]" = torch.ops.prims.convert_element_type.default(view_1, torch.float32);  view_1 = None
        mul_2: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(convert_element_type_6, 0.5)
        mul_3: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(convert_element_type_6, 0.7071067811865476);  convert_element_type_6 = None
        erf: "f32[2, 132, 256]" = torch.ops.aten.erf.default(mul_3);  mul_3 = None
        add_2: "f32[2, 132, 256]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_4: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(mul_2, add_2);  mul_2 = add_2 = None
        convert_element_type_7: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(mul_4, torch.bfloat16);  mul_4 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        convert_element_type_8: "bf16[256]" = torch.ops.prims.convert_element_type.default(primals_7, torch.bfloat16);  primals_7 = None
        convert_element_type_9: "bf16[256, 256]" = torch.ops.prims.convert_element_type.default(primals_6, torch.bfloat16);  primals_6 = None
        view_2: "bf16[264, 256]" = torch.ops.aten.reshape.default(convert_element_type_7, [264, 256]);  convert_element_type_7 = None
        permute_1: "bf16[256, 256]" = torch.ops.aten.permute.default(convert_element_type_9, [1, 0]);  convert_element_type_9 = None
        
        # No stacktrace found for following nodes
        mm_default: "bf16[264, 256]" = torch.ops.aten.mm.default(view_2, permute_1)
        add_tensor: "bf16[264, 256]" = torch.ops.aten.add.Tensor(mm_default, convert_element_type_8);  mm_default = convert_element_type_8 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        view_3: "bf16[2, 132, 256]" = torch.ops.aten.reshape.default(add_tensor, [2, 132, 256]);  add_tensor = None
        
        # No stacktrace found for following nodes
        inductor_seeds_default: "i64[1]" = torch.ops.prims.inductor_seeds.default(1, device(type='cuda', index=0))
        inductor_lookup_seed_default: "i64[]" = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 0);  inductor_seeds_default = None
        inductor_random_default: "f32[2, 132, 256]" = torch.ops.prims.inductor_random.default([2, 132, 256], inductor_lookup_seed_default, 'rand');  inductor_lookup_seed_default = None
        convert_element_type_default_2: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(inductor_random_default, torch.bfloat16);  inductor_random_default = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\dropout.py:70 in forward, code: return F.dropout(input, self.p, self.training, self.inplace)
        gt: "b8[2, 132, 256]" = torch.ops.aten.gt.Scalar(convert_element_type_default_2, 0.1);  convert_element_type_default_2 = None
        mul_5: "bf16[2, 132, 256]" = torch.ops.aten.mul.Tensor(gt, view_3);  view_3 = None
        mul_6: "bf16[2, 132, 256]" = torch.ops.aten.mul.Tensor(mul_5, 1.1111111111111112);  mul_5 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        convert_element_type_13: "bf16[256, 256]" = torch.ops.prims.convert_element_type.default(primals_8, torch.bfloat16);  primals_8 = None
        convert_element_type_14: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16);  add_1 = None
        permute_2: "bf16[256, 256]" = torch.ops.aten.permute.default(convert_element_type_13, [1, 0]);  convert_element_type_13 = None
        view_4: "bf16[264, 256]" = torch.ops.aten.reshape.default(convert_element_type_14, [264, 256]);  convert_element_type_14 = None
        mm: "bf16[264, 256]" = torch.ops.aten.mm.default(view_4, permute_2)
        view_5: "bf16[2, 132, 256]" = torch.ops.aten.reshape.default(mm, [2, 132, 256]);  mm = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:737 in torch_dynamo_resume_in_forward_at_725, code: "R": torch.full((B, 1, 1), float(self.cfg.R0), device=device, dtype=dtype),
        full_default: "f32[2, 1, 1]" = torch.ops.aten.full.default([2, 1, 1], 1.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:738 in torch_dynamo_resume_in_forward_at_725, code: "P": torch.full((B, 1, 1), float(self.cfg.P0), device=device, dtype=dtype),
        full_default_1: "f32[2, 1, 1]" = torch.ops.aten.full.default([2, 1, 1], 1.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:739 in torch_dynamo_resume_in_forward_at_725, code: "M": torch.full((B, 1, 1), float(self.cfg.M0), device=device, dtype=dtype),
        full_default_2: "f32[2, 1, 1]" = torch.ops.aten.full.default([2, 1, 1], 1.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:740 in torch_dynamo_resume_in_forward_at_725, code: "V": torch.full((B, 1, 1), float(self.cfg.V0), device=device, dtype=dtype),
        full_default_3: "f32[2, 1, 1]" = torch.ops.aten.full.default([2, 1, 1], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:741 in torch_dynamo_resume_in_forward_at_725, code: "E": torch.full((B, 1, 1), float(self.cfg.E0), device=device, dtype=dtype),
        full_default_4: "f32[2, 1, 1]" = torch.ops.aten.full.default([2, 1, 1], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        permute_5: "bf16[256, 256]" = torch.ops.aten.permute.default(permute_2, [1, 0]);  permute_2 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        permute_7: "bf16[256, 256]" = torch.ops.aten.permute.default(permute_1, [1, 0]);  permute_1 = None
        permute_11: "bf16[256, 256]" = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        return (mul_6, view_5, full_default, full_default_1, full_default_2, full_default_3, full_default_4, primals_1, primals_2, getitem_1, rsqrt, view, addmm, view_2, gt, view_4, permute_5, permute_7, permute_11)
        