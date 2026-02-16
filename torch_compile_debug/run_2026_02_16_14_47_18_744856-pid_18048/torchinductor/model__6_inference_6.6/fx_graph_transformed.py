class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2, 132, 256]", arg1_1: "f32[256]", arg2_1: "f32[256]", arg3_1: "f32[256, 256]", arg4_1: "f32[256]", arg5_1: "f32[256, 256]", arg6_1: "f32[256]", arg7_1: "f32[256, 256]"):
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\normalization.py:217 in forward, code: return F.layer_norm(
        var_mean = torch.ops.aten.var_mean.correction(arg0_1, [2], correction = 0, keepdim = True)
        getitem: "f32[2, 132, 1]" = var_mean[0]
        getitem_1: "f32[2, 132, 1]" = var_mean[1];  var_mean = None
        
        # No stacktrace found for following nodes
        inductor_seeds_default: "i64[1]" = torch.ops.prims.inductor_seeds.default(1, device(type='cuda', index=0))
        inductor_lookup_seed_default: "i64[]" = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 0);  inductor_seeds_default = None
        inductor_random_default: "f32[2, 132, 256]" = torch.ops.prims.inductor_random.default([2, 132, 256], inductor_lookup_seed_default, 'rand');  inductor_lookup_seed_default = None
        convert_element_type_default: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(inductor_random_default, torch.bfloat16);  inductor_random_default = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\dropout.py:70 in forward, code: return F.dropout(input, self.p, self.training, self.inplace)
        gt: "b8[2, 132, 256]" = torch.ops.aten.gt.Scalar(convert_element_type_default, 0.1);  convert_element_type_default = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        convert_element_type_8: "bf16[256]" = torch.ops.prims.convert_element_type.default(arg6_1, torch.bfloat16);  arg6_1 = None
        convert_element_type: "bf16[256]" = torch.ops.prims.convert_element_type.default(arg4_1, torch.bfloat16);  arg4_1 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\normalization.py:217 in forward, code: return F.layer_norm(
        sub: "f32[2, 132, 256]" = torch.ops.aten.sub.Tensor(arg0_1, getitem_1);  arg0_1 = getitem_1 = None
        add: "f32[2, 132, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[2, 132, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(mul, arg1_1);  mul = arg1_1 = None
        add_1: "f32[2, 132, 256]" = torch.ops.aten.add.Tensor(mul_1, arg2_1);  mul_1 = arg2_1 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        convert_element_type_2: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16)
        view: "bf16[264, 256]" = torch.ops.aten.reshape.default(convert_element_type_2, [264, 256]);  convert_element_type_2 = None
        convert_element_type_1: "bf16[256, 256]" = torch.ops.prims.convert_element_type.default(arg3_1, torch.bfloat16);  arg3_1 = None
        permute: "bf16[256, 256]" = torch.ops.aten.permute.default(convert_element_type_1, [1, 0]);  convert_element_type_1 = None
        
        # No stacktrace found for following nodes
        mm_default_1: "bf16[264, 256]" = torch.ops.aten.mm.default(view, permute);  view = permute = None
        add_tensor_1: "bf16[264, 256]" = torch.ops.aten.add.Tensor(mm_default_1, convert_element_type);  mm_default_1 = convert_element_type = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        view_1: "bf16[2, 132, 256]" = torch.ops.aten.reshape.default(add_tensor_1, [2, 132, 256]);  add_tensor_1 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\activation.py:734 in forward, code: return F.gelu(input, approximate=self.approximate)
        convert_element_type_6: "f32[2, 132, 256]" = torch.ops.prims.convert_element_type.default(view_1, torch.float32);  view_1 = None
        mul_2: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(convert_element_type_6, 0.5)
        mul_3: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(convert_element_type_6, 0.7071067811865476);  convert_element_type_6 = None
        erf: "f32[2, 132, 256]" = torch.ops.aten.erf.default(mul_3);  mul_3 = None
        add_2: "f32[2, 132, 256]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_4: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(mul_2, add_2);  mul_2 = add_2 = None
        convert_element_type_7: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(mul_4, torch.bfloat16);  mul_4 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        view_2: "bf16[264, 256]" = torch.ops.aten.reshape.default(convert_element_type_7, [264, 256]);  convert_element_type_7 = None
        convert_element_type_9: "bf16[256, 256]" = torch.ops.prims.convert_element_type.default(arg5_1, torch.bfloat16);  arg5_1 = None
        permute_1: "bf16[256, 256]" = torch.ops.aten.permute.default(convert_element_type_9, [1, 0]);  convert_element_type_9 = None
        
        # No stacktrace found for following nodes
        mm_default: "bf16[264, 256]" = torch.ops.aten.mm.default(view_2, permute_1);  view_2 = permute_1 = None
        add_tensor: "bf16[264, 256]" = torch.ops.aten.add.Tensor(mm_default, convert_element_type_8);  mm_default = convert_element_type_8 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        view_3: "bf16[2, 132, 256]" = torch.ops.aten.reshape.default(add_tensor, [2, 132, 256]);  add_tensor = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\dropout.py:70 in forward, code: return F.dropout(input, self.p, self.training, self.inplace)
        mul_5: "bf16[2, 132, 256]" = torch.ops.aten.mul.Tensor(gt, view_3);  gt = view_3 = None
        mul_6: "bf16[2, 132, 256]" = torch.ops.aten.mul.Tensor(mul_5, 1.1111111111111112);  mul_5 = None
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\linear.py:125 in forward, code: return F.linear(input, self.weight, self.bias)
        convert_element_type_14: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16);  add_1 = None
        view_4: "bf16[264, 256]" = torch.ops.aten.reshape.default(convert_element_type_14, [264, 256]);  convert_element_type_14 = None
        convert_element_type_13: "bf16[256, 256]" = torch.ops.prims.convert_element_type.default(arg7_1, torch.bfloat16);  arg7_1 = None
        permute_2: "bf16[256, 256]" = torch.ops.aten.permute.default(convert_element_type_13, [1, 0]);  convert_element_type_13 = None
        mm: "bf16[264, 256]" = torch.ops.aten.mm.default(view_4, permute_2);  view_4 = permute_2 = None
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
        return (mul_6, view_5, full_default, full_default_1, full_default_2, full_default_3, full_default_4)
        