class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2, 132, 256]", arg1_1: "f32[256]", arg2_1: "f32[256]", arg3_1: "f32[4096, 256]", arg4_1: "i64[2, 132]"):
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\normalization.py:217 in forward, code: return F.layer_norm(
        var_mean = torch.ops.aten.var_mean.correction(arg0_1, [2], correction = 0, keepdim = True)
        getitem: "f32[2, 132, 1]" = var_mean[0]
        getitem_1: "f32[2, 132, 1]" = var_mean[1];  var_mean = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:814 in _anchored_gate_G, code: delta_seq = torch.zeros((B, T, 1), device=s.device, dtype=s.dtype)
        full: "f32[2, 132, 1]" = torch.ops.aten.full.default([2, 132, 1], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:818 in _anchored_gate_G, code: delta_seq[:, 1:, :] = delta
        slice_10: "f32[2, 131, 1]" = torch.ops.aten.slice.Tensor(full, 1, 1, 9223372036854775807);  slice_10 = None
        slice_7: "f32[2, 131, 1]" = torch.ops.aten.slice.Tensor(full, 1, 1, 9223372036854775807)
        
         # File: C:\Users\antma\AppData\Roaming\Python\Python311\site-packages\torch\nn\modules\normalization.py:217 in forward, code: return F.layer_norm(
        sub: "f32[2, 132, 256]" = torch.ops.aten.sub.Tensor(arg0_1, getitem_1);  arg0_1 = getitem_1 = None
        add: "f32[2, 132, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[2, 132, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(mul, arg1_1);  mul = arg1_1 = None
        add_1: "f32[2, 132, 256]" = torch.ops.aten.add.Tensor(mul_1, arg2_1);  mul_1 = arg2_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:806 in _anchored_gate_G, code: gate_logits = F.linear(s_g, self.tok_emb.weight)  # [B,T,V]
        convert_element_type_1: "bf16[2, 132, 256]" = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16);  add_1 = None
        view: "bf16[264, 256]" = torch.ops.aten.reshape.default(convert_element_type_1, [264, 256]);  convert_element_type_1 = None
        convert_element_type: "bf16[4096, 256]" = torch.ops.prims.convert_element_type.default(arg3_1, torch.bfloat16);  arg3_1 = None
        permute: "bf16[256, 4096]" = torch.ops.aten.permute.default(convert_element_type, [1, 0]);  convert_element_type = None
        mm: "bf16[264, 4096]" = torch.ops.aten.mm.default(view, permute);  view = permute = None
        view_1: "bf16[2, 132, 4096]" = torch.ops.aten.reshape.default(mm, [2, 132, 4096]);  mm = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:807 in _anchored_gate_G, code: logp = F.log_softmax(gate_logits, dim=-1)          # [B,T,V]
        convert_element_type_4: "f32[2, 132, 4096]" = torch.ops.prims.convert_element_type.default(view_1, torch.float32);  view_1 = None
        amax: "f32[2, 132, 1]" = torch.ops.aten.amax.default(convert_element_type_4, [-1], True)
        sub_1: "f32[2, 132, 4096]" = torch.ops.aten.sub.Tensor(convert_element_type_4, amax);  convert_element_type_4 = amax = None
        exp: "f32[2, 132, 4096]" = torch.ops.aten.exp.default(sub_1)
        sum_1: "f32[2, 132, 1]" = torch.ops.aten.sum.dim_IntList(exp, [-1], True);  exp = None
        log: "f32[2, 132, 1]" = torch.ops.aten.log.default(sum_1);  sum_1 = None
        sub_2: "f32[2, 132, 4096]" = torch.ops.aten.sub.Tensor(sub_1, log);  sub_1 = log = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:811 in _anchored_gate_G, code: logp_next = logp[:, :-1, :].gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)  # [B,T-1]
        slice_4: "f32[2, 131, 4096]" = torch.ops.aten.slice.Tensor(sub_2, 1, 0, -1);  sub_2 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:810 in _anchored_gate_G, code: tgt = idx[:, 1:]                                   # [B,T-1]
        slice_2: "i64[2, 131]" = torch.ops.aten.slice.Tensor(arg4_1, 1, 1, 9223372036854775807);  arg4_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:811 in _anchored_gate_G, code: logp_next = logp[:, :-1, :].gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)  # [B,T-1]
        unsqueeze: "i64[2, 131, 1]" = torch.ops.aten.unsqueeze.default(slice_2, -1);  slice_2 = None
        gather: "f32[2, 131, 1]" = torch.ops.aten.gather.default(slice_4, -1, unsqueeze);  slice_4 = unsqueeze = None
        squeeze: "f32[2, 131]" = torch.ops.aten.squeeze.dim(gather, -1);  gather = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:812 in _anchored_gate_G, code: delta = -logp_next.unsqueeze(-1)                   # [B,T-1,1]
        unsqueeze_1: "f32[2, 131, 1]" = torch.ops.aten.unsqueeze.default(squeeze, -1);  squeeze = None
        neg: "f32[2, 131, 1]" = torch.ops.aten.neg.default(unsqueeze_1);  unsqueeze_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:818 in _anchored_gate_G, code: delta_seq[:, 1:, :] = delta
        copy: "f32[2, 131, 1]" = torch.ops.aten.copy.default(slice_7, neg);  slice_7 = neg = None
        
        # No stacktrace found for following nodes
        slice_scatter_default: "f32[2, 132, 1]" = torch.ops.aten.slice_scatter.default(full, copy, 1, 1, 9223372036854775807);  full = copy = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:142 in _causal_ema_scan, code: y = lam * x
        mul_2: "f32[2, 132, 1]" = torch.ops.aten.mul.Tensor(slice_scatter_default, 0.05)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:148 in _causal_ema_scan, code: y[:, t_step:, :] = y[:, t_step:, :] + cur_alpha * y[:, :-t_step, :]
        slice_24: "f32[2, 131, 1]" = torch.ops.aten.slice.Tensor(mul_2, 1, 1, 9223372036854775807);  slice_24 = None
        slice_21: "f32[2, 131, 1]" = torch.ops.aten.slice.Tensor(mul_2, 1, 1, 9223372036854775807)
        slice_15: "f32[2, 131, 1]" = torch.ops.aten.slice.Tensor(mul_2, 1, 1, 9223372036854775807)
        slice_18: "f32[2, 131, 1]" = torch.ops.aten.slice.Tensor(mul_2, 1, 0, -1)
        mul_3: "f32[2, 131, 1]" = torch.ops.aten.mul.Tensor(slice_18, 0.95);  slice_18 = None
        add_2: "f32[2, 131, 1]" = torch.ops.aten.add.Tensor(slice_15, mul_3);  slice_15 = mul_3 = None
        copy_1: "f32[2, 131, 1]" = torch.ops.aten.copy.default(slice_21, add_2);  slice_21 = add_2 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_1: "f32[2, 132, 1]" = torch.ops.aten.slice_scatter.default(mul_2, copy_1, 1, 1, 9223372036854775807);  mul_2 = copy_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:148 in _causal_ema_scan, code: y[:, t_step:, :] = y[:, t_step:, :] + cur_alpha * y[:, :-t_step, :]
        slice_47: "f32[2, 130, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_1, 1, 2, 9223372036854775807);  slice_47 = None
        slice_44: "f32[2, 130, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_1, 1, 2, 9223372036854775807)
        slice_38: "f32[2, 130, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_1, 1, 2, 9223372036854775807)
        slice_35: "f32[2, 130, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_1, 1, 0, -2)
        mul_4: "f32[2, 130, 1]" = torch.ops.aten.mul.Tensor(slice_35, 0.9025);  slice_35 = None
        add_3: "f32[2, 130, 1]" = torch.ops.aten.add.Tensor(slice_38, mul_4);  slice_38 = mul_4 = None
        copy_2: "f32[2, 130, 1]" = torch.ops.aten.copy.default(slice_44, add_3);  slice_44 = add_3 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_2: "f32[2, 132, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_1, copy_2, 1, 2, 9223372036854775807);  slice_scatter_default_1 = copy_2 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:148 in _causal_ema_scan, code: y[:, t_step:, :] = y[:, t_step:, :] + cur_alpha * y[:, :-t_step, :]
        slice_70: "f32[2, 128, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_2, 1, 4, 9223372036854775807);  slice_70 = None
        slice_67: "f32[2, 128, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_2, 1, 4, 9223372036854775807)
        slice_61: "f32[2, 128, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_2, 1, 4, 9223372036854775807)
        slice_58: "f32[2, 128, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_2, 1, 0, -4)
        mul_5: "f32[2, 128, 1]" = torch.ops.aten.mul.Tensor(slice_58, 0.81450625);  slice_58 = None
        add_4: "f32[2, 128, 1]" = torch.ops.aten.add.Tensor(slice_61, mul_5);  slice_61 = mul_5 = None
        copy_3: "f32[2, 128, 1]" = torch.ops.aten.copy.default(slice_67, add_4);  slice_67 = add_4 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_3: "f32[2, 132, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_2, copy_3, 1, 4, 9223372036854775807);  slice_scatter_default_2 = copy_3 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:148 in _causal_ema_scan, code: y[:, t_step:, :] = y[:, t_step:, :] + cur_alpha * y[:, :-t_step, :]
        slice_93: "f32[2, 124, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_3, 1, 8, 9223372036854775807);  slice_93 = None
        slice_90: "f32[2, 124, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_3, 1, 8, 9223372036854775807)
        slice_84: "f32[2, 124, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_3, 1, 8, 9223372036854775807)
        slice_81: "f32[2, 124, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_3, 1, 0, -8)
        mul_6: "f32[2, 124, 1]" = torch.ops.aten.mul.Tensor(slice_81, 0.6634204312890625);  slice_81 = None
        add_5: "f32[2, 124, 1]" = torch.ops.aten.add.Tensor(slice_84, mul_6);  slice_84 = mul_6 = None
        copy_4: "f32[2, 124, 1]" = torch.ops.aten.copy.default(slice_90, add_5);  slice_90 = add_5 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_4: "f32[2, 132, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_3, copy_4, 1, 8, 9223372036854775807);  slice_scatter_default_3 = copy_4 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:148 in _causal_ema_scan, code: y[:, t_step:, :] = y[:, t_step:, :] + cur_alpha * y[:, :-t_step, :]
        slice_116: "f32[2, 116, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_4, 1, 16, 9223372036854775807);  slice_116 = None
        slice_113: "f32[2, 116, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_4, 1, 16, 9223372036854775807)
        slice_107: "f32[2, 116, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_4, 1, 16, 9223372036854775807)
        slice_104: "f32[2, 116, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_4, 1, 0, -16)
        mul_7: "f32[2, 116, 1]" = torch.ops.aten.mul.Tensor(slice_104, 0.44012666865176564);  slice_104 = None
        add_6: "f32[2, 116, 1]" = torch.ops.aten.add.Tensor(slice_107, mul_7);  slice_107 = mul_7 = None
        copy_5: "f32[2, 116, 1]" = torch.ops.aten.copy.default(slice_113, add_6);  slice_113 = add_6 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_5: "f32[2, 132, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_4, copy_5, 1, 16, 9223372036854775807);  slice_scatter_default_4 = copy_5 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:148 in _causal_ema_scan, code: y[:, t_step:, :] = y[:, t_step:, :] + cur_alpha * y[:, :-t_step, :]
        slice_139: "f32[2, 100, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_5, 1, 32, 9223372036854775807);  slice_139 = None
        slice_136: "f32[2, 100, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_5, 1, 32, 9223372036854775807)
        slice_130: "f32[2, 100, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_5, 1, 32, 9223372036854775807)
        slice_127: "f32[2, 100, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_5, 1, 0, -32)
        mul_8: "f32[2, 100, 1]" = torch.ops.aten.mul.Tensor(slice_127, 0.19371148445850112);  slice_127 = None
        add_7: "f32[2, 100, 1]" = torch.ops.aten.add.Tensor(slice_130, mul_8);  slice_130 = mul_8 = None
        copy_6: "f32[2, 100, 1]" = torch.ops.aten.copy.default(slice_136, add_7);  slice_136 = add_7 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_6: "f32[2, 132, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_5, copy_6, 1, 32, 9223372036854775807);  slice_scatter_default_5 = copy_6 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:148 in _causal_ema_scan, code: y[:, t_step:, :] = y[:, t_step:, :] + cur_alpha * y[:, :-t_step, :]
        slice_162: "f32[2, 68, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_6, 1, 64, 9223372036854775807);  slice_162 = None
        slice_159: "f32[2, 68, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_6, 1, 64, 9223372036854775807)
        slice_153: "f32[2, 68, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_6, 1, 64, 9223372036854775807)
        slice_150: "f32[2, 68, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_6, 1, 0, -64)
        mul_9: "f32[2, 68, 1]" = torch.ops.aten.mul.Tensor(slice_150, 0.037524139211116116);  slice_150 = None
        add_8: "f32[2, 68, 1]" = torch.ops.aten.add.Tensor(slice_153, mul_9);  slice_153 = mul_9 = None
        copy_7: "f32[2, 68, 1]" = torch.ops.aten.copy.default(slice_159, add_8);  slice_159 = add_8 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_7: "f32[2, 132, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_6, copy_7, 1, 64, 9223372036854775807);  slice_scatter_default_6 = copy_7 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:148 in _causal_ema_scan, code: y[:, t_step:, :] = y[:, t_step:, :] + cur_alpha * y[:, :-t_step, :]
        slice_185: "f32[2, 4, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_7, 1, 128, 9223372036854775807);  slice_185 = None
        slice_182: "f32[2, 4, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_7, 1, 128, 9223372036854775807)
        slice_176: "f32[2, 4, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_7, 1, 128, 9223372036854775807)
        slice_173: "f32[2, 4, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_7, 1, 0, -128)
        mul_10: "f32[2, 4, 1]" = torch.ops.aten.mul.Tensor(slice_173, 0.001408061023535222);  slice_173 = None
        add_9: "f32[2, 4, 1]" = torch.ops.aten.add.Tensor(slice_176, mul_10);  slice_176 = mul_10 = None
        copy_8: "f32[2, 4, 1]" = torch.ops.aten.copy.default(slice_182, add_9);  slice_182 = add_9 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_8: "f32[2, 132, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_7, copy_8, 1, 128, 9223372036854775807);  slice_scatter_default_7 = copy_8 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:821 in _anchored_gate_G, code: g = delta_seq - bar
        sub_3: "f32[2, 132, 1]" = torch.ops.aten.sub.Tensor(slice_scatter_default, slice_scatter_default_8);  slice_scatter_default_8 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:822 in _anchored_gate_G, code: G_seq = torch.sigmoid(self.cfg.k_g * g)
        mul_11: "f32[2, 132, 1]" = torch.ops.aten.mul.Tensor(sub_3, 0.5);  sub_3 = None
        sigmoid: "f32[2, 132, 1]" = torch.ops.aten.sigmoid.default(mul_11);  mul_11 = None
        return (sigmoid, slice_scatter_default)
        