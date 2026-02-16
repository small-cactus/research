class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[2, 64, 1]", primals_2: "f32[2, 1, 1]", primals_3: "bf16[2, 64, 1]", primals_4: "f32[2, 64, 1]", primals_5: "f32[2, 1, 1]", primals_6: "f32[2, 1, 1]", primals_7: "f32[2, 1, 1]", primals_8: "f32[2, 1, 1]"):
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:205 in _control_scan_block, code: K_blk = torch.empty_like(e_blk)
        empty: "f32[2, 64, 1]" = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute: "f32[2, 64, 1]" = torch.ops.aten.permute.default(empty, [0, 1, 2]);  empty = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:206 in _control_scan_block, code: z2_blk = torch.empty_like(e_blk)
        empty_1: "f32[2, 64, 1]" = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_1: "f32[2, 64, 1]" = torch.ops.aten.permute.default(empty_1, [0, 1, 2]);  empty_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:207 in _control_scan_block, code: c_blk = torch.empty_like(e_blk)
        empty_2: "f32[2, 64, 1]" = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_2: "f32[2, 64, 1]" = torch.ops.aten.permute.default(empty_2, [0, 1, 2]);  empty_2 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:208 in _control_scan_block, code: Rm_blk = torch.empty_like(e_blk)
        empty_3: "f32[2, 64, 1]" = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_3: "f32[2, 64, 1]" = torch.ops.aten.permute.default(empty_3, [0, 1, 2]);  empty_3 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:209 in _control_scan_block, code: Rp_blk = torch.empty_like(e_blk)
        empty_4: "f32[2, 64, 1]" = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_4: "f32[2, 64, 1]" = torch.ops.aten.permute.default(empty_4, [0, 1, 2]);  empty_4 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:210 in _control_scan_block, code: P_blk = torch.empty_like(e_blk)
        empty_5: "f32[2, 64, 1]" = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_5: "f32[2, 64, 1]" = torch.ops.aten.permute.default(empty_5, [0, 1, 2]);  empty_5 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:211 in _control_scan_block, code: M_blk = torch.empty_like(e_blk)
        empty_6: "f32[2, 64, 1]" = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_6: "f32[2, 64, 1]" = torch.ops.aten.permute.default(empty_6, [0, 1, 2]);  empty_6 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:212 in _control_scan_block, code: V_blk = torch.empty_like(e_blk)
        empty_7: "f32[2, 64, 1]" = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_7: "f32[2, 64, 1]" = torch.ops.aten.permute.default(empty_7, [0, 1, 2]);  empty_7 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:213 in _control_scan_block, code: E_blk = torch.empty_like(e_blk)
        empty_8: "f32[2, 64, 1]" = torch.ops.aten.empty.memory_format([2, 64, 1], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute_8: "f32[2, 64, 1]" = torch.ops.aten.permute.default(empty_8, [0, 1, 2]);  empty_8 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp: "f32[2, 1, 1]" = torch.ops.aten.exp.default(primals_2)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp, 1e-06);  exp = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 0, 1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 0, 1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_8: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 0, 1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2, clamp_min);  slice_2 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(primals_5, 0.95);  primals_5 = None
        mul_1: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5, 0.05);  slice_5 = None
        add: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul, mul_1);  mul = mul_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_2: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(primals_6, 0.95);  primals_6 = None
        mul_3: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div, 0.05)
        add_1: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_4: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(primals_7, 0.95);  primals_7 = None
        mul_5: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub, sub)
        mul_6: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_5, 0.05);  mul_5 = None
        add_2: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_4, mul_6);  mul_4 = mul_6 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_1: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_2, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_1: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_1, 1.5)
        mul_7: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_1, 4.0);  sub_1 = None
        sub_2: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_1, 0.1)
        mul_8: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_2, 2.0);  sub_2 = None
        add_3: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_7, mul_8);  mul_7 = mul_8 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_3);  add_3 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_9: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid, 0.25)
        add_4: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_9, 0.01);  mul_9 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_5: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(primals_8, add_4);  add_4 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_6: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_5, clamp_min)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_2: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_6, 1e-06);  add_6 = None
        div_1: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_5, clamp_min_2);  clamp_min_2 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_10: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add, slice_8);  slice_8 = None
        mul_11: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_10, sub);  mul_10 = sub = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_12: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_11, 0.02);  mul_11 = None
        add_7: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(primals_2, mul_12);  mul_12 = None
        clamp_min_3: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_7, -8.0);  add_7 = None
        clamp_max: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_3, 8.0);  clamp_min_3 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_1: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_3: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_1)
        mul_13: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_3, add_5);  sub_3 = add_5 = None
        clamp_min_4: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_13, 1e-06);  mul_13 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_11: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute, 1, 0, 1)
        copy: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_11, div_1);  slice_11 = div_1 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute, copy, 1, 0, 1);  permute = copy = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_22: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_1, 1, 0, 1)
        copy_1: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_22, div);  slice_22 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_1: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute_1, copy_1, 1, 0, 1);  permute_1 = copy_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_33: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_2, 1, 0, 1)
        copy_2: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_33, sigmoid);  slice_33 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_2: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute_2, copy_2, 1, 0, 1);  permute_2 = copy_2 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_44: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_3, 1, 0, 1)
        copy_3: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_44, clamp_min);  slice_44 = clamp_min = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_3: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute_3, copy_3, 1, 0, 1);  permute_3 = copy_3 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_55: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_4, 1, 0, 1)
        copy_4: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_55, exp_1);  slice_55 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_4: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute_4, copy_4, 1, 0, 1);  permute_4 = copy_4 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_66: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_5, 1, 0, 1)
        copy_5: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_66, clamp_min_4);  slice_66 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_5: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute_5, copy_5, 1, 0, 1);  permute_5 = copy_5 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_77: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_6, 1, 0, 1)
        copy_6: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_77, add_1);  slice_77 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_6: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute_6, copy_6, 1, 0, 1);  permute_6 = copy_6 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_88: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_7, 1, 0, 1)
        copy_7: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_88, clamp_min_1);  slice_88 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_7: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute_7, copy_7, 1, 0, 1);  permute_7 = copy_7 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_99: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_8, 1, 0, 1)
        copy_8: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_99, add);  slice_99 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_8: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute_8, copy_8, 1, 0, 1);  permute_8 = copy_8 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_5: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_1, 1e-06);  exp_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_110: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 1, 2)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_113: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 1, 2)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_116: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 1, 2)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_2: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_110, clamp_min_5);  slice_110 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_14: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add, 0.95)
        mul_15: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_113, 0.05);  slice_113 = None
        add_8: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_14, mul_15);  mul_14 = mul_15 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_16: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_1, 0.95);  add_1 = None
        mul_17: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_2, 0.05)
        add_9: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_16, mul_17);  mul_16 = mul_17 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_4: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_2, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_18: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_1, 0.95);  clamp_min_1 = None
        mul_19: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_4, sub_4)
        mul_20: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_19, 0.05);  mul_19 = None
        add_10: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_18, mul_20);  mul_18 = mul_20 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_6: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_10, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_5: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_9, 1.5)
        mul_21: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_5, 4.0);  sub_5 = None
        sub_6: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_6, 0.1)
        mul_22: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_6, 2.0);  sub_6 = None
        add_11: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_21, mul_22);  mul_21 = mul_22 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_1: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_11);  add_11 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_23: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_1, 0.25)
        add_12: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_23, 0.01);  mul_23 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_13: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_4, add_12);  clamp_min_4 = add_12 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_14: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_13, clamp_min_5)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_7: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_14, 1e-06);  add_14 = None
        div_3: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_13, clamp_min_7);  clamp_min_7 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_24: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_8, slice_116);  slice_116 = None
        mul_25: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_24, sub_4);  mul_24 = sub_4 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_26: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_25, 0.02);  mul_25 = None
        add_15: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max, mul_26);  clamp_max = mul_26 = None
        clamp_min_8: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_15, -8.0)
        clamp_max_1: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_8, 8.0);  clamp_min_8 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_3: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_7: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_3)
        mul_27: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_7, add_13);  sub_7 = None
        clamp_min_9: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_27, 1e-06);  mul_27 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_122: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default, 1, 1, 2)
        copy_9: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_122, div_3);  slice_122 = div_3 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_9: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default, copy_9, 1, 1, 2);  slice_scatter_default = copy_9 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_136: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_1, 1, 1, 2)
        copy_10: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_136, div_2);  slice_136 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_10: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_1, copy_10, 1, 1, 2);  slice_scatter_default_1 = copy_10 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_150: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_2, 1, 1, 2)
        copy_11: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_150, sigmoid_1);  slice_150 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_11: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_2, copy_11, 1, 1, 2);  slice_scatter_default_2 = copy_11 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_164: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_3, 1, 1, 2)
        copy_12: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_164, clamp_min_5);  slice_164 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_12: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_3, copy_12, 1, 1, 2);  slice_scatter_default_3 = copy_12 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_178: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_4, 1, 1, 2)
        copy_13: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_178, exp_3);  slice_178 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_13: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_4, copy_13, 1, 1, 2);  slice_scatter_default_4 = copy_13 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_192: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_5, 1, 1, 2)
        copy_14: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_192, clamp_min_9);  slice_192 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_14: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_5, copy_14, 1, 1, 2);  slice_scatter_default_5 = copy_14 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_206: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_6, 1, 1, 2)
        copy_15: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_206, add_9);  slice_206 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_15: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_6, copy_15, 1, 1, 2);  slice_scatter_default_6 = copy_15 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_220: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_7, 1, 1, 2)
        copy_16: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_220, clamp_min_6);  slice_220 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_16: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_7, copy_16, 1, 1, 2);  slice_scatter_default_7 = copy_16 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_234: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_8, 1, 1, 2)
        copy_17: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_234, add_8);  slice_234 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_17: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_8, copy_17, 1, 1, 2);  slice_scatter_default_8 = copy_17 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_10: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_3, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_245: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 2, 3)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_248: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 2, 3)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_251: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 2, 3)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_4: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_245, clamp_min_10);  slice_245 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_28: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_8, 0.95)
        mul_29: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_248, 0.05);  slice_248 = None
        add_16: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_28, mul_29);  mul_28 = mul_29 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_30: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_9, 0.95);  add_9 = None
        mul_31: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_4, 0.05)
        add_17: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_30, mul_31);  mul_30 = mul_31 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_8: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_4, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_32: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_6, 0.95);  clamp_min_6 = None
        mul_33: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_8, sub_8)
        mul_34: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_33, 0.05);  mul_33 = None
        add_18: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_32, mul_34);  mul_32 = mul_34 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_11: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_18, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_9: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_17, 1.5)
        mul_35: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_9, 4.0);  sub_9 = None
        sub_10: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_11, 0.1)
        mul_36: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_10, 2.0);  sub_10 = None
        add_19: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_35, mul_36);  mul_35 = mul_36 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_2: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_19);  add_19 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_37: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_2, 0.25)
        add_20: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_37, 0.01);  mul_37 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_21: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_9, add_20);  clamp_min_9 = add_20 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_22: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_21, clamp_min_10)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_12: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_22, 1e-06);  add_22 = None
        div_5: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_21, clamp_min_12);  clamp_min_12 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_38: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_16, slice_251);  slice_251 = None
        mul_39: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_38, sub_8);  mul_38 = sub_8 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_40: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_39, 0.02);  mul_39 = None
        add_23: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_1, mul_40);  clamp_max_1 = mul_40 = None
        clamp_min_13: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_23, -8.0)
        clamp_max_2: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_13, 8.0);  clamp_min_13 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_5: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_2)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_11: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_5)
        mul_41: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_11, add_21);  sub_11 = None
        clamp_min_14: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_41, 1e-06);  mul_41 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_257: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_9, 1, 2, 3)
        copy_18: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_257, div_5);  slice_257 = div_5 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_18: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_9, copy_18, 1, 2, 3);  slice_scatter_default_9 = copy_18 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_271: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_10, 1, 2, 3)
        copy_19: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_271, div_4);  slice_271 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_19: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_10, copy_19, 1, 2, 3);  slice_scatter_default_10 = copy_19 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_285: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_11, 1, 2, 3)
        copy_20: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_285, sigmoid_2);  slice_285 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_20: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_11, copy_20, 1, 2, 3);  slice_scatter_default_11 = copy_20 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_299: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_12, 1, 2, 3)
        copy_21: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_299, clamp_min_10);  slice_299 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_21: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_12, copy_21, 1, 2, 3);  slice_scatter_default_12 = copy_21 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_313: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_13, 1, 2, 3)
        copy_22: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_313, exp_5);  slice_313 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_22: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_13, copy_22, 1, 2, 3);  slice_scatter_default_13 = copy_22 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_327: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_14, 1, 2, 3)
        copy_23: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_327, clamp_min_14);  slice_327 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_23: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_14, copy_23, 1, 2, 3);  slice_scatter_default_14 = copy_23 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_341: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_15, 1, 2, 3)
        copy_24: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_341, add_17);  slice_341 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_24: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_15, copy_24, 1, 2, 3);  slice_scatter_default_15 = copy_24 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_355: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_16, 1, 2, 3)
        copy_25: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_355, clamp_min_11);  slice_355 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_25: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_16, copy_25, 1, 2, 3);  slice_scatter_default_16 = copy_25 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_369: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_17, 1, 2, 3)
        copy_26: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_369, add_16);  slice_369 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_26: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_17, copy_26, 1, 2, 3);  slice_scatter_default_17 = copy_26 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_15: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_5, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_380: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 3, 4)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_383: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 3, 4)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_386: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 3, 4)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_6: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_380, clamp_min_15);  slice_380 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_42: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_16, 0.95)
        mul_43: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_383, 0.05);  slice_383 = None
        add_24: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_42, mul_43);  mul_42 = mul_43 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_44: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_17, 0.95);  add_17 = None
        mul_45: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_6, 0.05)
        add_25: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_44, mul_45);  mul_44 = mul_45 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_12: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_6, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_46: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_11, 0.95);  clamp_min_11 = None
        mul_47: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_12, sub_12)
        mul_48: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_47, 0.05);  mul_47 = None
        add_26: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_46, mul_48);  mul_46 = mul_48 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_16: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_26, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_13: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_25, 1.5)
        mul_49: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_13, 4.0);  sub_13 = None
        sub_14: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_16, 0.1)
        mul_50: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_14, 2.0);  sub_14 = None
        add_27: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_49, mul_50);  mul_49 = mul_50 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_3: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_27);  add_27 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_51: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_3, 0.25)
        add_28: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_51, 0.01);  mul_51 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_29: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_14, add_28);  clamp_min_14 = add_28 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_30: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_29, clamp_min_15)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_17: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_30, 1e-06);  add_30 = None
        div_7: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_29, clamp_min_17);  clamp_min_17 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_52: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_24, slice_386);  slice_386 = None
        mul_53: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_52, sub_12);  mul_52 = sub_12 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_54: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_53, 0.02);  mul_53 = None
        add_31: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_2, mul_54);  clamp_max_2 = mul_54 = None
        clamp_min_18: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_31, -8.0)
        clamp_max_3: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_18, 8.0);  clamp_min_18 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_7: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_3)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_15: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_7)
        mul_55: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_15, add_29);  sub_15 = None
        clamp_min_19: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_55, 1e-06);  mul_55 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_392: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_18, 1, 3, 4)
        copy_27: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_392, div_7);  slice_392 = div_7 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_27: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_18, copy_27, 1, 3, 4);  slice_scatter_default_18 = copy_27 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_406: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_19, 1, 3, 4)
        copy_28: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_406, div_6);  slice_406 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_28: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_19, copy_28, 1, 3, 4);  slice_scatter_default_19 = copy_28 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_420: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_20, 1, 3, 4)
        copy_29: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_420, sigmoid_3);  slice_420 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_29: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_20, copy_29, 1, 3, 4);  slice_scatter_default_20 = copy_29 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_434: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_21, 1, 3, 4)
        copy_30: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_434, clamp_min_15);  slice_434 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_30: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_21, copy_30, 1, 3, 4);  slice_scatter_default_21 = copy_30 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_448: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_22, 1, 3, 4)
        copy_31: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_448, exp_7);  slice_448 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_31: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_22, copy_31, 1, 3, 4);  slice_scatter_default_22 = copy_31 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_462: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_23, 1, 3, 4)
        copy_32: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_462, clamp_min_19);  slice_462 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_32: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_23, copy_32, 1, 3, 4);  slice_scatter_default_23 = copy_32 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_476: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_24, 1, 3, 4)
        copy_33: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_476, add_25);  slice_476 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_33: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_24, copy_33, 1, 3, 4);  slice_scatter_default_24 = copy_33 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_490: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_25, 1, 3, 4)
        copy_34: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_490, clamp_min_16);  slice_490 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_34: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_25, copy_34, 1, 3, 4);  slice_scatter_default_25 = copy_34 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_504: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_26, 1, 3, 4)
        copy_35: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_504, add_24);  slice_504 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_35: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_26, copy_35, 1, 3, 4);  slice_scatter_default_26 = copy_35 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_20: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_7, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_515: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 4, 5)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_518: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 4, 5)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_521: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 4, 5)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_8: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_515, clamp_min_20);  slice_515 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_56: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_24, 0.95)
        mul_57: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_518, 0.05);  slice_518 = None
        add_32: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_56, mul_57);  mul_56 = mul_57 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_58: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_25, 0.95);  add_25 = None
        mul_59: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_8, 0.05)
        add_33: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_58, mul_59);  mul_58 = mul_59 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_16: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_8, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_60: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_16, 0.95);  clamp_min_16 = None
        mul_61: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_16, sub_16)
        mul_62: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_61, 0.05);  mul_61 = None
        add_34: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_60, mul_62);  mul_60 = mul_62 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_21: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_34, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_17: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_33, 1.5)
        mul_63: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_17, 4.0);  sub_17 = None
        sub_18: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_21, 0.1)
        mul_64: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_18, 2.0);  sub_18 = None
        add_35: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_63, mul_64);  mul_63 = mul_64 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_4: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_35);  add_35 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_65: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_4, 0.25)
        add_36: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_65, 0.01);  mul_65 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_37: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_19, add_36);  clamp_min_19 = add_36 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_38: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_37, clamp_min_20)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_22: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_38, 1e-06);  add_38 = None
        div_9: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_37, clamp_min_22);  clamp_min_22 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_66: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_32, slice_521);  slice_521 = None
        mul_67: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_66, sub_16);  mul_66 = sub_16 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_68: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_67, 0.02);  mul_67 = None
        add_39: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_3, mul_68);  clamp_max_3 = mul_68 = None
        clamp_min_23: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_39, -8.0)
        clamp_max_4: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_23, 8.0);  clamp_min_23 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_9: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_4)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_19: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_9)
        mul_69: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_19, add_37);  sub_19 = None
        clamp_min_24: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_69, 1e-06);  mul_69 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_527: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_27, 1, 4, 5)
        copy_36: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_527, div_9);  slice_527 = div_9 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_36: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_27, copy_36, 1, 4, 5);  slice_scatter_default_27 = copy_36 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_541: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_28, 1, 4, 5)
        copy_37: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_541, div_8);  slice_541 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_37: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_28, copy_37, 1, 4, 5);  slice_scatter_default_28 = copy_37 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_555: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_29, 1, 4, 5)
        copy_38: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_555, sigmoid_4);  slice_555 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_38: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_29, copy_38, 1, 4, 5);  slice_scatter_default_29 = copy_38 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_569: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_30, 1, 4, 5)
        copy_39: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_569, clamp_min_20);  slice_569 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_39: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_30, copy_39, 1, 4, 5);  slice_scatter_default_30 = copy_39 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_583: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_31, 1, 4, 5)
        copy_40: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_583, exp_9);  slice_583 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_40: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_31, copy_40, 1, 4, 5);  slice_scatter_default_31 = copy_40 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_597: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_32, 1, 4, 5)
        copy_41: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_597, clamp_min_24);  slice_597 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_41: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_32, copy_41, 1, 4, 5);  slice_scatter_default_32 = copy_41 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_611: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_33, 1, 4, 5)
        copy_42: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_611, add_33);  slice_611 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_42: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_33, copy_42, 1, 4, 5);  slice_scatter_default_33 = copy_42 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_625: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_34, 1, 4, 5)
        copy_43: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_625, clamp_min_21);  slice_625 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_43: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_34, copy_43, 1, 4, 5);  slice_scatter_default_34 = copy_43 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_639: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_35, 1, 4, 5)
        copy_44: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_639, add_32);  slice_639 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_44: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_35, copy_44, 1, 4, 5);  slice_scatter_default_35 = copy_44 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_25: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_9, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_650: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 5, 6)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_653: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 5, 6)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_656: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 5, 6)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_10: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_650, clamp_min_25);  slice_650 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_70: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_32, 0.95)
        mul_71: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_653, 0.05);  slice_653 = None
        add_40: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_70, mul_71);  mul_70 = mul_71 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_72: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_33, 0.95);  add_33 = None
        mul_73: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_10, 0.05)
        add_41: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_72, mul_73);  mul_72 = mul_73 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_20: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_10, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_74: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_21, 0.95);  clamp_min_21 = None
        mul_75: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_20, sub_20)
        mul_76: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_75, 0.05);  mul_75 = None
        add_42: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_74, mul_76);  mul_74 = mul_76 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_26: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_42, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_21: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_41, 1.5)
        mul_77: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_21, 4.0);  sub_21 = None
        sub_22: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_26, 0.1)
        mul_78: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_22, 2.0);  sub_22 = None
        add_43: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_77, mul_78);  mul_77 = mul_78 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_5: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_43);  add_43 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_79: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_5, 0.25)
        add_44: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_79, 0.01);  mul_79 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_45: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_24, add_44);  clamp_min_24 = add_44 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_46: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_45, clamp_min_25)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_27: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_46, 1e-06);  add_46 = None
        div_11: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_45, clamp_min_27);  clamp_min_27 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_80: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_40, slice_656);  slice_656 = None
        mul_81: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_80, sub_20);  mul_80 = sub_20 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_82: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_81, 0.02);  mul_81 = None
        add_47: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_4, mul_82);  clamp_max_4 = mul_82 = None
        clamp_min_28: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_47, -8.0)
        clamp_max_5: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_28, 8.0);  clamp_min_28 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_11: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_5)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_23: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_11)
        mul_83: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_23, add_45);  sub_23 = None
        clamp_min_29: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_83, 1e-06);  mul_83 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_662: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_36, 1, 5, 6)
        copy_45: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_662, div_11);  slice_662 = div_11 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_45: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_36, copy_45, 1, 5, 6);  slice_scatter_default_36 = copy_45 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_676: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_37, 1, 5, 6)
        copy_46: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_676, div_10);  slice_676 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_46: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_37, copy_46, 1, 5, 6);  slice_scatter_default_37 = copy_46 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_690: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_38, 1, 5, 6)
        copy_47: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_690, sigmoid_5);  slice_690 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_47: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_38, copy_47, 1, 5, 6);  slice_scatter_default_38 = copy_47 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_704: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_39, 1, 5, 6)
        copy_48: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_704, clamp_min_25);  slice_704 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_48: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_39, copy_48, 1, 5, 6);  slice_scatter_default_39 = copy_48 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_718: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_40, 1, 5, 6)
        copy_49: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_718, exp_11);  slice_718 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_49: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_40, copy_49, 1, 5, 6);  slice_scatter_default_40 = copy_49 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_732: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_41, 1, 5, 6)
        copy_50: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_732, clamp_min_29);  slice_732 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_50: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_41, copy_50, 1, 5, 6);  slice_scatter_default_41 = copy_50 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_746: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_42, 1, 5, 6)
        copy_51: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_746, add_41);  slice_746 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_51: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_42, copy_51, 1, 5, 6);  slice_scatter_default_42 = copy_51 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_760: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_43, 1, 5, 6)
        copy_52: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_760, clamp_min_26);  slice_760 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_52: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_43, copy_52, 1, 5, 6);  slice_scatter_default_43 = copy_52 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_774: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_44, 1, 5, 6)
        copy_53: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_774, add_40);  slice_774 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_53: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_44, copy_53, 1, 5, 6);  slice_scatter_default_44 = copy_53 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_30: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_11, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_785: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 6, 7)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_788: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 6, 7)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_791: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 6, 7)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_12: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_785, clamp_min_30);  slice_785 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_84: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_40, 0.95)
        mul_85: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_788, 0.05);  slice_788 = None
        add_48: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_84, mul_85);  mul_84 = mul_85 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_86: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_41, 0.95);  add_41 = None
        mul_87: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_12, 0.05)
        add_49: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_86, mul_87);  mul_86 = mul_87 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_24: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_12, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_88: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_26, 0.95);  clamp_min_26 = None
        mul_89: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_24, sub_24)
        mul_90: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_89, 0.05);  mul_89 = None
        add_50: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_88, mul_90);  mul_88 = mul_90 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_31: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_50, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_25: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_49, 1.5)
        mul_91: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_25, 4.0);  sub_25 = None
        sub_26: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_31, 0.1)
        mul_92: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_26, 2.0);  sub_26 = None
        add_51: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_91, mul_92);  mul_91 = mul_92 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_6: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_51);  add_51 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_93: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_6, 0.25)
        add_52: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_93, 0.01);  mul_93 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_53: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_29, add_52);  clamp_min_29 = add_52 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_54: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_53, clamp_min_30)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_32: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_54, 1e-06);  add_54 = None
        div_13: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_53, clamp_min_32);  clamp_min_32 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_94: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_48, slice_791);  slice_791 = None
        mul_95: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_94, sub_24);  mul_94 = sub_24 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_96: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_95, 0.02);  mul_95 = None
        add_55: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_5, mul_96);  clamp_max_5 = mul_96 = None
        clamp_min_33: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_55, -8.0)
        clamp_max_6: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_33, 8.0);  clamp_min_33 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_13: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_6)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_27: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_13)
        mul_97: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_27, add_53);  sub_27 = None
        clamp_min_34: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_97, 1e-06);  mul_97 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_797: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_45, 1, 6, 7)
        copy_54: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_797, div_13);  slice_797 = div_13 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_54: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_45, copy_54, 1, 6, 7);  slice_scatter_default_45 = copy_54 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_811: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_46, 1, 6, 7)
        copy_55: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_811, div_12);  slice_811 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_55: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_46, copy_55, 1, 6, 7);  slice_scatter_default_46 = copy_55 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_825: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_47, 1, 6, 7)
        copy_56: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_825, sigmoid_6);  slice_825 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_56: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_47, copy_56, 1, 6, 7);  slice_scatter_default_47 = copy_56 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_839: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_48, 1, 6, 7)
        copy_57: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_839, clamp_min_30);  slice_839 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_57: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_48, copy_57, 1, 6, 7);  slice_scatter_default_48 = copy_57 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_853: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_49, 1, 6, 7)
        copy_58: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_853, exp_13);  slice_853 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_58: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_49, copy_58, 1, 6, 7);  slice_scatter_default_49 = copy_58 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_867: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_50, 1, 6, 7)
        copy_59: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_867, clamp_min_34);  slice_867 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_59: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_50, copy_59, 1, 6, 7);  slice_scatter_default_50 = copy_59 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_881: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_51, 1, 6, 7)
        copy_60: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_881, add_49);  slice_881 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_60: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_51, copy_60, 1, 6, 7);  slice_scatter_default_51 = copy_60 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_895: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_52, 1, 6, 7)
        copy_61: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_895, clamp_min_31);  slice_895 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_61: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_52, copy_61, 1, 6, 7);  slice_scatter_default_52 = copy_61 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_909: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_53, 1, 6, 7)
        copy_62: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_909, add_48);  slice_909 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_62: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_53, copy_62, 1, 6, 7);  slice_scatter_default_53 = copy_62 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_35: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_13, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_920: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 7, 8)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_923: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 7, 8)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_926: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 7, 8)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_14: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_920, clamp_min_35);  slice_920 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_98: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_48, 0.95)
        mul_99: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_923, 0.05);  slice_923 = None
        add_56: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_98, mul_99);  mul_98 = mul_99 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_100: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_49, 0.95);  add_49 = None
        mul_101: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_14, 0.05)
        add_57: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_100, mul_101);  mul_100 = mul_101 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_28: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_14, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_102: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_31, 0.95);  clamp_min_31 = None
        mul_103: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_28, sub_28)
        mul_104: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_103, 0.05);  mul_103 = None
        add_58: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_102, mul_104);  mul_102 = mul_104 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_36: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_58, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_29: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_57, 1.5)
        mul_105: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_29, 4.0);  sub_29 = None
        sub_30: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_36, 0.1)
        mul_106: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_30, 2.0);  sub_30 = None
        add_59: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_105, mul_106);  mul_105 = mul_106 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_7: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_59);  add_59 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_107: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_7, 0.25)
        add_60: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_107, 0.01);  mul_107 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_61: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_34, add_60);  clamp_min_34 = add_60 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_62: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_61, clamp_min_35)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_37: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_62, 1e-06);  add_62 = None
        div_15: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_61, clamp_min_37);  clamp_min_37 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_108: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_56, slice_926);  slice_926 = None
        mul_109: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_108, sub_28);  mul_108 = sub_28 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_110: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_109, 0.02);  mul_109 = None
        add_63: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_6, mul_110);  clamp_max_6 = mul_110 = None
        clamp_min_38: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_63, -8.0)
        clamp_max_7: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_38, 8.0);  clamp_min_38 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_15: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_7)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_31: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_15)
        mul_111: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_31, add_61);  sub_31 = None
        clamp_min_39: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_111, 1e-06);  mul_111 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_932: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_54, 1, 7, 8)
        copy_63: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_932, div_15);  slice_932 = div_15 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_63: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_54, copy_63, 1, 7, 8);  slice_scatter_default_54 = copy_63 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_946: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_55, 1, 7, 8)
        copy_64: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_946, div_14);  slice_946 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_64: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_55, copy_64, 1, 7, 8);  slice_scatter_default_55 = copy_64 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_960: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_56, 1, 7, 8)
        copy_65: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_960, sigmoid_7);  slice_960 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_65: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_56, copy_65, 1, 7, 8);  slice_scatter_default_56 = copy_65 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_974: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_57, 1, 7, 8)
        copy_66: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_974, clamp_min_35);  slice_974 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_66: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_57, copy_66, 1, 7, 8);  slice_scatter_default_57 = copy_66 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_988: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_58, 1, 7, 8)
        copy_67: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_988, exp_15);  slice_988 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_67: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_58, copy_67, 1, 7, 8);  slice_scatter_default_58 = copy_67 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1002: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_59, 1, 7, 8)
        copy_68: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1002, clamp_min_39);  slice_1002 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_68: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_59, copy_68, 1, 7, 8);  slice_scatter_default_59 = copy_68 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1016: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_60, 1, 7, 8)
        copy_69: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1016, add_57);  slice_1016 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_69: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_60, copy_69, 1, 7, 8);  slice_scatter_default_60 = copy_69 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1030: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_61, 1, 7, 8)
        copy_70: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1030, clamp_min_36);  slice_1030 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_70: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_61, copy_70, 1, 7, 8);  slice_scatter_default_61 = copy_70 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1044: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_62, 1, 7, 8)
        copy_71: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1044, add_56);  slice_1044 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_71: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_62, copy_71, 1, 7, 8);  slice_scatter_default_62 = copy_71 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_40: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_15, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_1055: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 8, 9)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_1058: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 8, 9)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_1061: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 8, 9)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_16: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_1055, clamp_min_40);  slice_1055 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_112: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_56, 0.95)
        mul_113: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_1058, 0.05);  slice_1058 = None
        add_64: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_112, mul_113);  mul_112 = mul_113 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_114: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_57, 0.95);  add_57 = None
        mul_115: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_16, 0.05)
        add_65: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_114, mul_115);  mul_114 = mul_115 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_32: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_16, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_116: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_36, 0.95);  clamp_min_36 = None
        mul_117: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_32, sub_32)
        mul_118: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_117, 0.05);  mul_117 = None
        add_66: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_116, mul_118);  mul_116 = mul_118 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_41: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_66, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_33: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_65, 1.5)
        mul_119: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_33, 4.0);  sub_33 = None
        sub_34: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_41, 0.1)
        mul_120: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_34, 2.0);  sub_34 = None
        add_67: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_119, mul_120);  mul_119 = mul_120 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_8: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_67);  add_67 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_121: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_8, 0.25)
        add_68: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_121, 0.01);  mul_121 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_69: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_39, add_68);  clamp_min_39 = add_68 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_70: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_69, clamp_min_40)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_42: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_70, 1e-06);  add_70 = None
        div_17: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_69, clamp_min_42);  clamp_min_42 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_122: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_64, slice_1061);  slice_1061 = None
        mul_123: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_122, sub_32);  mul_122 = sub_32 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_124: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_123, 0.02);  mul_123 = None
        add_71: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_7, mul_124);  clamp_max_7 = mul_124 = None
        clamp_min_43: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_71, -8.0)
        clamp_max_8: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_43, 8.0);  clamp_min_43 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_17: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_8)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_35: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_17)
        mul_125: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_35, add_69);  sub_35 = None
        clamp_min_44: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_125, 1e-06);  mul_125 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_1067: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_63, 1, 8, 9)
        copy_72: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1067, div_17);  slice_1067 = div_17 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_72: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_63, copy_72, 1, 8, 9);  slice_scatter_default_63 = copy_72 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_1081: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_64, 1, 8, 9)
        copy_73: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1081, div_16);  slice_1081 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_73: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_64, copy_73, 1, 8, 9);  slice_scatter_default_64 = copy_73 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_1095: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_65, 1, 8, 9)
        copy_74: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1095, sigmoid_8);  slice_1095 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_74: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_65, copy_74, 1, 8, 9);  slice_scatter_default_65 = copy_74 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_1109: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_66, 1, 8, 9)
        copy_75: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1109, clamp_min_40);  slice_1109 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_75: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_66, copy_75, 1, 8, 9);  slice_scatter_default_66 = copy_75 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1123: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_67, 1, 8, 9)
        copy_76: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1123, exp_17);  slice_1123 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_76: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_67, copy_76, 1, 8, 9);  slice_scatter_default_67 = copy_76 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1137: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_68, 1, 8, 9)
        copy_77: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1137, clamp_min_44);  slice_1137 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_77: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_68, copy_77, 1, 8, 9);  slice_scatter_default_68 = copy_77 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1151: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_69, 1, 8, 9)
        copy_78: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1151, add_65);  slice_1151 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_78: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_69, copy_78, 1, 8, 9);  slice_scatter_default_69 = copy_78 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1165: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_70, 1, 8, 9)
        copy_79: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1165, clamp_min_41);  slice_1165 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_79: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_70, copy_79, 1, 8, 9);  slice_scatter_default_70 = copy_79 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1179: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_71, 1, 8, 9)
        copy_80: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1179, add_64);  slice_1179 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_80: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_71, copy_80, 1, 8, 9);  slice_scatter_default_71 = copy_80 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_45: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_17, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_1190: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 9, 10)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_1193: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 9, 10)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_1196: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 9, 10)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_18: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_1190, clamp_min_45);  slice_1190 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_126: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_64, 0.95)
        mul_127: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_1193, 0.05);  slice_1193 = None
        add_72: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_126, mul_127);  mul_126 = mul_127 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_128: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_65, 0.95);  add_65 = None
        mul_129: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_18, 0.05)
        add_73: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_128, mul_129);  mul_128 = mul_129 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_36: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_18, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_130: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_41, 0.95);  clamp_min_41 = None
        mul_131: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_36, sub_36)
        mul_132: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_131, 0.05);  mul_131 = None
        add_74: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_130, mul_132);  mul_130 = mul_132 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_46: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_74, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_37: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_73, 1.5)
        mul_133: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_37, 4.0);  sub_37 = None
        sub_38: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_46, 0.1)
        mul_134: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_38, 2.0);  sub_38 = None
        add_75: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_133, mul_134);  mul_133 = mul_134 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_9: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_75);  add_75 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_135: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_9, 0.25)
        add_76: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_135, 0.01);  mul_135 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_77: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_44, add_76);  clamp_min_44 = add_76 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_78: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_77, clamp_min_45)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_47: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_78, 1e-06);  add_78 = None
        div_19: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_77, clamp_min_47);  clamp_min_47 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_136: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_72, slice_1196);  slice_1196 = None
        mul_137: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_136, sub_36);  mul_136 = sub_36 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_138: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_137, 0.02);  mul_137 = None
        add_79: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_8, mul_138);  clamp_max_8 = mul_138 = None
        clamp_min_48: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_79, -8.0)
        clamp_max_9: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_48, 8.0);  clamp_min_48 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_19: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_9)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_39: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_19)
        mul_139: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_39, add_77);  sub_39 = None
        clamp_min_49: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_139, 1e-06);  mul_139 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_1202: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_72, 1, 9, 10)
        copy_81: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1202, div_19);  slice_1202 = div_19 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_81: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_72, copy_81, 1, 9, 10);  slice_scatter_default_72 = copy_81 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_1216: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_73, 1, 9, 10)
        copy_82: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1216, div_18);  slice_1216 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_82: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_73, copy_82, 1, 9, 10);  slice_scatter_default_73 = copy_82 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_1230: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_74, 1, 9, 10)
        copy_83: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1230, sigmoid_9);  slice_1230 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_83: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_74, copy_83, 1, 9, 10);  slice_scatter_default_74 = copy_83 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_1244: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_75, 1, 9, 10)
        copy_84: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1244, clamp_min_45);  slice_1244 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_84: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_75, copy_84, 1, 9, 10);  slice_scatter_default_75 = copy_84 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1258: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_76, 1, 9, 10)
        copy_85: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1258, exp_19);  slice_1258 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_85: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_76, copy_85, 1, 9, 10);  slice_scatter_default_76 = copy_85 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1272: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_77, 1, 9, 10)
        copy_86: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1272, clamp_min_49);  slice_1272 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_86: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_77, copy_86, 1, 9, 10);  slice_scatter_default_77 = copy_86 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1286: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_78, 1, 9, 10)
        copy_87: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1286, add_73);  slice_1286 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_87: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_78, copy_87, 1, 9, 10);  slice_scatter_default_78 = copy_87 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1300: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_79, 1, 9, 10)
        copy_88: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1300, clamp_min_46);  slice_1300 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_88: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_79, copy_88, 1, 9, 10);  slice_scatter_default_79 = copy_88 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1314: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_80, 1, 9, 10)
        copy_89: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1314, add_72);  slice_1314 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_89: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_80, copy_89, 1, 9, 10);  slice_scatter_default_80 = copy_89 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_50: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_19, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_1325: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 10, 11)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_1328: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 10, 11)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_1331: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 10, 11)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_20: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_1325, clamp_min_50);  slice_1325 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_140: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_72, 0.95)
        mul_141: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_1328, 0.05);  slice_1328 = None
        add_80: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_140, mul_141);  mul_140 = mul_141 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_142: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_73, 0.95);  add_73 = None
        mul_143: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_20, 0.05)
        add_81: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_142, mul_143);  mul_142 = mul_143 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_40: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_20, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_144: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_46, 0.95);  clamp_min_46 = None
        mul_145: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_40, sub_40)
        mul_146: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_145, 0.05);  mul_145 = None
        add_82: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_144, mul_146);  mul_144 = mul_146 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_51: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_82, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_41: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_81, 1.5)
        mul_147: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_41, 4.0);  sub_41 = None
        sub_42: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_51, 0.1)
        mul_148: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_42, 2.0);  sub_42 = None
        add_83: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_147, mul_148);  mul_147 = mul_148 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_10: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_83);  add_83 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_149: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_10, 0.25)
        add_84: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_149, 0.01);  mul_149 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_85: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_49, add_84);  clamp_min_49 = add_84 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_86: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_85, clamp_min_50)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_52: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_86, 1e-06);  add_86 = None
        div_21: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_85, clamp_min_52);  clamp_min_52 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_150: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_80, slice_1331);  slice_1331 = None
        mul_151: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_150, sub_40);  mul_150 = sub_40 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_152: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_151, 0.02);  mul_151 = None
        add_87: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_9, mul_152);  clamp_max_9 = mul_152 = None
        clamp_min_53: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_87, -8.0)
        clamp_max_10: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_53, 8.0);  clamp_min_53 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_21: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_10)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_43: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_21)
        mul_153: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_43, add_85);  sub_43 = None
        clamp_min_54: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_153, 1e-06);  mul_153 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_1337: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_81, 1, 10, 11)
        copy_90: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1337, div_21);  slice_1337 = div_21 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_90: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_81, copy_90, 1, 10, 11);  slice_scatter_default_81 = copy_90 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_1351: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_82, 1, 10, 11)
        copy_91: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1351, div_20);  slice_1351 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_91: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_82, copy_91, 1, 10, 11);  slice_scatter_default_82 = copy_91 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_1365: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_83, 1, 10, 11)
        copy_92: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1365, sigmoid_10);  slice_1365 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_92: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_83, copy_92, 1, 10, 11);  slice_scatter_default_83 = copy_92 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_1379: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_84, 1, 10, 11)
        copy_93: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1379, clamp_min_50);  slice_1379 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_93: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_84, copy_93, 1, 10, 11);  slice_scatter_default_84 = copy_93 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1393: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_85, 1, 10, 11)
        copy_94: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1393, exp_21);  slice_1393 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_94: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_85, copy_94, 1, 10, 11);  slice_scatter_default_85 = copy_94 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1407: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_86, 1, 10, 11)
        copy_95: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1407, clamp_min_54);  slice_1407 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_95: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_86, copy_95, 1, 10, 11);  slice_scatter_default_86 = copy_95 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1421: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_87, 1, 10, 11)
        copy_96: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1421, add_81);  slice_1421 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_96: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_87, copy_96, 1, 10, 11);  slice_scatter_default_87 = copy_96 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1435: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_88, 1, 10, 11)
        copy_97: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1435, clamp_min_51);  slice_1435 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_97: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_88, copy_97, 1, 10, 11);  slice_scatter_default_88 = copy_97 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1449: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_89, 1, 10, 11)
        copy_98: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1449, add_80);  slice_1449 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_98: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_89, copy_98, 1, 10, 11);  slice_scatter_default_89 = copy_98 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_55: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_21, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_1460: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 11, 12)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_1463: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 11, 12)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_1466: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 11, 12)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_22: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_1460, clamp_min_55);  slice_1460 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_154: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_80, 0.95)
        mul_155: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_1463, 0.05);  slice_1463 = None
        add_88: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_154, mul_155);  mul_154 = mul_155 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_156: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_81, 0.95);  add_81 = None
        mul_157: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_22, 0.05)
        add_89: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_156, mul_157);  mul_156 = mul_157 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_44: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_22, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_158: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_51, 0.95);  clamp_min_51 = None
        mul_159: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_44, sub_44)
        mul_160: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_159, 0.05);  mul_159 = None
        add_90: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_158, mul_160);  mul_158 = mul_160 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_56: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_90, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_45: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_89, 1.5)
        mul_161: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_45, 4.0);  sub_45 = None
        sub_46: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_56, 0.1)
        mul_162: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_46, 2.0);  sub_46 = None
        add_91: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_161, mul_162);  mul_161 = mul_162 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_11: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_91);  add_91 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_163: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_11, 0.25)
        add_92: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_163, 0.01);  mul_163 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_93: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_54, add_92);  clamp_min_54 = add_92 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_94: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_93, clamp_min_55)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_57: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_94, 1e-06);  add_94 = None
        div_23: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_93, clamp_min_57);  clamp_min_57 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_164: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_88, slice_1466);  slice_1466 = None
        mul_165: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_164, sub_44);  mul_164 = sub_44 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_166: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_165, 0.02);  mul_165 = None
        add_95: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_10, mul_166);  clamp_max_10 = mul_166 = None
        clamp_min_58: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_95, -8.0)
        clamp_max_11: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_58, 8.0);  clamp_min_58 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_23: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_11)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_47: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_23)
        mul_167: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_47, add_93);  sub_47 = None
        clamp_min_59: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_167, 1e-06);  mul_167 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_1472: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_90, 1, 11, 12)
        copy_99: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1472, div_23);  slice_1472 = div_23 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_99: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_90, copy_99, 1, 11, 12);  slice_scatter_default_90 = copy_99 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_1486: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_91, 1, 11, 12)
        copy_100: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1486, div_22);  slice_1486 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_100: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_91, copy_100, 1, 11, 12);  slice_scatter_default_91 = copy_100 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_1500: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_92, 1, 11, 12)
        copy_101: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1500, sigmoid_11);  slice_1500 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_101: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_92, copy_101, 1, 11, 12);  slice_scatter_default_92 = copy_101 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_1514: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_93, 1, 11, 12)
        copy_102: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1514, clamp_min_55);  slice_1514 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_102: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_93, copy_102, 1, 11, 12);  slice_scatter_default_93 = copy_102 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1528: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_94, 1, 11, 12)
        copy_103: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1528, exp_23);  slice_1528 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_103: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_94, copy_103, 1, 11, 12);  slice_scatter_default_94 = copy_103 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1542: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_95, 1, 11, 12)
        copy_104: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1542, clamp_min_59);  slice_1542 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_104: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_95, copy_104, 1, 11, 12);  slice_scatter_default_95 = copy_104 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1556: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_96, 1, 11, 12)
        copy_105: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1556, add_89);  slice_1556 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_105: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_96, copy_105, 1, 11, 12);  slice_scatter_default_96 = copy_105 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1570: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_97, 1, 11, 12)
        copy_106: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1570, clamp_min_56);  slice_1570 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_106: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_97, copy_106, 1, 11, 12);  slice_scatter_default_97 = copy_106 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1584: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_98, 1, 11, 12)
        copy_107: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1584, add_88);  slice_1584 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_107: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_98, copy_107, 1, 11, 12);  slice_scatter_default_98 = copy_107 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_60: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_23, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_1595: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 12, 13)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_1598: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 12, 13)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_1601: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 12, 13)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_24: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_1595, clamp_min_60);  slice_1595 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_168: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_88, 0.95)
        mul_169: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_1598, 0.05);  slice_1598 = None
        add_96: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_168, mul_169);  mul_168 = mul_169 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_170: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_89, 0.95);  add_89 = None
        mul_171: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_24, 0.05)
        add_97: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_170, mul_171);  mul_170 = mul_171 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_48: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_24, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_172: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_56, 0.95);  clamp_min_56 = None
        mul_173: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_48, sub_48)
        mul_174: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_173, 0.05);  mul_173 = None
        add_98: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_172, mul_174);  mul_172 = mul_174 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_61: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_98, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_49: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_97, 1.5)
        mul_175: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_49, 4.0);  sub_49 = None
        sub_50: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_61, 0.1)
        mul_176: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_50, 2.0);  sub_50 = None
        add_99: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_175, mul_176);  mul_175 = mul_176 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_12: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_99);  add_99 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_177: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_12, 0.25)
        add_100: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_177, 0.01);  mul_177 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_101: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_59, add_100);  clamp_min_59 = add_100 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_102: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_101, clamp_min_60)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_62: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_102, 1e-06);  add_102 = None
        div_25: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_101, clamp_min_62);  clamp_min_62 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_178: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_96, slice_1601);  slice_1601 = None
        mul_179: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_178, sub_48);  mul_178 = sub_48 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_180: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_179, 0.02);  mul_179 = None
        add_103: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_11, mul_180);  clamp_max_11 = mul_180 = None
        clamp_min_63: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_103, -8.0)
        clamp_max_12: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_63, 8.0);  clamp_min_63 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_25: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_12)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_51: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_25)
        mul_181: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_51, add_101);  sub_51 = None
        clamp_min_64: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_181, 1e-06);  mul_181 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_1607: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_99, 1, 12, 13)
        copy_108: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1607, div_25);  slice_1607 = div_25 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_108: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_99, copy_108, 1, 12, 13);  slice_scatter_default_99 = copy_108 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_1621: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_100, 1, 12, 13)
        copy_109: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1621, div_24);  slice_1621 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_109: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_100, copy_109, 1, 12, 13);  slice_scatter_default_100 = copy_109 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_1635: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_101, 1, 12, 13)
        copy_110: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1635, sigmoid_12);  slice_1635 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_110: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_101, copy_110, 1, 12, 13);  slice_scatter_default_101 = copy_110 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_1649: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_102, 1, 12, 13)
        copy_111: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1649, clamp_min_60);  slice_1649 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_111: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_102, copy_111, 1, 12, 13);  slice_scatter_default_102 = copy_111 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1663: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_103, 1, 12, 13)
        copy_112: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1663, exp_25);  slice_1663 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_112: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_103, copy_112, 1, 12, 13);  slice_scatter_default_103 = copy_112 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1677: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_104, 1, 12, 13)
        copy_113: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1677, clamp_min_64);  slice_1677 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_113: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_104, copy_113, 1, 12, 13);  slice_scatter_default_104 = copy_113 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1691: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_105, 1, 12, 13)
        copy_114: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1691, add_97);  slice_1691 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_114: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_105, copy_114, 1, 12, 13);  slice_scatter_default_105 = copy_114 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1705: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_106, 1, 12, 13)
        copy_115: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1705, clamp_min_61);  slice_1705 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_115: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_106, copy_115, 1, 12, 13);  slice_scatter_default_106 = copy_115 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1719: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_107, 1, 12, 13)
        copy_116: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1719, add_96);  slice_1719 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_116: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_107, copy_116, 1, 12, 13);  slice_scatter_default_107 = copy_116 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_65: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_25, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_1730: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 13, 14)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_1733: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 13, 14)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_1736: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 13, 14)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_26: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_1730, clamp_min_65);  slice_1730 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_182: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_96, 0.95)
        mul_183: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_1733, 0.05);  slice_1733 = None
        add_104: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_182, mul_183);  mul_182 = mul_183 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_184: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_97, 0.95);  add_97 = None
        mul_185: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_26, 0.05)
        add_105: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_184, mul_185);  mul_184 = mul_185 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_52: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_26, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_186: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_61, 0.95);  clamp_min_61 = None
        mul_187: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_52, sub_52)
        mul_188: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_187, 0.05);  mul_187 = None
        add_106: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_186, mul_188);  mul_186 = mul_188 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_66: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_106, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_53: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_105, 1.5)
        mul_189: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_53, 4.0);  sub_53 = None
        sub_54: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_66, 0.1)
        mul_190: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_54, 2.0);  sub_54 = None
        add_107: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_189, mul_190);  mul_189 = mul_190 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_13: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_107);  add_107 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_191: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_13, 0.25)
        add_108: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_191, 0.01);  mul_191 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_109: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_64, add_108);  clamp_min_64 = add_108 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_110: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_109, clamp_min_65)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_67: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_110, 1e-06);  add_110 = None
        div_27: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_109, clamp_min_67);  clamp_min_67 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_192: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_104, slice_1736);  slice_1736 = None
        mul_193: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_192, sub_52);  mul_192 = sub_52 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_194: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_193, 0.02);  mul_193 = None
        add_111: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_12, mul_194);  clamp_max_12 = mul_194 = None
        clamp_min_68: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_111, -8.0)
        clamp_max_13: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_68, 8.0);  clamp_min_68 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_27: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_13)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_55: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_27)
        mul_195: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_55, add_109);  sub_55 = None
        clamp_min_69: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_195, 1e-06);  mul_195 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_1742: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_108, 1, 13, 14)
        copy_117: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1742, div_27);  slice_1742 = div_27 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_117: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_108, copy_117, 1, 13, 14);  slice_scatter_default_108 = copy_117 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_1756: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_109, 1, 13, 14)
        copy_118: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1756, div_26);  slice_1756 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_118: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_109, copy_118, 1, 13, 14);  slice_scatter_default_109 = copy_118 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_1770: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_110, 1, 13, 14)
        copy_119: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1770, sigmoid_13);  slice_1770 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_119: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_110, copy_119, 1, 13, 14);  slice_scatter_default_110 = copy_119 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_1784: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_111, 1, 13, 14)
        copy_120: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1784, clamp_min_65);  slice_1784 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_120: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_111, copy_120, 1, 13, 14);  slice_scatter_default_111 = copy_120 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1798: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_112, 1, 13, 14)
        copy_121: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1798, exp_27);  slice_1798 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_121: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_112, copy_121, 1, 13, 14);  slice_scatter_default_112 = copy_121 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1812: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_113, 1, 13, 14)
        copy_122: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1812, clamp_min_69);  slice_1812 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_122: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_113, copy_122, 1, 13, 14);  slice_scatter_default_113 = copy_122 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1826: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_114, 1, 13, 14)
        copy_123: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1826, add_105);  slice_1826 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_123: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_114, copy_123, 1, 13, 14);  slice_scatter_default_114 = copy_123 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1840: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_115, 1, 13, 14)
        copy_124: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1840, clamp_min_66);  slice_1840 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_124: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_115, copy_124, 1, 13, 14);  slice_scatter_default_115 = copy_124 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1854: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_116, 1, 13, 14)
        copy_125: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1854, add_104);  slice_1854 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_125: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_116, copy_125, 1, 13, 14);  slice_scatter_default_116 = copy_125 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_70: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_27, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_1865: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 14, 15)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_1868: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 14, 15)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_1871: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 14, 15)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_28: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_1865, clamp_min_70);  slice_1865 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_196: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_104, 0.95)
        mul_197: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_1868, 0.05);  slice_1868 = None
        add_112: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_196, mul_197);  mul_196 = mul_197 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_198: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_105, 0.95);  add_105 = None
        mul_199: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_28, 0.05)
        add_113: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_198, mul_199);  mul_198 = mul_199 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_56: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_28, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_200: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_66, 0.95);  clamp_min_66 = None
        mul_201: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_56, sub_56)
        mul_202: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_201, 0.05);  mul_201 = None
        add_114: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_200, mul_202);  mul_200 = mul_202 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_71: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_114, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_57: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_113, 1.5)
        mul_203: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_57, 4.0);  sub_57 = None
        sub_58: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_71, 0.1)
        mul_204: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_58, 2.0);  sub_58 = None
        add_115: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_203, mul_204);  mul_203 = mul_204 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_14: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_115);  add_115 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_205: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_14, 0.25)
        add_116: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_205, 0.01);  mul_205 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_117: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_69, add_116);  clamp_min_69 = add_116 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_118: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_117, clamp_min_70)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_72: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_118, 1e-06);  add_118 = None
        div_29: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_117, clamp_min_72);  clamp_min_72 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_206: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_112, slice_1871);  slice_1871 = None
        mul_207: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_206, sub_56);  mul_206 = sub_56 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_208: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_207, 0.02);  mul_207 = None
        add_119: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_13, mul_208);  clamp_max_13 = mul_208 = None
        clamp_min_73: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_119, -8.0)
        clamp_max_14: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_73, 8.0);  clamp_min_73 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_29: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_14)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_59: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_29)
        mul_209: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_59, add_117);  sub_59 = None
        clamp_min_74: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_209, 1e-06);  mul_209 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_1877: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_117, 1, 14, 15)
        copy_126: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1877, div_29);  slice_1877 = div_29 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_126: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_117, copy_126, 1, 14, 15);  slice_scatter_default_117 = copy_126 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_1891: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_118, 1, 14, 15)
        copy_127: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1891, div_28);  slice_1891 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_127: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_118, copy_127, 1, 14, 15);  slice_scatter_default_118 = copy_127 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_1905: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_119, 1, 14, 15)
        copy_128: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1905, sigmoid_14);  slice_1905 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_128: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_119, copy_128, 1, 14, 15);  slice_scatter_default_119 = copy_128 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_1919: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_120, 1, 14, 15)
        copy_129: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1919, clamp_min_70);  slice_1919 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_129: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_120, copy_129, 1, 14, 15);  slice_scatter_default_120 = copy_129 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1933: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_121, 1, 14, 15)
        copy_130: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1933, exp_29);  slice_1933 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_130: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_121, copy_130, 1, 14, 15);  slice_scatter_default_121 = copy_130 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1947: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_122, 1, 14, 15)
        copy_131: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1947, clamp_min_74);  slice_1947 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_131: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_122, copy_131, 1, 14, 15);  slice_scatter_default_122 = copy_131 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1961: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_123, 1, 14, 15)
        copy_132: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1961, add_113);  slice_1961 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_132: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_123, copy_132, 1, 14, 15);  slice_scatter_default_123 = copy_132 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1975: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_124, 1, 14, 15)
        copy_133: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1975, clamp_min_71);  slice_1975 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_133: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_124, copy_133, 1, 14, 15);  slice_scatter_default_124 = copy_133 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1989: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_125, 1, 14, 15)
        copy_134: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1989, add_112);  slice_1989 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_134: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_125, copy_134, 1, 14, 15);  slice_scatter_default_125 = copy_134 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_75: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_29, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2000: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 15, 16)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2003: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 15, 16)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2006: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 15, 16)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_30: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2000, clamp_min_75);  slice_2000 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_210: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_112, 0.95)
        mul_211: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2003, 0.05);  slice_2003 = None
        add_120: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_210, mul_211);  mul_210 = mul_211 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_212: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_113, 0.95);  add_113 = None
        mul_213: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_30, 0.05)
        add_121: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_212, mul_213);  mul_212 = mul_213 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_60: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_30, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_214: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_71, 0.95);  clamp_min_71 = None
        mul_215: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_60, sub_60)
        mul_216: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_215, 0.05);  mul_215 = None
        add_122: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_214, mul_216);  mul_214 = mul_216 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_76: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_122, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_61: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_121, 1.5)
        mul_217: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_61, 4.0);  sub_61 = None
        sub_62: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_76, 0.1)
        mul_218: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_62, 2.0);  sub_62 = None
        add_123: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_217, mul_218);  mul_217 = mul_218 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_15: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_123);  add_123 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_219: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_15, 0.25)
        add_124: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_219, 0.01);  mul_219 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_125: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_74, add_124);  clamp_min_74 = add_124 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_126: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_125, clamp_min_75)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_77: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_126, 1e-06);  add_126 = None
        div_31: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_125, clamp_min_77);  clamp_min_77 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_220: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_120, slice_2006);  slice_2006 = None
        mul_221: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_220, sub_60);  mul_220 = sub_60 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_222: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_221, 0.02);  mul_221 = None
        add_127: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_14, mul_222);  clamp_max_14 = mul_222 = None
        clamp_min_78: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_127, -8.0)
        clamp_max_15: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_78, 8.0);  clamp_min_78 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_31: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_15)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_63: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_31)
        mul_223: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_63, add_125);  sub_63 = None
        clamp_min_79: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_223, 1e-06);  mul_223 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2012: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_126, 1, 15, 16)
        copy_135: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2012, div_31);  slice_2012 = div_31 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_135: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_126, copy_135, 1, 15, 16);  slice_scatter_default_126 = copy_135 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2026: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_127, 1, 15, 16)
        copy_136: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2026, div_30);  slice_2026 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_136: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_127, copy_136, 1, 15, 16);  slice_scatter_default_127 = copy_136 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2040: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_128, 1, 15, 16)
        copy_137: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2040, sigmoid_15);  slice_2040 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_137: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_128, copy_137, 1, 15, 16);  slice_scatter_default_128 = copy_137 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2054: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_129, 1, 15, 16)
        copy_138: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2054, clamp_min_75);  slice_2054 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_138: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_129, copy_138, 1, 15, 16);  slice_scatter_default_129 = copy_138 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_2068: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_130, 1, 15, 16)
        copy_139: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2068, exp_31);  slice_2068 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_139: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_130, copy_139, 1, 15, 16);  slice_scatter_default_130 = copy_139 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_2082: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_131, 1, 15, 16)
        copy_140: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2082, clamp_min_79);  slice_2082 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_140: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_131, copy_140, 1, 15, 16);  slice_scatter_default_131 = copy_140 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_2096: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_132, 1, 15, 16)
        copy_141: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2096, add_121);  slice_2096 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_141: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_132, copy_141, 1, 15, 16);  slice_scatter_default_132 = copy_141 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2110: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_133, 1, 15, 16)
        copy_142: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2110, clamp_min_76);  slice_2110 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_142: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_133, copy_142, 1, 15, 16);  slice_scatter_default_133 = copy_142 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2124: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_134, 1, 15, 16)
        copy_143: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2124, add_120);  slice_2124 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_143: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_134, copy_143, 1, 15, 16);  slice_scatter_default_134 = copy_143 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_80: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_31, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2135: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 16, 17)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2138: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 16, 17)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2141: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 16, 17)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_32: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2135, clamp_min_80);  slice_2135 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_224: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_120, 0.95)
        mul_225: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2138, 0.05);  slice_2138 = None
        add_128: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_224, mul_225);  mul_224 = mul_225 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_226: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_121, 0.95);  add_121 = None
        mul_227: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_32, 0.05)
        add_129: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_226, mul_227);  mul_226 = mul_227 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_64: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_32, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_228: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_76, 0.95);  clamp_min_76 = None
        mul_229: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_64, sub_64)
        mul_230: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_229, 0.05);  mul_229 = None
        add_130: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_228, mul_230);  mul_228 = mul_230 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_81: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_130, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_65: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_129, 1.5)
        mul_231: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_65, 4.0);  sub_65 = None
        sub_66: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_81, 0.1)
        mul_232: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_66, 2.0);  sub_66 = None
        add_131: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_231, mul_232);  mul_231 = mul_232 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_16: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_131);  add_131 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_233: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_16, 0.25)
        add_132: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_233, 0.01);  mul_233 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_133: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_79, add_132);  clamp_min_79 = add_132 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_134: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_133, clamp_min_80)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_82: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_134, 1e-06);  add_134 = None
        div_33: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_133, clamp_min_82);  clamp_min_82 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_234: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_128, slice_2141);  slice_2141 = None
        mul_235: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_234, sub_64);  mul_234 = sub_64 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_236: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_235, 0.02);  mul_235 = None
        add_135: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_15, mul_236);  clamp_max_15 = mul_236 = None
        clamp_min_83: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_135, -8.0)
        clamp_max_16: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_83, 8.0);  clamp_min_83 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_33: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_16)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_67: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_33)
        mul_237: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_67, add_133);  sub_67 = None
        clamp_min_84: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_237, 1e-06);  mul_237 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2147: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_135, 1, 16, 17)
        copy_144: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2147, div_33);  slice_2147 = div_33 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_144: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_135, copy_144, 1, 16, 17);  slice_scatter_default_135 = copy_144 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2161: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_136, 1, 16, 17)
        copy_145: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2161, div_32);  slice_2161 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_145: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_136, copy_145, 1, 16, 17);  slice_scatter_default_136 = copy_145 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2175: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_137, 1, 16, 17)
        copy_146: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2175, sigmoid_16);  slice_2175 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_146: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_137, copy_146, 1, 16, 17);  slice_scatter_default_137 = copy_146 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2189: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_138, 1, 16, 17)
        copy_147: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2189, clamp_min_80);  slice_2189 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_147: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_138, copy_147, 1, 16, 17);  slice_scatter_default_138 = copy_147 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_2203: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_139, 1, 16, 17)
        copy_148: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2203, exp_33);  slice_2203 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_148: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_139, copy_148, 1, 16, 17);  slice_scatter_default_139 = copy_148 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_2217: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_140, 1, 16, 17)
        copy_149: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2217, clamp_min_84);  slice_2217 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_149: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_140, copy_149, 1, 16, 17);  slice_scatter_default_140 = copy_149 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_2231: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_141, 1, 16, 17)
        copy_150: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2231, add_129);  slice_2231 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_150: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_141, copy_150, 1, 16, 17);  slice_scatter_default_141 = copy_150 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2245: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_142, 1, 16, 17)
        copy_151: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2245, clamp_min_81);  slice_2245 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_151: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_142, copy_151, 1, 16, 17);  slice_scatter_default_142 = copy_151 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2259: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_143, 1, 16, 17)
        copy_152: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2259, add_128);  slice_2259 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_152: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_143, copy_152, 1, 16, 17);  slice_scatter_default_143 = copy_152 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_85: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_33, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2270: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 17, 18)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2273: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 17, 18)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2276: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 17, 18)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_34: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2270, clamp_min_85);  slice_2270 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_238: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_128, 0.95)
        mul_239: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2273, 0.05);  slice_2273 = None
        add_136: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_238, mul_239);  mul_238 = mul_239 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_240: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_129, 0.95);  add_129 = None
        mul_241: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_34, 0.05)
        add_137: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_240, mul_241);  mul_240 = mul_241 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_68: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_34, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_242: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_81, 0.95);  clamp_min_81 = None
        mul_243: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_68, sub_68)
        mul_244: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_243, 0.05);  mul_243 = None
        add_138: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_242, mul_244);  mul_242 = mul_244 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_86: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_138, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_69: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_137, 1.5)
        mul_245: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_69, 4.0);  sub_69 = None
        sub_70: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_86, 0.1)
        mul_246: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_70, 2.0);  sub_70 = None
        add_139: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_245, mul_246);  mul_245 = mul_246 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_17: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_139);  add_139 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_247: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_17, 0.25)
        add_140: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_247, 0.01);  mul_247 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_141: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_84, add_140);  clamp_min_84 = add_140 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_142: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_141, clamp_min_85)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_87: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_142, 1e-06);  add_142 = None
        div_35: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_141, clamp_min_87);  clamp_min_87 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_248: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_136, slice_2276);  slice_2276 = None
        mul_249: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_248, sub_68);  mul_248 = sub_68 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_250: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_249, 0.02);  mul_249 = None
        add_143: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_16, mul_250);  clamp_max_16 = mul_250 = None
        clamp_min_88: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_143, -8.0)
        clamp_max_17: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_88, 8.0);  clamp_min_88 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_35: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_17)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_71: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_35)
        mul_251: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_71, add_141);  sub_71 = None
        clamp_min_89: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_251, 1e-06);  mul_251 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2282: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_144, 1, 17, 18)
        copy_153: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2282, div_35);  slice_2282 = div_35 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_153: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_144, copy_153, 1, 17, 18);  slice_scatter_default_144 = copy_153 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2296: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_145, 1, 17, 18)
        copy_154: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2296, div_34);  slice_2296 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_154: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_145, copy_154, 1, 17, 18);  slice_scatter_default_145 = copy_154 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2310: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_146, 1, 17, 18)
        copy_155: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2310, sigmoid_17);  slice_2310 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_155: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_146, copy_155, 1, 17, 18);  slice_scatter_default_146 = copy_155 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2324: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_147, 1, 17, 18)
        copy_156: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2324, clamp_min_85);  slice_2324 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_156: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_147, copy_156, 1, 17, 18);  slice_scatter_default_147 = copy_156 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_2338: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_148, 1, 17, 18)
        copy_157: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2338, exp_35);  slice_2338 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_157: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_148, copy_157, 1, 17, 18);  slice_scatter_default_148 = copy_157 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_2352: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_149, 1, 17, 18)
        copy_158: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2352, clamp_min_89);  slice_2352 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_158: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_149, copy_158, 1, 17, 18);  slice_scatter_default_149 = copy_158 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_2366: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_150, 1, 17, 18)
        copy_159: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2366, add_137);  slice_2366 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_159: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_150, copy_159, 1, 17, 18);  slice_scatter_default_150 = copy_159 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2380: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_151, 1, 17, 18)
        copy_160: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2380, clamp_min_86);  slice_2380 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_160: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_151, copy_160, 1, 17, 18);  slice_scatter_default_151 = copy_160 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2394: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_152, 1, 17, 18)
        copy_161: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2394, add_136);  slice_2394 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_161: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_152, copy_161, 1, 17, 18);  slice_scatter_default_152 = copy_161 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_90: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_35, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2405: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 18, 19)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2408: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 18, 19)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2411: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 18, 19)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_36: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2405, clamp_min_90);  slice_2405 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_252: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_136, 0.95)
        mul_253: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2408, 0.05);  slice_2408 = None
        add_144: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_252, mul_253);  mul_252 = mul_253 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_254: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_137, 0.95);  add_137 = None
        mul_255: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_36, 0.05)
        add_145: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_254, mul_255);  mul_254 = mul_255 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_72: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_36, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_256: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_86, 0.95);  clamp_min_86 = None
        mul_257: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_72, sub_72)
        mul_258: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_257, 0.05);  mul_257 = None
        add_146: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_256, mul_258);  mul_256 = mul_258 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_91: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_146, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_73: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_145, 1.5)
        mul_259: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_73, 4.0);  sub_73 = None
        sub_74: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_91, 0.1)
        mul_260: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_74, 2.0);  sub_74 = None
        add_147: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_259, mul_260);  mul_259 = mul_260 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_18: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_147);  add_147 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_261: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_18, 0.25)
        add_148: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_261, 0.01);  mul_261 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_149: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_89, add_148);  clamp_min_89 = add_148 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_150: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_149, clamp_min_90)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_92: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_150, 1e-06);  add_150 = None
        div_37: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_149, clamp_min_92);  clamp_min_92 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_262: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_144, slice_2411);  slice_2411 = None
        mul_263: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_262, sub_72);  mul_262 = sub_72 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_264: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_263, 0.02);  mul_263 = None
        add_151: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_17, mul_264);  clamp_max_17 = mul_264 = None
        clamp_min_93: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_151, -8.0)
        clamp_max_18: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_93, 8.0);  clamp_min_93 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_37: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_18)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_75: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_37)
        mul_265: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_75, add_149);  sub_75 = None
        clamp_min_94: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_265, 1e-06);  mul_265 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2417: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_153, 1, 18, 19)
        copy_162: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2417, div_37);  slice_2417 = div_37 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_162: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_153, copy_162, 1, 18, 19);  slice_scatter_default_153 = copy_162 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2431: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_154, 1, 18, 19)
        copy_163: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2431, div_36);  slice_2431 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_163: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_154, copy_163, 1, 18, 19);  slice_scatter_default_154 = copy_163 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2445: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_155, 1, 18, 19)
        copy_164: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2445, sigmoid_18);  slice_2445 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_164: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_155, copy_164, 1, 18, 19);  slice_scatter_default_155 = copy_164 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2459: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_156, 1, 18, 19)
        copy_165: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2459, clamp_min_90);  slice_2459 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_165: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_156, copy_165, 1, 18, 19);  slice_scatter_default_156 = copy_165 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_2473: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_157, 1, 18, 19)
        copy_166: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2473, exp_37);  slice_2473 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_166: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_157, copy_166, 1, 18, 19);  slice_scatter_default_157 = copy_166 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_2487: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_158, 1, 18, 19)
        copy_167: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2487, clamp_min_94);  slice_2487 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_167: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_158, copy_167, 1, 18, 19);  slice_scatter_default_158 = copy_167 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_2501: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_159, 1, 18, 19)
        copy_168: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2501, add_145);  slice_2501 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_168: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_159, copy_168, 1, 18, 19);  slice_scatter_default_159 = copy_168 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2515: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_160, 1, 18, 19)
        copy_169: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2515, clamp_min_91);  slice_2515 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_169: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_160, copy_169, 1, 18, 19);  slice_scatter_default_160 = copy_169 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2529: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_161, 1, 18, 19)
        copy_170: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2529, add_144);  slice_2529 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_170: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_161, copy_170, 1, 18, 19);  slice_scatter_default_161 = copy_170 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_95: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_37, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2540: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 19, 20)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2543: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 19, 20)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2546: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 19, 20)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_38: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2540, clamp_min_95);  slice_2540 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_266: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_144, 0.95)
        mul_267: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2543, 0.05);  slice_2543 = None
        add_152: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_266, mul_267);  mul_266 = mul_267 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_268: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_145, 0.95);  add_145 = None
        mul_269: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_38, 0.05)
        add_153: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_268, mul_269);  mul_268 = mul_269 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_76: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_38, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_270: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_91, 0.95);  clamp_min_91 = None
        mul_271: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_76, sub_76)
        mul_272: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_271, 0.05);  mul_271 = None
        add_154: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_270, mul_272);  mul_270 = mul_272 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_96: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_154, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_77: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_153, 1.5)
        mul_273: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_77, 4.0);  sub_77 = None
        sub_78: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_96, 0.1)
        mul_274: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_78, 2.0);  sub_78 = None
        add_155: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_273, mul_274);  mul_273 = mul_274 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_19: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_155);  add_155 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_275: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_19, 0.25)
        add_156: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_275, 0.01);  mul_275 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_157: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_94, add_156);  clamp_min_94 = add_156 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_158: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_157, clamp_min_95)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_97: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_158, 1e-06);  add_158 = None
        div_39: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_157, clamp_min_97);  clamp_min_97 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_276: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_152, slice_2546);  slice_2546 = None
        mul_277: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_276, sub_76);  mul_276 = sub_76 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_278: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_277, 0.02);  mul_277 = None
        add_159: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_18, mul_278);  clamp_max_18 = mul_278 = None
        clamp_min_98: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_159, -8.0)
        clamp_max_19: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_98, 8.0);  clamp_min_98 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_39: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_19)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_79: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_39)
        mul_279: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_79, add_157);  sub_79 = None
        clamp_min_99: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_279, 1e-06);  mul_279 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2552: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_162, 1, 19, 20)
        copy_171: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2552, div_39);  slice_2552 = div_39 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_171: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_162, copy_171, 1, 19, 20);  slice_scatter_default_162 = copy_171 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2566: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_163, 1, 19, 20)
        copy_172: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2566, div_38);  slice_2566 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_172: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_163, copy_172, 1, 19, 20);  slice_scatter_default_163 = copy_172 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2580: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_164, 1, 19, 20)
        copy_173: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2580, sigmoid_19);  slice_2580 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_173: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_164, copy_173, 1, 19, 20);  slice_scatter_default_164 = copy_173 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2594: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_165, 1, 19, 20)
        copy_174: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2594, clamp_min_95);  slice_2594 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_174: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_165, copy_174, 1, 19, 20);  slice_scatter_default_165 = copy_174 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_2608: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_166, 1, 19, 20)
        copy_175: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2608, exp_39);  slice_2608 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_175: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_166, copy_175, 1, 19, 20);  slice_scatter_default_166 = copy_175 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_2622: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_167, 1, 19, 20)
        copy_176: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2622, clamp_min_99);  slice_2622 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_176: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_167, copy_176, 1, 19, 20);  slice_scatter_default_167 = copy_176 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_2636: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_168, 1, 19, 20)
        copy_177: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2636, add_153);  slice_2636 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_177: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_168, copy_177, 1, 19, 20);  slice_scatter_default_168 = copy_177 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2650: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_169, 1, 19, 20)
        copy_178: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2650, clamp_min_96);  slice_2650 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_178: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_169, copy_178, 1, 19, 20);  slice_scatter_default_169 = copy_178 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2664: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_170, 1, 19, 20)
        copy_179: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2664, add_152);  slice_2664 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_179: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_170, copy_179, 1, 19, 20);  slice_scatter_default_170 = copy_179 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_100: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_39, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2675: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 20, 21)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2678: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 20, 21)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2681: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 20, 21)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_40: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2675, clamp_min_100);  slice_2675 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_280: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_152, 0.95)
        mul_281: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2678, 0.05);  slice_2678 = None
        add_160: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_280, mul_281);  mul_280 = mul_281 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_282: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_153, 0.95);  add_153 = None
        mul_283: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_40, 0.05)
        add_161: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_282, mul_283);  mul_282 = mul_283 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_80: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_40, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_284: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_96, 0.95);  clamp_min_96 = None
        mul_285: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_80, sub_80)
        mul_286: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_285, 0.05);  mul_285 = None
        add_162: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_284, mul_286);  mul_284 = mul_286 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_101: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_162, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_81: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_161, 1.5)
        mul_287: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_81, 4.0);  sub_81 = None
        sub_82: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_101, 0.1)
        mul_288: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_82, 2.0);  sub_82 = None
        add_163: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_287, mul_288);  mul_287 = mul_288 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_20: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_163);  add_163 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_289: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_20, 0.25)
        add_164: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_289, 0.01);  mul_289 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_165: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_99, add_164);  clamp_min_99 = add_164 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_166: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_165, clamp_min_100)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_102: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_166, 1e-06);  add_166 = None
        div_41: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_165, clamp_min_102);  clamp_min_102 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_290: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_160, slice_2681);  slice_2681 = None
        mul_291: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_290, sub_80);  mul_290 = sub_80 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_292: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_291, 0.02);  mul_291 = None
        add_167: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_19, mul_292);  clamp_max_19 = mul_292 = None
        clamp_min_103: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_167, -8.0)
        clamp_max_20: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_103, 8.0);  clamp_min_103 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_41: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_20)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_83: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_41)
        mul_293: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_83, add_165);  sub_83 = None
        clamp_min_104: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_293, 1e-06);  mul_293 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2687: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_171, 1, 20, 21)
        copy_180: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2687, div_41);  slice_2687 = div_41 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_180: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_171, copy_180, 1, 20, 21);  slice_scatter_default_171 = copy_180 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2701: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_172, 1, 20, 21)
        copy_181: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2701, div_40);  slice_2701 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_181: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_172, copy_181, 1, 20, 21);  slice_scatter_default_172 = copy_181 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2715: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_173, 1, 20, 21)
        copy_182: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2715, sigmoid_20);  slice_2715 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_182: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_173, copy_182, 1, 20, 21);  slice_scatter_default_173 = copy_182 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2729: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_174, 1, 20, 21)
        copy_183: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2729, clamp_min_100);  slice_2729 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_183: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_174, copy_183, 1, 20, 21);  slice_scatter_default_174 = copy_183 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_2743: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_175, 1, 20, 21)
        copy_184: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2743, exp_41);  slice_2743 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_184: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_175, copy_184, 1, 20, 21);  slice_scatter_default_175 = copy_184 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_2757: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_176, 1, 20, 21)
        copy_185: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2757, clamp_min_104);  slice_2757 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_185: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_176, copy_185, 1, 20, 21);  slice_scatter_default_176 = copy_185 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_2771: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_177, 1, 20, 21)
        copy_186: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2771, add_161);  slice_2771 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_186: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_177, copy_186, 1, 20, 21);  slice_scatter_default_177 = copy_186 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2785: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_178, 1, 20, 21)
        copy_187: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2785, clamp_min_101);  slice_2785 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_187: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_178, copy_187, 1, 20, 21);  slice_scatter_default_178 = copy_187 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2799: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_179, 1, 20, 21)
        copy_188: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2799, add_160);  slice_2799 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_188: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_179, copy_188, 1, 20, 21);  slice_scatter_default_179 = copy_188 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_105: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_41, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2810: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 21, 22)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2813: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 21, 22)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2816: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 21, 22)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_42: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2810, clamp_min_105);  slice_2810 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_294: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_160, 0.95)
        mul_295: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2813, 0.05);  slice_2813 = None
        add_168: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_294, mul_295);  mul_294 = mul_295 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_296: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_161, 0.95);  add_161 = None
        mul_297: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_42, 0.05)
        add_169: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_296, mul_297);  mul_296 = mul_297 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_84: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_42, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_298: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_101, 0.95);  clamp_min_101 = None
        mul_299: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_84, sub_84)
        mul_300: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_299, 0.05);  mul_299 = None
        add_170: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_298, mul_300);  mul_298 = mul_300 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_106: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_170, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_85: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_169, 1.5)
        mul_301: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_85, 4.0);  sub_85 = None
        sub_86: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_106, 0.1)
        mul_302: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_86, 2.0);  sub_86 = None
        add_171: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_301, mul_302);  mul_301 = mul_302 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_21: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_171);  add_171 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_303: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_21, 0.25)
        add_172: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_303, 0.01);  mul_303 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_173: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_104, add_172);  clamp_min_104 = add_172 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_174: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_173, clamp_min_105)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_107: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_174, 1e-06);  add_174 = None
        div_43: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_173, clamp_min_107);  clamp_min_107 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_304: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_168, slice_2816);  slice_2816 = None
        mul_305: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_304, sub_84);  mul_304 = sub_84 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_306: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_305, 0.02);  mul_305 = None
        add_175: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_20, mul_306);  clamp_max_20 = mul_306 = None
        clamp_min_108: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_175, -8.0)
        clamp_max_21: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_108, 8.0);  clamp_min_108 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_43: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_21)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_87: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_43)
        mul_307: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_87, add_173);  sub_87 = None
        clamp_min_109: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_307, 1e-06);  mul_307 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2822: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_180, 1, 21, 22)
        copy_189: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2822, div_43);  slice_2822 = div_43 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_189: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_180, copy_189, 1, 21, 22);  slice_scatter_default_180 = copy_189 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2836: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_181, 1, 21, 22)
        copy_190: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2836, div_42);  slice_2836 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_190: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_181, copy_190, 1, 21, 22);  slice_scatter_default_181 = copy_190 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2850: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_182, 1, 21, 22)
        copy_191: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2850, sigmoid_21);  slice_2850 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_191: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_182, copy_191, 1, 21, 22);  slice_scatter_default_182 = copy_191 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2864: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_183, 1, 21, 22)
        copy_192: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2864, clamp_min_105);  slice_2864 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_192: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_183, copy_192, 1, 21, 22);  slice_scatter_default_183 = copy_192 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_2878: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_184, 1, 21, 22)
        copy_193: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2878, exp_43);  slice_2878 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_193: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_184, copy_193, 1, 21, 22);  slice_scatter_default_184 = copy_193 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_2892: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_185, 1, 21, 22)
        copy_194: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2892, clamp_min_109);  slice_2892 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_194: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_185, copy_194, 1, 21, 22);  slice_scatter_default_185 = copy_194 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_2906: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_186, 1, 21, 22)
        copy_195: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2906, add_169);  slice_2906 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_195: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_186, copy_195, 1, 21, 22);  slice_scatter_default_186 = copy_195 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2920: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_187, 1, 21, 22)
        copy_196: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2920, clamp_min_106);  slice_2920 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_196: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_187, copy_196, 1, 21, 22);  slice_scatter_default_187 = copy_196 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2934: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_188, 1, 21, 22)
        copy_197: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2934, add_168);  slice_2934 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_197: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_188, copy_197, 1, 21, 22);  slice_scatter_default_188 = copy_197 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_110: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_43, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2945: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 22, 23)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2948: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 22, 23)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2951: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 22, 23)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_44: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2945, clamp_min_110);  slice_2945 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_308: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_168, 0.95)
        mul_309: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2948, 0.05);  slice_2948 = None
        add_176: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_308, mul_309);  mul_308 = mul_309 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_310: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_169, 0.95);  add_169 = None
        mul_311: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_44, 0.05)
        add_177: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_310, mul_311);  mul_310 = mul_311 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_88: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_44, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_312: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_106, 0.95);  clamp_min_106 = None
        mul_313: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_88, sub_88)
        mul_314: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_313, 0.05);  mul_313 = None
        add_178: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_312, mul_314);  mul_312 = mul_314 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_111: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_178, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_89: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_177, 1.5)
        mul_315: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_89, 4.0);  sub_89 = None
        sub_90: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_111, 0.1)
        mul_316: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_90, 2.0);  sub_90 = None
        add_179: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_315, mul_316);  mul_315 = mul_316 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_22: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_179);  add_179 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_317: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_22, 0.25)
        add_180: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_317, 0.01);  mul_317 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_181: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_109, add_180);  clamp_min_109 = add_180 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_182: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_181, clamp_min_110)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_112: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_182, 1e-06);  add_182 = None
        div_45: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_181, clamp_min_112);  clamp_min_112 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_318: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_176, slice_2951);  slice_2951 = None
        mul_319: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_318, sub_88);  mul_318 = sub_88 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_320: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_319, 0.02);  mul_319 = None
        add_183: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_21, mul_320);  clamp_max_21 = mul_320 = None
        clamp_min_113: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_183, -8.0)
        clamp_max_22: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_113, 8.0);  clamp_min_113 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_45: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_22)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_91: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_45)
        mul_321: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_91, add_181);  sub_91 = None
        clamp_min_114: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_321, 1e-06);  mul_321 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2957: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_189, 1, 22, 23)
        copy_198: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2957, div_45);  slice_2957 = div_45 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_198: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_189, copy_198, 1, 22, 23);  slice_scatter_default_189 = copy_198 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2971: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_190, 1, 22, 23)
        copy_199: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2971, div_44);  slice_2971 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_199: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_190, copy_199, 1, 22, 23);  slice_scatter_default_190 = copy_199 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2985: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_191, 1, 22, 23)
        copy_200: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2985, sigmoid_22);  slice_2985 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_200: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_191, copy_200, 1, 22, 23);  slice_scatter_default_191 = copy_200 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2999: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_192, 1, 22, 23)
        copy_201: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2999, clamp_min_110);  slice_2999 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_201: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_192, copy_201, 1, 22, 23);  slice_scatter_default_192 = copy_201 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3013: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_193, 1, 22, 23)
        copy_202: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3013, exp_45);  slice_3013 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_202: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_193, copy_202, 1, 22, 23);  slice_scatter_default_193 = copy_202 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3027: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_194, 1, 22, 23)
        copy_203: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3027, clamp_min_114);  slice_3027 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_203: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_194, copy_203, 1, 22, 23);  slice_scatter_default_194 = copy_203 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3041: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_195, 1, 22, 23)
        copy_204: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3041, add_177);  slice_3041 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_204: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_195, copy_204, 1, 22, 23);  slice_scatter_default_195 = copy_204 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_3055: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_196, 1, 22, 23)
        copy_205: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3055, clamp_min_111);  slice_3055 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_205: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_196, copy_205, 1, 22, 23);  slice_scatter_default_196 = copy_205 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_3069: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_197, 1, 22, 23)
        copy_206: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3069, add_176);  slice_3069 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_206: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_197, copy_206, 1, 22, 23);  slice_scatter_default_197 = copy_206 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_115: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_45, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_3080: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 23, 24)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3083: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 23, 24)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3086: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 23, 24)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_46: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_3080, clamp_min_115);  slice_3080 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_322: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_176, 0.95)
        mul_323: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3083, 0.05);  slice_3083 = None
        add_184: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_322, mul_323);  mul_322 = mul_323 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_324: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_177, 0.95);  add_177 = None
        mul_325: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_46, 0.05)
        add_185: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_324, mul_325);  mul_324 = mul_325 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_92: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_46, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_326: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_111, 0.95);  clamp_min_111 = None
        mul_327: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_92, sub_92)
        mul_328: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_327, 0.05);  mul_327 = None
        add_186: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_326, mul_328);  mul_326 = mul_328 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_116: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_186, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_93: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_185, 1.5)
        mul_329: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_93, 4.0);  sub_93 = None
        sub_94: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_116, 0.1)
        mul_330: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_94, 2.0);  sub_94 = None
        add_187: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_329, mul_330);  mul_329 = mul_330 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_23: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_187);  add_187 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_331: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_23, 0.25)
        add_188: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_331, 0.01);  mul_331 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_189: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_114, add_188);  clamp_min_114 = add_188 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_190: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_189, clamp_min_115)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_117: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_190, 1e-06);  add_190 = None
        div_47: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_189, clamp_min_117);  clamp_min_117 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_332: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_184, slice_3086);  slice_3086 = None
        mul_333: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_332, sub_92);  mul_332 = sub_92 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_334: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_333, 0.02);  mul_333 = None
        add_191: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_22, mul_334);  clamp_max_22 = mul_334 = None
        clamp_min_118: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_191, -8.0)
        clamp_max_23: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_118, 8.0);  clamp_min_118 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_47: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_23)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_95: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_47)
        mul_335: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_95, add_189);  sub_95 = None
        clamp_min_119: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_335, 1e-06);  mul_335 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3092: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_198, 1, 23, 24)
        copy_207: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3092, div_47);  slice_3092 = div_47 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_207: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_198, copy_207, 1, 23, 24);  slice_scatter_default_198 = copy_207 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3106: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_199, 1, 23, 24)
        copy_208: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3106, div_46);  slice_3106 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_208: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_199, copy_208, 1, 23, 24);  slice_scatter_default_199 = copy_208 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_3120: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_200, 1, 23, 24)
        copy_209: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3120, sigmoid_23);  slice_3120 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_209: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_200, copy_209, 1, 23, 24);  slice_scatter_default_200 = copy_209 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_3134: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_201, 1, 23, 24)
        copy_210: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3134, clamp_min_115);  slice_3134 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_210: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_201, copy_210, 1, 23, 24);  slice_scatter_default_201 = copy_210 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3148: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_202, 1, 23, 24)
        copy_211: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3148, exp_47);  slice_3148 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_211: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_202, copy_211, 1, 23, 24);  slice_scatter_default_202 = copy_211 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3162: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_203, 1, 23, 24)
        copy_212: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3162, clamp_min_119);  slice_3162 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_212: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_203, copy_212, 1, 23, 24);  slice_scatter_default_203 = copy_212 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3176: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_204, 1, 23, 24)
        copy_213: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3176, add_185);  slice_3176 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_213: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_204, copy_213, 1, 23, 24);  slice_scatter_default_204 = copy_213 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_3190: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_205, 1, 23, 24)
        copy_214: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3190, clamp_min_116);  slice_3190 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_214: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_205, copy_214, 1, 23, 24);  slice_scatter_default_205 = copy_214 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_3204: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_206, 1, 23, 24)
        copy_215: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3204, add_184);  slice_3204 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_215: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_206, copy_215, 1, 23, 24);  slice_scatter_default_206 = copy_215 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_120: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_47, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_3215: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 24, 25)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3218: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 24, 25)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3221: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 24, 25)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_48: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_3215, clamp_min_120);  slice_3215 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_336: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_184, 0.95)
        mul_337: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3218, 0.05);  slice_3218 = None
        add_192: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_336, mul_337);  mul_336 = mul_337 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_338: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_185, 0.95);  add_185 = None
        mul_339: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_48, 0.05)
        add_193: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_338, mul_339);  mul_338 = mul_339 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_96: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_48, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_340: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_116, 0.95);  clamp_min_116 = None
        mul_341: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_96, sub_96)
        mul_342: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_341, 0.05);  mul_341 = None
        add_194: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_340, mul_342);  mul_340 = mul_342 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_121: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_194, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_97: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_193, 1.5)
        mul_343: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_97, 4.0);  sub_97 = None
        sub_98: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_121, 0.1)
        mul_344: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_98, 2.0);  sub_98 = None
        add_195: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_343, mul_344);  mul_343 = mul_344 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_24: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_195);  add_195 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_345: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_24, 0.25)
        add_196: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_345, 0.01);  mul_345 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_197: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_119, add_196);  clamp_min_119 = add_196 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_198: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_197, clamp_min_120)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_122: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_198, 1e-06);  add_198 = None
        div_49: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_197, clamp_min_122);  clamp_min_122 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_346: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_192, slice_3221);  slice_3221 = None
        mul_347: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_346, sub_96);  mul_346 = sub_96 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_348: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_347, 0.02);  mul_347 = None
        add_199: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_23, mul_348);  clamp_max_23 = mul_348 = None
        clamp_min_123: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_199, -8.0)
        clamp_max_24: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_123, 8.0);  clamp_min_123 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_49: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_24)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_99: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_49)
        mul_349: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_99, add_197);  sub_99 = None
        clamp_min_124: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_349, 1e-06);  mul_349 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3227: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_207, 1, 24, 25)
        copy_216: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3227, div_49);  slice_3227 = div_49 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_216: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_207, copy_216, 1, 24, 25);  slice_scatter_default_207 = copy_216 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3241: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_208, 1, 24, 25)
        copy_217: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3241, div_48);  slice_3241 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_217: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_208, copy_217, 1, 24, 25);  slice_scatter_default_208 = copy_217 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_3255: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_209, 1, 24, 25)
        copy_218: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3255, sigmoid_24);  slice_3255 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_218: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_209, copy_218, 1, 24, 25);  slice_scatter_default_209 = copy_218 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_3269: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_210, 1, 24, 25)
        copy_219: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3269, clamp_min_120);  slice_3269 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_219: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_210, copy_219, 1, 24, 25);  slice_scatter_default_210 = copy_219 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3283: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_211, 1, 24, 25)
        copy_220: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3283, exp_49);  slice_3283 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_220: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_211, copy_220, 1, 24, 25);  slice_scatter_default_211 = copy_220 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3297: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_212, 1, 24, 25)
        copy_221: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3297, clamp_min_124);  slice_3297 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_221: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_212, copy_221, 1, 24, 25);  slice_scatter_default_212 = copy_221 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3311: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_213, 1, 24, 25)
        copy_222: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3311, add_193);  slice_3311 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_222: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_213, copy_222, 1, 24, 25);  slice_scatter_default_213 = copy_222 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_3325: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_214, 1, 24, 25)
        copy_223: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3325, clamp_min_121);  slice_3325 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_223: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_214, copy_223, 1, 24, 25);  slice_scatter_default_214 = copy_223 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_3339: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_215, 1, 24, 25)
        copy_224: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3339, add_192);  slice_3339 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_224: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_215, copy_224, 1, 24, 25);  slice_scatter_default_215 = copy_224 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_125: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_49, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_3350: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 25, 26)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3353: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 25, 26)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3356: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 25, 26)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_50: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_3350, clamp_min_125);  slice_3350 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_350: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_192, 0.95)
        mul_351: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3353, 0.05);  slice_3353 = None
        add_200: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_350, mul_351);  mul_350 = mul_351 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_352: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_193, 0.95);  add_193 = None
        mul_353: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_50, 0.05)
        add_201: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_352, mul_353);  mul_352 = mul_353 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_100: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_50, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_354: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_121, 0.95);  clamp_min_121 = None
        mul_355: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_100, sub_100)
        mul_356: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_355, 0.05);  mul_355 = None
        add_202: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_354, mul_356);  mul_354 = mul_356 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_126: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_202, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_101: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_201, 1.5)
        mul_357: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_101, 4.0);  sub_101 = None
        sub_102: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_126, 0.1)
        mul_358: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_102, 2.0);  sub_102 = None
        add_203: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_357, mul_358);  mul_357 = mul_358 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_25: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_203);  add_203 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_359: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_25, 0.25)
        add_204: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_359, 0.01);  mul_359 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_205: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_124, add_204);  clamp_min_124 = add_204 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_206: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_205, clamp_min_125)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_127: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_206, 1e-06);  add_206 = None
        div_51: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_205, clamp_min_127);  clamp_min_127 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_360: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_200, slice_3356);  slice_3356 = None
        mul_361: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_360, sub_100);  mul_360 = sub_100 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_362: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_361, 0.02);  mul_361 = None
        add_207: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_24, mul_362);  clamp_max_24 = mul_362 = None
        clamp_min_128: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_207, -8.0)
        clamp_max_25: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_128, 8.0);  clamp_min_128 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_51: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_25)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_103: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_51)
        mul_363: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_103, add_205);  sub_103 = None
        clamp_min_129: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_363, 1e-06);  mul_363 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3362: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_216, 1, 25, 26)
        copy_225: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3362, div_51);  slice_3362 = div_51 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_225: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_216, copy_225, 1, 25, 26);  slice_scatter_default_216 = copy_225 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3376: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_217, 1, 25, 26)
        copy_226: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3376, div_50);  slice_3376 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_226: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_217, copy_226, 1, 25, 26);  slice_scatter_default_217 = copy_226 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_3390: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_218, 1, 25, 26)
        copy_227: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3390, sigmoid_25);  slice_3390 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_227: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_218, copy_227, 1, 25, 26);  slice_scatter_default_218 = copy_227 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_3404: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_219, 1, 25, 26)
        copy_228: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3404, clamp_min_125);  slice_3404 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_228: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_219, copy_228, 1, 25, 26);  slice_scatter_default_219 = copy_228 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3418: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_220, 1, 25, 26)
        copy_229: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3418, exp_51);  slice_3418 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_229: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_220, copy_229, 1, 25, 26);  slice_scatter_default_220 = copy_229 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3432: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_221, 1, 25, 26)
        copy_230: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3432, clamp_min_129);  slice_3432 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_230: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_221, copy_230, 1, 25, 26);  slice_scatter_default_221 = copy_230 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3446: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_222, 1, 25, 26)
        copy_231: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3446, add_201);  slice_3446 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_231: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_222, copy_231, 1, 25, 26);  slice_scatter_default_222 = copy_231 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_3460: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_223, 1, 25, 26)
        copy_232: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3460, clamp_min_126);  slice_3460 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_232: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_223, copy_232, 1, 25, 26);  slice_scatter_default_223 = copy_232 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_3474: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_224, 1, 25, 26)
        copy_233: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3474, add_200);  slice_3474 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_233: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_224, copy_233, 1, 25, 26);  slice_scatter_default_224 = copy_233 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_130: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_51, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_3485: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 26, 27)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3488: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 26, 27)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3491: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 26, 27)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_52: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_3485, clamp_min_130);  slice_3485 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_364: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_200, 0.95)
        mul_365: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3488, 0.05);  slice_3488 = None
        add_208: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_364, mul_365);  mul_364 = mul_365 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_366: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_201, 0.95);  add_201 = None
        mul_367: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_52, 0.05)
        add_209: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_366, mul_367);  mul_366 = mul_367 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_104: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_52, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_368: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_126, 0.95);  clamp_min_126 = None
        mul_369: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_104, sub_104)
        mul_370: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_369, 0.05);  mul_369 = None
        add_210: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_368, mul_370);  mul_368 = mul_370 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_131: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_210, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_105: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_209, 1.5)
        mul_371: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_105, 4.0);  sub_105 = None
        sub_106: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_131, 0.1)
        mul_372: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_106, 2.0);  sub_106 = None
        add_211: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_371, mul_372);  mul_371 = mul_372 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_26: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_211);  add_211 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_373: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_26, 0.25)
        add_212: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_373, 0.01);  mul_373 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_213: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_129, add_212);  clamp_min_129 = add_212 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_214: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_213, clamp_min_130)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_132: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_214, 1e-06);  add_214 = None
        div_53: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_213, clamp_min_132);  clamp_min_132 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_374: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_208, slice_3491);  slice_3491 = None
        mul_375: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_374, sub_104);  mul_374 = sub_104 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_376: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_375, 0.02);  mul_375 = None
        add_215: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_25, mul_376);  clamp_max_25 = mul_376 = None
        clamp_min_133: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_215, -8.0)
        clamp_max_26: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_133, 8.0);  clamp_min_133 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_53: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_26)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_107: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_53)
        mul_377: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_107, add_213);  sub_107 = None
        clamp_min_134: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_377, 1e-06);  mul_377 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3497: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_225, 1, 26, 27)
        copy_234: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3497, div_53);  slice_3497 = div_53 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_234: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_225, copy_234, 1, 26, 27);  slice_scatter_default_225 = copy_234 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3511: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_226, 1, 26, 27)
        copy_235: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3511, div_52);  slice_3511 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_235: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_226, copy_235, 1, 26, 27);  slice_scatter_default_226 = copy_235 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_3525: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_227, 1, 26, 27)
        copy_236: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3525, sigmoid_26);  slice_3525 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_236: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_227, copy_236, 1, 26, 27);  slice_scatter_default_227 = copy_236 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_3539: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_228, 1, 26, 27)
        copy_237: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3539, clamp_min_130);  slice_3539 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_237: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_228, copy_237, 1, 26, 27);  slice_scatter_default_228 = copy_237 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3553: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_229, 1, 26, 27)
        copy_238: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3553, exp_53);  slice_3553 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_238: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_229, copy_238, 1, 26, 27);  slice_scatter_default_229 = copy_238 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3567: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_230, 1, 26, 27)
        copy_239: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3567, clamp_min_134);  slice_3567 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_239: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_230, copy_239, 1, 26, 27);  slice_scatter_default_230 = copy_239 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3581: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_231, 1, 26, 27)
        copy_240: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3581, add_209);  slice_3581 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_240: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_231, copy_240, 1, 26, 27);  slice_scatter_default_231 = copy_240 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_3595: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_232, 1, 26, 27)
        copy_241: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3595, clamp_min_131);  slice_3595 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_241: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_232, copy_241, 1, 26, 27);  slice_scatter_default_232 = copy_241 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_3609: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_233, 1, 26, 27)
        copy_242: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3609, add_208);  slice_3609 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_242: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_233, copy_242, 1, 26, 27);  slice_scatter_default_233 = copy_242 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_135: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_53, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_3620: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 27, 28)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3623: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 27, 28)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3626: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 27, 28)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_54: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_3620, clamp_min_135);  slice_3620 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_378: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_208, 0.95)
        mul_379: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3623, 0.05);  slice_3623 = None
        add_216: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_378, mul_379);  mul_378 = mul_379 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_380: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_209, 0.95);  add_209 = None
        mul_381: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_54, 0.05)
        add_217: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_380, mul_381);  mul_380 = mul_381 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_108: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_54, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_382: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_131, 0.95);  clamp_min_131 = None
        mul_383: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_108, sub_108)
        mul_384: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_383, 0.05);  mul_383 = None
        add_218: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_382, mul_384);  mul_382 = mul_384 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_136: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_218, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_109: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_217, 1.5)
        mul_385: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_109, 4.0);  sub_109 = None
        sub_110: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_136, 0.1)
        mul_386: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_110, 2.0);  sub_110 = None
        add_219: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_385, mul_386);  mul_385 = mul_386 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_27: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_219);  add_219 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_387: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_27, 0.25)
        add_220: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_387, 0.01);  mul_387 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_221: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_134, add_220);  clamp_min_134 = add_220 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_222: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_221, clamp_min_135)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_137: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_222, 1e-06);  add_222 = None
        div_55: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_221, clamp_min_137);  clamp_min_137 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_388: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_216, slice_3626);  slice_3626 = None
        mul_389: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_388, sub_108);  mul_388 = sub_108 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_390: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_389, 0.02);  mul_389 = None
        add_223: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_26, mul_390);  clamp_max_26 = mul_390 = None
        clamp_min_138: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_223, -8.0)
        clamp_max_27: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_138, 8.0);  clamp_min_138 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_55: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_27)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_111: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_55)
        mul_391: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_111, add_221);  sub_111 = None
        clamp_min_139: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_391, 1e-06);  mul_391 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3632: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_234, 1, 27, 28)
        copy_243: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3632, div_55);  slice_3632 = div_55 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_243: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_234, copy_243, 1, 27, 28);  slice_scatter_default_234 = copy_243 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3646: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_235, 1, 27, 28)
        copy_244: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3646, div_54);  slice_3646 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_244: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_235, copy_244, 1, 27, 28);  slice_scatter_default_235 = copy_244 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_3660: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_236, 1, 27, 28)
        copy_245: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3660, sigmoid_27);  slice_3660 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_245: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_236, copy_245, 1, 27, 28);  slice_scatter_default_236 = copy_245 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_3674: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_237, 1, 27, 28)
        copy_246: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3674, clamp_min_135);  slice_3674 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_246: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_237, copy_246, 1, 27, 28);  slice_scatter_default_237 = copy_246 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3688: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_238, 1, 27, 28)
        copy_247: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3688, exp_55);  slice_3688 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_247: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_238, copy_247, 1, 27, 28);  slice_scatter_default_238 = copy_247 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3702: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_239, 1, 27, 28)
        copy_248: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3702, clamp_min_139);  slice_3702 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_248: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_239, copy_248, 1, 27, 28);  slice_scatter_default_239 = copy_248 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3716: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_240, 1, 27, 28)
        copy_249: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3716, add_217);  slice_3716 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_249: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_240, copy_249, 1, 27, 28);  slice_scatter_default_240 = copy_249 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_3730: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_241, 1, 27, 28)
        copy_250: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3730, clamp_min_136);  slice_3730 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_250: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_241, copy_250, 1, 27, 28);  slice_scatter_default_241 = copy_250 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_3744: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_242, 1, 27, 28)
        copy_251: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3744, add_216);  slice_3744 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_251: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_242, copy_251, 1, 27, 28);  slice_scatter_default_242 = copy_251 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_140: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_55, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_3755: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 28, 29)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3758: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 28, 29)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3761: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 28, 29)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_56: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_3755, clamp_min_140);  slice_3755 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_392: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_216, 0.95)
        mul_393: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3758, 0.05);  slice_3758 = None
        add_224: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_392, mul_393);  mul_392 = mul_393 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_394: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_217, 0.95);  add_217 = None
        mul_395: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_56, 0.05)
        add_225: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_394, mul_395);  mul_394 = mul_395 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_112: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_56, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_396: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_136, 0.95);  clamp_min_136 = None
        mul_397: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_112, sub_112)
        mul_398: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_397, 0.05);  mul_397 = None
        add_226: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_396, mul_398);  mul_396 = mul_398 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_141: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_226, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_113: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_225, 1.5)
        mul_399: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_113, 4.0);  sub_113 = None
        sub_114: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_141, 0.1)
        mul_400: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_114, 2.0);  sub_114 = None
        add_227: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_399, mul_400);  mul_399 = mul_400 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_28: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_227);  add_227 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_401: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_28, 0.25)
        add_228: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_401, 0.01);  mul_401 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_229: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_139, add_228);  clamp_min_139 = add_228 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_230: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_229, clamp_min_140)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_142: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_230, 1e-06);  add_230 = None
        div_57: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_229, clamp_min_142);  clamp_min_142 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_402: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_224, slice_3761);  slice_3761 = None
        mul_403: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_402, sub_112);  mul_402 = sub_112 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_404: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_403, 0.02);  mul_403 = None
        add_231: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_27, mul_404);  clamp_max_27 = mul_404 = None
        clamp_min_143: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_231, -8.0)
        clamp_max_28: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_143, 8.0);  clamp_min_143 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_57: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_28)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_115: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_57)
        mul_405: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_115, add_229);  sub_115 = None
        clamp_min_144: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_405, 1e-06);  mul_405 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3767: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_243, 1, 28, 29)
        copy_252: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3767, div_57);  slice_3767 = div_57 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_252: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_243, copy_252, 1, 28, 29);  slice_scatter_default_243 = copy_252 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3781: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_244, 1, 28, 29)
        copy_253: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3781, div_56);  slice_3781 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_253: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_244, copy_253, 1, 28, 29);  slice_scatter_default_244 = copy_253 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_3795: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_245, 1, 28, 29)
        copy_254: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3795, sigmoid_28);  slice_3795 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_254: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_245, copy_254, 1, 28, 29);  slice_scatter_default_245 = copy_254 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_3809: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_246, 1, 28, 29)
        copy_255: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3809, clamp_min_140);  slice_3809 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_255: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_246, copy_255, 1, 28, 29);  slice_scatter_default_246 = copy_255 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3823: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_247, 1, 28, 29)
        copy_256: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3823, exp_57);  slice_3823 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_256: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_247, copy_256, 1, 28, 29);  slice_scatter_default_247 = copy_256 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3837: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_248, 1, 28, 29)
        copy_257: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3837, clamp_min_144);  slice_3837 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_257: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_248, copy_257, 1, 28, 29);  slice_scatter_default_248 = copy_257 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3851: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_249, 1, 28, 29)
        copy_258: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3851, add_225);  slice_3851 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_258: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_249, copy_258, 1, 28, 29);  slice_scatter_default_249 = copy_258 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_3865: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_250, 1, 28, 29)
        copy_259: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3865, clamp_min_141);  slice_3865 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_259: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_250, copy_259, 1, 28, 29);  slice_scatter_default_250 = copy_259 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_3879: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_251, 1, 28, 29)
        copy_260: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3879, add_224);  slice_3879 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_260: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_251, copy_260, 1, 28, 29);  slice_scatter_default_251 = copy_260 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_145: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_57, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_3890: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 29, 30)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3893: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 29, 30)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3896: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 29, 30)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_58: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_3890, clamp_min_145);  slice_3890 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_406: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_224, 0.95)
        mul_407: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3893, 0.05);  slice_3893 = None
        add_232: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_406, mul_407);  mul_406 = mul_407 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_408: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_225, 0.95);  add_225 = None
        mul_409: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_58, 0.05)
        add_233: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_408, mul_409);  mul_408 = mul_409 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_116: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_58, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_410: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_141, 0.95);  clamp_min_141 = None
        mul_411: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_116, sub_116)
        mul_412: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_411, 0.05);  mul_411 = None
        add_234: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_410, mul_412);  mul_410 = mul_412 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_146: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_234, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_117: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_233, 1.5)
        mul_413: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_117, 4.0);  sub_117 = None
        sub_118: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_146, 0.1)
        mul_414: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_118, 2.0);  sub_118 = None
        add_235: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_413, mul_414);  mul_413 = mul_414 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_29: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_235);  add_235 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_415: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_29, 0.25)
        add_236: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_415, 0.01);  mul_415 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_237: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_144, add_236);  clamp_min_144 = add_236 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_238: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_237, clamp_min_145)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_147: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_238, 1e-06);  add_238 = None
        div_59: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_237, clamp_min_147);  clamp_min_147 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_416: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_232, slice_3896);  slice_3896 = None
        mul_417: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_416, sub_116);  mul_416 = sub_116 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_418: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_417, 0.02);  mul_417 = None
        add_239: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_28, mul_418);  clamp_max_28 = mul_418 = None
        clamp_min_148: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_239, -8.0)
        clamp_max_29: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_148, 8.0);  clamp_min_148 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_59: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_29)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_119: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_59)
        mul_419: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_119, add_237);  sub_119 = None
        clamp_min_149: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_419, 1e-06);  mul_419 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3902: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_252, 1, 29, 30)
        copy_261: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3902, div_59);  slice_3902 = div_59 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_261: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_252, copy_261, 1, 29, 30);  slice_scatter_default_252 = copy_261 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3916: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_253, 1, 29, 30)
        copy_262: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3916, div_58);  slice_3916 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_262: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_253, copy_262, 1, 29, 30);  slice_scatter_default_253 = copy_262 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_3930: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_254, 1, 29, 30)
        copy_263: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3930, sigmoid_29);  slice_3930 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_263: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_254, copy_263, 1, 29, 30);  slice_scatter_default_254 = copy_263 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_3944: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_255, 1, 29, 30)
        copy_264: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3944, clamp_min_145);  slice_3944 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_264: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_255, copy_264, 1, 29, 30);  slice_scatter_default_255 = copy_264 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3958: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_256, 1, 29, 30)
        copy_265: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3958, exp_59);  slice_3958 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_265: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_256, copy_265, 1, 29, 30);  slice_scatter_default_256 = copy_265 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3972: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_257, 1, 29, 30)
        copy_266: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3972, clamp_min_149);  slice_3972 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_266: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_257, copy_266, 1, 29, 30);  slice_scatter_default_257 = copy_266 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3986: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_258, 1, 29, 30)
        copy_267: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3986, add_233);  slice_3986 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_267: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_258, copy_267, 1, 29, 30);  slice_scatter_default_258 = copy_267 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4000: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_259, 1, 29, 30)
        copy_268: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4000, clamp_min_146);  slice_4000 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_268: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_259, copy_268, 1, 29, 30);  slice_scatter_default_259 = copy_268 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4014: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_260, 1, 29, 30)
        copy_269: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4014, add_232);  slice_4014 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_269: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_260, copy_269, 1, 29, 30);  slice_scatter_default_260 = copy_269 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_150: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_59, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4025: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 30, 31)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4028: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 30, 31)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4031: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 30, 31)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_60: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4025, clamp_min_150);  slice_4025 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_420: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_232, 0.95)
        mul_421: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4028, 0.05);  slice_4028 = None
        add_240: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_420, mul_421);  mul_420 = mul_421 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_422: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_233, 0.95);  add_233 = None
        mul_423: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_60, 0.05)
        add_241: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_422, mul_423);  mul_422 = mul_423 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_120: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_60, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_424: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_146, 0.95);  clamp_min_146 = None
        mul_425: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_120, sub_120)
        mul_426: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_425, 0.05);  mul_425 = None
        add_242: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_424, mul_426);  mul_424 = mul_426 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_151: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_242, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_121: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_241, 1.5)
        mul_427: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_121, 4.0);  sub_121 = None
        sub_122: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_151, 0.1)
        mul_428: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_122, 2.0);  sub_122 = None
        add_243: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_427, mul_428);  mul_427 = mul_428 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_30: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_243);  add_243 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_429: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_30, 0.25)
        add_244: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_429, 0.01);  mul_429 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_245: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_149, add_244);  clamp_min_149 = add_244 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_246: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_245, clamp_min_150)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_152: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_246, 1e-06);  add_246 = None
        div_61: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_245, clamp_min_152);  clamp_min_152 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_430: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_240, slice_4031);  slice_4031 = None
        mul_431: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_430, sub_120);  mul_430 = sub_120 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_432: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_431, 0.02);  mul_431 = None
        add_247: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_29, mul_432);  clamp_max_29 = mul_432 = None
        clamp_min_153: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_247, -8.0)
        clamp_max_30: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_153, 8.0);  clamp_min_153 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_61: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_30)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_123: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_61)
        mul_433: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_123, add_245);  sub_123 = None
        clamp_min_154: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_433, 1e-06);  mul_433 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4037: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_261, 1, 30, 31)
        copy_270: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4037, div_61);  slice_4037 = div_61 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_270: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_261, copy_270, 1, 30, 31);  slice_scatter_default_261 = copy_270 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4051: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_262, 1, 30, 31)
        copy_271: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4051, div_60);  slice_4051 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_271: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_262, copy_271, 1, 30, 31);  slice_scatter_default_262 = copy_271 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4065: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_263, 1, 30, 31)
        copy_272: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4065, sigmoid_30);  slice_4065 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_272: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_263, copy_272, 1, 30, 31);  slice_scatter_default_263 = copy_272 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4079: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_264, 1, 30, 31)
        copy_273: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4079, clamp_min_150);  slice_4079 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_273: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_264, copy_273, 1, 30, 31);  slice_scatter_default_264 = copy_273 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4093: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_265, 1, 30, 31)
        copy_274: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4093, exp_61);  slice_4093 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_274: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_265, copy_274, 1, 30, 31);  slice_scatter_default_265 = copy_274 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_4107: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_266, 1, 30, 31)
        copy_275: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4107, clamp_min_154);  slice_4107 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_275: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_266, copy_275, 1, 30, 31);  slice_scatter_default_266 = copy_275 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_4121: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_267, 1, 30, 31)
        copy_276: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4121, add_241);  slice_4121 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_276: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_267, copy_276, 1, 30, 31);  slice_scatter_default_267 = copy_276 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4135: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_268, 1, 30, 31)
        copy_277: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4135, clamp_min_151);  slice_4135 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_277: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_268, copy_277, 1, 30, 31);  slice_scatter_default_268 = copy_277 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4149: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_269, 1, 30, 31)
        copy_278: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4149, add_240);  slice_4149 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_278: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_269, copy_278, 1, 30, 31);  slice_scatter_default_269 = copy_278 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_155: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_61, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4160: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 31, 32)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4163: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 31, 32)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4166: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 31, 32)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_62: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4160, clamp_min_155);  slice_4160 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_434: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_240, 0.95)
        mul_435: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4163, 0.05);  slice_4163 = None
        add_248: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_434, mul_435);  mul_434 = mul_435 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_436: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_241, 0.95);  add_241 = None
        mul_437: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_62, 0.05)
        add_249: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_436, mul_437);  mul_436 = mul_437 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_124: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_62, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_438: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_151, 0.95);  clamp_min_151 = None
        mul_439: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_124, sub_124)
        mul_440: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_439, 0.05);  mul_439 = None
        add_250: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_438, mul_440);  mul_438 = mul_440 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_156: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_250, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_125: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_249, 1.5)
        mul_441: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_125, 4.0);  sub_125 = None
        sub_126: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_156, 0.1)
        mul_442: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_126, 2.0);  sub_126 = None
        add_251: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_441, mul_442);  mul_441 = mul_442 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_31: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_251);  add_251 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_443: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_31, 0.25)
        add_252: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_443, 0.01);  mul_443 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_253: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_154, add_252);  clamp_min_154 = add_252 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_254: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_253, clamp_min_155)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_157: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_254, 1e-06);  add_254 = None
        div_63: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_253, clamp_min_157);  clamp_min_157 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_444: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_248, slice_4166);  slice_4166 = None
        mul_445: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_444, sub_124);  mul_444 = sub_124 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_446: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_445, 0.02);  mul_445 = None
        add_255: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_30, mul_446);  clamp_max_30 = mul_446 = None
        clamp_min_158: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_255, -8.0)
        clamp_max_31: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_158, 8.0);  clamp_min_158 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_63: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_31)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_127: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_63)
        mul_447: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_127, add_253);  sub_127 = None
        clamp_min_159: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_447, 1e-06);  mul_447 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4172: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_270, 1, 31, 32)
        copy_279: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4172, div_63);  slice_4172 = div_63 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_279: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_270, copy_279, 1, 31, 32);  slice_scatter_default_270 = copy_279 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4186: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_271, 1, 31, 32)
        copy_280: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4186, div_62);  slice_4186 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_280: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_271, copy_280, 1, 31, 32);  slice_scatter_default_271 = copy_280 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4200: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_272, 1, 31, 32)
        copy_281: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4200, sigmoid_31);  slice_4200 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_281: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_272, copy_281, 1, 31, 32);  slice_scatter_default_272 = copy_281 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4214: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_273, 1, 31, 32)
        copy_282: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4214, clamp_min_155);  slice_4214 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_282: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_273, copy_282, 1, 31, 32);  slice_scatter_default_273 = copy_282 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4228: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_274, 1, 31, 32)
        copy_283: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4228, exp_63);  slice_4228 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_283: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_274, copy_283, 1, 31, 32);  slice_scatter_default_274 = copy_283 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_4242: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_275, 1, 31, 32)
        copy_284: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4242, clamp_min_159);  slice_4242 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_284: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_275, copy_284, 1, 31, 32);  slice_scatter_default_275 = copy_284 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_4256: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_276, 1, 31, 32)
        copy_285: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4256, add_249);  slice_4256 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_285: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_276, copy_285, 1, 31, 32);  slice_scatter_default_276 = copy_285 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4270: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_277, 1, 31, 32)
        copy_286: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4270, clamp_min_156);  slice_4270 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_286: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_277, copy_286, 1, 31, 32);  slice_scatter_default_277 = copy_286 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4284: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_278, 1, 31, 32)
        copy_287: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4284, add_248);  slice_4284 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_287: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_278, copy_287, 1, 31, 32);  slice_scatter_default_278 = copy_287 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_160: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_63, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4295: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 32, 33)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4298: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 32, 33)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4301: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 32, 33)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_64: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4295, clamp_min_160);  slice_4295 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_448: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_248, 0.95)
        mul_449: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4298, 0.05);  slice_4298 = None
        add_256: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_448, mul_449);  mul_448 = mul_449 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_450: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_249, 0.95);  add_249 = None
        mul_451: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_64, 0.05)
        add_257: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_450, mul_451);  mul_450 = mul_451 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_128: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_64, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_452: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_156, 0.95);  clamp_min_156 = None
        mul_453: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_128, sub_128)
        mul_454: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_453, 0.05);  mul_453 = None
        add_258: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_452, mul_454);  mul_452 = mul_454 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_161: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_258, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_129: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_257, 1.5)
        mul_455: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_129, 4.0);  sub_129 = None
        sub_130: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_161, 0.1)
        mul_456: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_130, 2.0);  sub_130 = None
        add_259: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_455, mul_456);  mul_455 = mul_456 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_32: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_259);  add_259 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_457: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_32, 0.25)
        add_260: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_457, 0.01);  mul_457 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_261: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_159, add_260);  clamp_min_159 = add_260 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_262: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_261, clamp_min_160)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_162: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_262, 1e-06);  add_262 = None
        div_65: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_261, clamp_min_162);  clamp_min_162 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_458: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_256, slice_4301);  slice_4301 = None
        mul_459: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_458, sub_128);  mul_458 = sub_128 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_460: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_459, 0.02);  mul_459 = None
        add_263: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_31, mul_460);  clamp_max_31 = mul_460 = None
        clamp_min_163: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_263, -8.0)
        clamp_max_32: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_163, 8.0);  clamp_min_163 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_65: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_32)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_131: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_65)
        mul_461: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_131, add_261);  sub_131 = None
        clamp_min_164: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_461, 1e-06);  mul_461 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4307: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_279, 1, 32, 33)
        copy_288: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4307, div_65);  slice_4307 = div_65 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_288: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_279, copy_288, 1, 32, 33);  slice_scatter_default_279 = copy_288 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4321: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_280, 1, 32, 33)
        copy_289: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4321, div_64);  slice_4321 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_289: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_280, copy_289, 1, 32, 33);  slice_scatter_default_280 = copy_289 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4335: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_281, 1, 32, 33)
        copy_290: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4335, sigmoid_32);  slice_4335 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_290: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_281, copy_290, 1, 32, 33);  slice_scatter_default_281 = copy_290 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4349: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_282, 1, 32, 33)
        copy_291: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4349, clamp_min_160);  slice_4349 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_291: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_282, copy_291, 1, 32, 33);  slice_scatter_default_282 = copy_291 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4363: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_283, 1, 32, 33)
        copy_292: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4363, exp_65);  slice_4363 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_292: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_283, copy_292, 1, 32, 33);  slice_scatter_default_283 = copy_292 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_4377: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_284, 1, 32, 33)
        copy_293: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4377, clamp_min_164);  slice_4377 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_293: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_284, copy_293, 1, 32, 33);  slice_scatter_default_284 = copy_293 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_4391: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_285, 1, 32, 33)
        copy_294: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4391, add_257);  slice_4391 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_294: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_285, copy_294, 1, 32, 33);  slice_scatter_default_285 = copy_294 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4405: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_286, 1, 32, 33)
        copy_295: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4405, clamp_min_161);  slice_4405 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_295: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_286, copy_295, 1, 32, 33);  slice_scatter_default_286 = copy_295 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4419: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_287, 1, 32, 33)
        copy_296: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4419, add_256);  slice_4419 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_296: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_287, copy_296, 1, 32, 33);  slice_scatter_default_287 = copy_296 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_165: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_65, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4430: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 33, 34)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4433: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 33, 34)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4436: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 33, 34)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_66: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4430, clamp_min_165);  slice_4430 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_462: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_256, 0.95)
        mul_463: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4433, 0.05);  slice_4433 = None
        add_264: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_462, mul_463);  mul_462 = mul_463 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_464: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_257, 0.95);  add_257 = None
        mul_465: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_66, 0.05)
        add_265: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_464, mul_465);  mul_464 = mul_465 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_132: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_66, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_466: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_161, 0.95);  clamp_min_161 = None
        mul_467: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_132, sub_132)
        mul_468: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_467, 0.05);  mul_467 = None
        add_266: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_466, mul_468);  mul_466 = mul_468 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_166: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_266, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_133: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_265, 1.5)
        mul_469: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_133, 4.0);  sub_133 = None
        sub_134: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_166, 0.1)
        mul_470: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_134, 2.0);  sub_134 = None
        add_267: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_469, mul_470);  mul_469 = mul_470 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_33: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_267);  add_267 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_471: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_33, 0.25)
        add_268: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_471, 0.01);  mul_471 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_269: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_164, add_268);  clamp_min_164 = add_268 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_270: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_269, clamp_min_165)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_167: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_270, 1e-06);  add_270 = None
        div_67: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_269, clamp_min_167);  clamp_min_167 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_472: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_264, slice_4436);  slice_4436 = None
        mul_473: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_472, sub_132);  mul_472 = sub_132 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_474: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_473, 0.02);  mul_473 = None
        add_271: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_32, mul_474);  clamp_max_32 = mul_474 = None
        clamp_min_168: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_271, -8.0)
        clamp_max_33: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_168, 8.0);  clamp_min_168 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_67: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_33)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_135: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_67)
        mul_475: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_135, add_269);  sub_135 = None
        clamp_min_169: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_475, 1e-06);  mul_475 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4442: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_288, 1, 33, 34)
        copy_297: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4442, div_67);  slice_4442 = div_67 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_297: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_288, copy_297, 1, 33, 34);  slice_scatter_default_288 = copy_297 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4456: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_289, 1, 33, 34)
        copy_298: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4456, div_66);  slice_4456 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_298: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_289, copy_298, 1, 33, 34);  slice_scatter_default_289 = copy_298 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4470: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_290, 1, 33, 34)
        copy_299: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4470, sigmoid_33);  slice_4470 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_299: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_290, copy_299, 1, 33, 34);  slice_scatter_default_290 = copy_299 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4484: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_291, 1, 33, 34)
        copy_300: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4484, clamp_min_165);  slice_4484 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_300: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_291, copy_300, 1, 33, 34);  slice_scatter_default_291 = copy_300 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4498: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_292, 1, 33, 34)
        copy_301: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4498, exp_67);  slice_4498 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_301: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_292, copy_301, 1, 33, 34);  slice_scatter_default_292 = copy_301 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_4512: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_293, 1, 33, 34)
        copy_302: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4512, clamp_min_169);  slice_4512 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_302: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_293, copy_302, 1, 33, 34);  slice_scatter_default_293 = copy_302 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_4526: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_294, 1, 33, 34)
        copy_303: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4526, add_265);  slice_4526 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_303: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_294, copy_303, 1, 33, 34);  slice_scatter_default_294 = copy_303 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4540: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_295, 1, 33, 34)
        copy_304: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4540, clamp_min_166);  slice_4540 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_304: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_295, copy_304, 1, 33, 34);  slice_scatter_default_295 = copy_304 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4554: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_296, 1, 33, 34)
        copy_305: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4554, add_264);  slice_4554 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_305: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_296, copy_305, 1, 33, 34);  slice_scatter_default_296 = copy_305 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_170: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_67, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4565: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 34, 35)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4568: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 34, 35)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4571: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 34, 35)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_68: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4565, clamp_min_170);  slice_4565 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_476: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_264, 0.95)
        mul_477: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4568, 0.05);  slice_4568 = None
        add_272: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_476, mul_477);  mul_476 = mul_477 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_478: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_265, 0.95);  add_265 = None
        mul_479: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_68, 0.05)
        add_273: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_478, mul_479);  mul_478 = mul_479 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_136: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_68, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_480: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_166, 0.95);  clamp_min_166 = None
        mul_481: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_136, sub_136)
        mul_482: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_481, 0.05);  mul_481 = None
        add_274: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_480, mul_482);  mul_480 = mul_482 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_171: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_274, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_137: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_273, 1.5)
        mul_483: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_137, 4.0);  sub_137 = None
        sub_138: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_171, 0.1)
        mul_484: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_138, 2.0);  sub_138 = None
        add_275: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_483, mul_484);  mul_483 = mul_484 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_34: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_275);  add_275 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_485: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_34, 0.25)
        add_276: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_485, 0.01);  mul_485 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_277: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_169, add_276);  clamp_min_169 = add_276 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_278: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_277, clamp_min_170)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_172: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_278, 1e-06);  add_278 = None
        div_69: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_277, clamp_min_172);  clamp_min_172 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_486: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_272, slice_4571);  slice_4571 = None
        mul_487: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_486, sub_136);  mul_486 = sub_136 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_488: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_487, 0.02);  mul_487 = None
        add_279: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_33, mul_488);  clamp_max_33 = mul_488 = None
        clamp_min_173: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_279, -8.0)
        clamp_max_34: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_173, 8.0);  clamp_min_173 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_69: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_34)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_139: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_69)
        mul_489: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_139, add_277);  sub_139 = None
        clamp_min_174: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_489, 1e-06);  mul_489 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4577: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_297, 1, 34, 35)
        copy_306: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4577, div_69);  slice_4577 = div_69 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_306: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_297, copy_306, 1, 34, 35);  slice_scatter_default_297 = copy_306 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4591: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_298, 1, 34, 35)
        copy_307: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4591, div_68);  slice_4591 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_307: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_298, copy_307, 1, 34, 35);  slice_scatter_default_298 = copy_307 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4605: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_299, 1, 34, 35)
        copy_308: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4605, sigmoid_34);  slice_4605 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_308: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_299, copy_308, 1, 34, 35);  slice_scatter_default_299 = copy_308 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4619: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_300, 1, 34, 35)
        copy_309: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4619, clamp_min_170);  slice_4619 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_309: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_300, copy_309, 1, 34, 35);  slice_scatter_default_300 = copy_309 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4633: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_301, 1, 34, 35)
        copy_310: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4633, exp_69);  slice_4633 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_310: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_301, copy_310, 1, 34, 35);  slice_scatter_default_301 = copy_310 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_4647: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_302, 1, 34, 35)
        copy_311: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4647, clamp_min_174);  slice_4647 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_311: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_302, copy_311, 1, 34, 35);  slice_scatter_default_302 = copy_311 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_4661: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_303, 1, 34, 35)
        copy_312: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4661, add_273);  slice_4661 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_312: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_303, copy_312, 1, 34, 35);  slice_scatter_default_303 = copy_312 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4675: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_304, 1, 34, 35)
        copy_313: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4675, clamp_min_171);  slice_4675 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_313: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_304, copy_313, 1, 34, 35);  slice_scatter_default_304 = copy_313 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4689: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_305, 1, 34, 35)
        copy_314: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4689, add_272);  slice_4689 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_314: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_305, copy_314, 1, 34, 35);  slice_scatter_default_305 = copy_314 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_175: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_69, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4700: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 35, 36)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4703: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 35, 36)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4706: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 35, 36)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_70: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4700, clamp_min_175);  slice_4700 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_490: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_272, 0.95)
        mul_491: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4703, 0.05);  slice_4703 = None
        add_280: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_490, mul_491);  mul_490 = mul_491 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_492: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_273, 0.95);  add_273 = None
        mul_493: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_70, 0.05)
        add_281: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_492, mul_493);  mul_492 = mul_493 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_140: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_70, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_494: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_171, 0.95);  clamp_min_171 = None
        mul_495: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_140, sub_140)
        mul_496: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_495, 0.05);  mul_495 = None
        add_282: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_494, mul_496);  mul_494 = mul_496 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_176: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_282, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_141: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_281, 1.5)
        mul_497: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_141, 4.0);  sub_141 = None
        sub_142: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_176, 0.1)
        mul_498: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_142, 2.0);  sub_142 = None
        add_283: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_497, mul_498);  mul_497 = mul_498 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_35: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_283);  add_283 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_499: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_35, 0.25)
        add_284: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_499, 0.01);  mul_499 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_285: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_174, add_284);  clamp_min_174 = add_284 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_286: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_285, clamp_min_175)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_177: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_286, 1e-06);  add_286 = None
        div_71: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_285, clamp_min_177);  clamp_min_177 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_500: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_280, slice_4706);  slice_4706 = None
        mul_501: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_500, sub_140);  mul_500 = sub_140 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_502: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_501, 0.02);  mul_501 = None
        add_287: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_34, mul_502);  clamp_max_34 = mul_502 = None
        clamp_min_178: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_287, -8.0)
        clamp_max_35: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_178, 8.0);  clamp_min_178 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_71: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_35)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_143: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_71)
        mul_503: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_143, add_285);  sub_143 = None
        clamp_min_179: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_503, 1e-06);  mul_503 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4712: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_306, 1, 35, 36)
        copy_315: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4712, div_71);  slice_4712 = div_71 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_315: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_306, copy_315, 1, 35, 36);  slice_scatter_default_306 = copy_315 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4726: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_307, 1, 35, 36)
        copy_316: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4726, div_70);  slice_4726 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_316: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_307, copy_316, 1, 35, 36);  slice_scatter_default_307 = copy_316 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4740: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_308, 1, 35, 36)
        copy_317: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4740, sigmoid_35);  slice_4740 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_317: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_308, copy_317, 1, 35, 36);  slice_scatter_default_308 = copy_317 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4754: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_309, 1, 35, 36)
        copy_318: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4754, clamp_min_175);  slice_4754 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_318: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_309, copy_318, 1, 35, 36);  slice_scatter_default_309 = copy_318 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4768: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_310, 1, 35, 36)
        copy_319: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4768, exp_71);  slice_4768 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_319: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_310, copy_319, 1, 35, 36);  slice_scatter_default_310 = copy_319 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_4782: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_311, 1, 35, 36)
        copy_320: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4782, clamp_min_179);  slice_4782 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_320: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_311, copy_320, 1, 35, 36);  slice_scatter_default_311 = copy_320 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_4796: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_312, 1, 35, 36)
        copy_321: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4796, add_281);  slice_4796 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_321: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_312, copy_321, 1, 35, 36);  slice_scatter_default_312 = copy_321 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4810: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_313, 1, 35, 36)
        copy_322: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4810, clamp_min_176);  slice_4810 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_322: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_313, copy_322, 1, 35, 36);  slice_scatter_default_313 = copy_322 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4824: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_314, 1, 35, 36)
        copy_323: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4824, add_280);  slice_4824 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_323: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_314, copy_323, 1, 35, 36);  slice_scatter_default_314 = copy_323 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_180: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_71, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4835: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 36, 37)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4838: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 36, 37)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4841: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 36, 37)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_72: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4835, clamp_min_180);  slice_4835 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_504: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_280, 0.95)
        mul_505: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4838, 0.05);  slice_4838 = None
        add_288: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_504, mul_505);  mul_504 = mul_505 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_506: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_281, 0.95);  add_281 = None
        mul_507: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_72, 0.05)
        add_289: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_506, mul_507);  mul_506 = mul_507 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_144: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_72, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_508: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_176, 0.95);  clamp_min_176 = None
        mul_509: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_144, sub_144)
        mul_510: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_509, 0.05);  mul_509 = None
        add_290: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_508, mul_510);  mul_508 = mul_510 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_181: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_290, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_145: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_289, 1.5)
        mul_511: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_145, 4.0);  sub_145 = None
        sub_146: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_181, 0.1)
        mul_512: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_146, 2.0);  sub_146 = None
        add_291: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_511, mul_512);  mul_511 = mul_512 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_36: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_291);  add_291 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_513: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_36, 0.25)
        add_292: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_513, 0.01);  mul_513 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_293: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_179, add_292);  clamp_min_179 = add_292 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_294: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_293, clamp_min_180)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_182: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_294, 1e-06);  add_294 = None
        div_73: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_293, clamp_min_182);  clamp_min_182 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_514: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_288, slice_4841);  slice_4841 = None
        mul_515: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_514, sub_144);  mul_514 = sub_144 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_516: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_515, 0.02);  mul_515 = None
        add_295: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_35, mul_516);  clamp_max_35 = mul_516 = None
        clamp_min_183: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_295, -8.0)
        clamp_max_36: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_183, 8.0);  clamp_min_183 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_73: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_36)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_147: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_73)
        mul_517: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_147, add_293);  sub_147 = None
        clamp_min_184: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_517, 1e-06);  mul_517 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4847: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_315, 1, 36, 37)
        copy_324: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4847, div_73);  slice_4847 = div_73 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_324: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_315, copy_324, 1, 36, 37);  slice_scatter_default_315 = copy_324 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4861: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_316, 1, 36, 37)
        copy_325: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4861, div_72);  slice_4861 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_325: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_316, copy_325, 1, 36, 37);  slice_scatter_default_316 = copy_325 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4875: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_317, 1, 36, 37)
        copy_326: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4875, sigmoid_36);  slice_4875 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_326: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_317, copy_326, 1, 36, 37);  slice_scatter_default_317 = copy_326 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4889: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_318, 1, 36, 37)
        copy_327: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4889, clamp_min_180);  slice_4889 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_327: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_318, copy_327, 1, 36, 37);  slice_scatter_default_318 = copy_327 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4903: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_319, 1, 36, 37)
        copy_328: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4903, exp_73);  slice_4903 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_328: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_319, copy_328, 1, 36, 37);  slice_scatter_default_319 = copy_328 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_4917: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_320, 1, 36, 37)
        copy_329: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4917, clamp_min_184);  slice_4917 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_329: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_320, copy_329, 1, 36, 37);  slice_scatter_default_320 = copy_329 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_4931: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_321, 1, 36, 37)
        copy_330: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4931, add_289);  slice_4931 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_330: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_321, copy_330, 1, 36, 37);  slice_scatter_default_321 = copy_330 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4945: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_322, 1, 36, 37)
        copy_331: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4945, clamp_min_181);  slice_4945 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_331: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_322, copy_331, 1, 36, 37);  slice_scatter_default_322 = copy_331 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4959: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_323, 1, 36, 37)
        copy_332: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4959, add_288);  slice_4959 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_332: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_323, copy_332, 1, 36, 37);  slice_scatter_default_323 = copy_332 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_185: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_73, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4970: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 37, 38)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4973: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 37, 38)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4976: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 37, 38)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_74: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4970, clamp_min_185);  slice_4970 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_518: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_288, 0.95)
        mul_519: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4973, 0.05);  slice_4973 = None
        add_296: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_518, mul_519);  mul_518 = mul_519 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_520: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_289, 0.95);  add_289 = None
        mul_521: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_74, 0.05)
        add_297: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_520, mul_521);  mul_520 = mul_521 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_148: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_74, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_522: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_181, 0.95);  clamp_min_181 = None
        mul_523: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_148, sub_148)
        mul_524: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_523, 0.05);  mul_523 = None
        add_298: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_522, mul_524);  mul_522 = mul_524 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_186: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_298, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_149: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_297, 1.5)
        mul_525: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_149, 4.0);  sub_149 = None
        sub_150: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_186, 0.1)
        mul_526: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_150, 2.0);  sub_150 = None
        add_299: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_525, mul_526);  mul_525 = mul_526 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_37: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_299);  add_299 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_527: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_37, 0.25)
        add_300: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_527, 0.01);  mul_527 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_301: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_184, add_300);  clamp_min_184 = add_300 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_302: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_301, clamp_min_185)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_187: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_302, 1e-06);  add_302 = None
        div_75: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_301, clamp_min_187);  clamp_min_187 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_528: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_296, slice_4976);  slice_4976 = None
        mul_529: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_528, sub_148);  mul_528 = sub_148 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_530: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_529, 0.02);  mul_529 = None
        add_303: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_36, mul_530);  clamp_max_36 = mul_530 = None
        clamp_min_188: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_303, -8.0)
        clamp_max_37: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_188, 8.0);  clamp_min_188 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_75: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_37)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_151: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_75)
        mul_531: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_151, add_301);  sub_151 = None
        clamp_min_189: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_531, 1e-06);  mul_531 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4982: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_324, 1, 37, 38)
        copy_333: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4982, div_75);  slice_4982 = div_75 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_333: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_324, copy_333, 1, 37, 38);  slice_scatter_default_324 = copy_333 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4996: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_325, 1, 37, 38)
        copy_334: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4996, div_74);  slice_4996 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_334: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_325, copy_334, 1, 37, 38);  slice_scatter_default_325 = copy_334 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5010: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_326, 1, 37, 38)
        copy_335: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5010, sigmoid_37);  slice_5010 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_335: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_326, copy_335, 1, 37, 38);  slice_scatter_default_326 = copy_335 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5024: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_327, 1, 37, 38)
        copy_336: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5024, clamp_min_185);  slice_5024 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_336: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_327, copy_336, 1, 37, 38);  slice_scatter_default_327 = copy_336 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5038: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_328, 1, 37, 38)
        copy_337: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5038, exp_75);  slice_5038 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_337: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_328, copy_337, 1, 37, 38);  slice_scatter_default_328 = copy_337 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5052: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_329, 1, 37, 38)
        copy_338: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5052, clamp_min_189);  slice_5052 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_338: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_329, copy_338, 1, 37, 38);  slice_scatter_default_329 = copy_338 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5066: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_330, 1, 37, 38)
        copy_339: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5066, add_297);  slice_5066 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_339: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_330, copy_339, 1, 37, 38);  slice_scatter_default_330 = copy_339 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_5080: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_331, 1, 37, 38)
        copy_340: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5080, clamp_min_186);  slice_5080 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_340: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_331, copy_340, 1, 37, 38);  slice_scatter_default_331 = copy_340 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_5094: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_332, 1, 37, 38)
        copy_341: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5094, add_296);  slice_5094 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_341: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_332, copy_341, 1, 37, 38);  slice_scatter_default_332 = copy_341 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_190: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_75, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_5105: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 38, 39)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5108: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 38, 39)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_5111: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 38, 39)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_76: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_5105, clamp_min_190);  slice_5105 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_532: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_296, 0.95)
        mul_533: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5108, 0.05);  slice_5108 = None
        add_304: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_532, mul_533);  mul_532 = mul_533 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_534: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_297, 0.95);  add_297 = None
        mul_535: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_76, 0.05)
        add_305: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_534, mul_535);  mul_534 = mul_535 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_152: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_76, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_536: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_186, 0.95);  clamp_min_186 = None
        mul_537: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_152, sub_152)
        mul_538: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_537, 0.05);  mul_537 = None
        add_306: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_536, mul_538);  mul_536 = mul_538 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_191: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_306, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_153: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_305, 1.5)
        mul_539: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_153, 4.0);  sub_153 = None
        sub_154: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_191, 0.1)
        mul_540: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_154, 2.0);  sub_154 = None
        add_307: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_539, mul_540);  mul_539 = mul_540 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_38: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_307);  add_307 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_541: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_38, 0.25)
        add_308: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_541, 0.01);  mul_541 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_309: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_189, add_308);  clamp_min_189 = add_308 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_310: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_309, clamp_min_190)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_192: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_310, 1e-06);  add_310 = None
        div_77: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_309, clamp_min_192);  clamp_min_192 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_542: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_304, slice_5111);  slice_5111 = None
        mul_543: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_542, sub_152);  mul_542 = sub_152 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_544: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_543, 0.02);  mul_543 = None
        add_311: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_37, mul_544);  clamp_max_37 = mul_544 = None
        clamp_min_193: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_311, -8.0)
        clamp_max_38: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_193, 8.0);  clamp_min_193 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_77: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_38)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_155: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_77)
        mul_545: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_155, add_309);  sub_155 = None
        clamp_min_194: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_545, 1e-06);  mul_545 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_5117: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_333, 1, 38, 39)
        copy_342: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5117, div_77);  slice_5117 = div_77 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_342: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_333, copy_342, 1, 38, 39);  slice_scatter_default_333 = copy_342 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_5131: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_334, 1, 38, 39)
        copy_343: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5131, div_76);  slice_5131 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_343: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_334, copy_343, 1, 38, 39);  slice_scatter_default_334 = copy_343 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5145: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_335, 1, 38, 39)
        copy_344: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5145, sigmoid_38);  slice_5145 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_344: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_335, copy_344, 1, 38, 39);  slice_scatter_default_335 = copy_344 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5159: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_336, 1, 38, 39)
        copy_345: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5159, clamp_min_190);  slice_5159 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_345: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_336, copy_345, 1, 38, 39);  slice_scatter_default_336 = copy_345 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5173: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_337, 1, 38, 39)
        copy_346: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5173, exp_77);  slice_5173 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_346: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_337, copy_346, 1, 38, 39);  slice_scatter_default_337 = copy_346 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5187: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_338, 1, 38, 39)
        copy_347: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5187, clamp_min_194);  slice_5187 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_347: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_338, copy_347, 1, 38, 39);  slice_scatter_default_338 = copy_347 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5201: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_339, 1, 38, 39)
        copy_348: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5201, add_305);  slice_5201 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_348: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_339, copy_348, 1, 38, 39);  slice_scatter_default_339 = copy_348 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_5215: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_340, 1, 38, 39)
        copy_349: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5215, clamp_min_191);  slice_5215 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_349: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_340, copy_349, 1, 38, 39);  slice_scatter_default_340 = copy_349 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_5229: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_341, 1, 38, 39)
        copy_350: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5229, add_304);  slice_5229 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_350: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_341, copy_350, 1, 38, 39);  slice_scatter_default_341 = copy_350 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_195: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_77, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_5240: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 39, 40)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5243: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 39, 40)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_5246: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 39, 40)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_78: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_5240, clamp_min_195);  slice_5240 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_546: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_304, 0.95)
        mul_547: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5243, 0.05);  slice_5243 = None
        add_312: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_546, mul_547);  mul_546 = mul_547 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_548: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_305, 0.95);  add_305 = None
        mul_549: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_78, 0.05)
        add_313: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_548, mul_549);  mul_548 = mul_549 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_156: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_78, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_550: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_191, 0.95);  clamp_min_191 = None
        mul_551: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_156, sub_156)
        mul_552: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_551, 0.05);  mul_551 = None
        add_314: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_550, mul_552);  mul_550 = mul_552 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_196: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_314, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_157: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_313, 1.5)
        mul_553: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_157, 4.0);  sub_157 = None
        sub_158: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_196, 0.1)
        mul_554: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_158, 2.0);  sub_158 = None
        add_315: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_553, mul_554);  mul_553 = mul_554 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_39: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_315);  add_315 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_555: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_39, 0.25)
        add_316: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_555, 0.01);  mul_555 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_317: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_194, add_316);  clamp_min_194 = add_316 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_318: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_317, clamp_min_195)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_197: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_318, 1e-06);  add_318 = None
        div_79: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_317, clamp_min_197);  clamp_min_197 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_556: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_312, slice_5246);  slice_5246 = None
        mul_557: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_556, sub_156);  mul_556 = sub_156 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_558: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_557, 0.02);  mul_557 = None
        add_319: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_38, mul_558);  clamp_max_38 = mul_558 = None
        clamp_min_198: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_319, -8.0)
        clamp_max_39: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_198, 8.0);  clamp_min_198 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_79: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_39)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_159: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_79)
        mul_559: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_159, add_317);  sub_159 = None
        clamp_min_199: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_559, 1e-06);  mul_559 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_5252: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_342, 1, 39, 40)
        copy_351: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5252, div_79);  slice_5252 = div_79 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_351: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_342, copy_351, 1, 39, 40);  slice_scatter_default_342 = copy_351 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_5266: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_343, 1, 39, 40)
        copy_352: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5266, div_78);  slice_5266 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_352: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_343, copy_352, 1, 39, 40);  slice_scatter_default_343 = copy_352 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5280: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_344, 1, 39, 40)
        copy_353: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5280, sigmoid_39);  slice_5280 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_353: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_344, copy_353, 1, 39, 40);  slice_scatter_default_344 = copy_353 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5294: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_345, 1, 39, 40)
        copy_354: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5294, clamp_min_195);  slice_5294 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_354: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_345, copy_354, 1, 39, 40);  slice_scatter_default_345 = copy_354 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5308: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_346, 1, 39, 40)
        copy_355: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5308, exp_79);  slice_5308 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_355: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_346, copy_355, 1, 39, 40);  slice_scatter_default_346 = copy_355 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5322: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_347, 1, 39, 40)
        copy_356: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5322, clamp_min_199);  slice_5322 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_356: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_347, copy_356, 1, 39, 40);  slice_scatter_default_347 = copy_356 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5336: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_348, 1, 39, 40)
        copy_357: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5336, add_313);  slice_5336 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_357: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_348, copy_357, 1, 39, 40);  slice_scatter_default_348 = copy_357 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_5350: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_349, 1, 39, 40)
        copy_358: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5350, clamp_min_196);  slice_5350 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_358: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_349, copy_358, 1, 39, 40);  slice_scatter_default_349 = copy_358 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_5364: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_350, 1, 39, 40)
        copy_359: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5364, add_312);  slice_5364 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_359: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_350, copy_359, 1, 39, 40);  slice_scatter_default_350 = copy_359 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_200: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_79, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_5375: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 40, 41)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5378: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 40, 41)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_5381: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 40, 41)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_80: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_5375, clamp_min_200);  slice_5375 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_560: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_312, 0.95)
        mul_561: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5378, 0.05);  slice_5378 = None
        add_320: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_560, mul_561);  mul_560 = mul_561 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_562: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_313, 0.95);  add_313 = None
        mul_563: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_80, 0.05)
        add_321: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_562, mul_563);  mul_562 = mul_563 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_160: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_80, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_564: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_196, 0.95);  clamp_min_196 = None
        mul_565: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_160, sub_160)
        mul_566: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_565, 0.05);  mul_565 = None
        add_322: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_564, mul_566);  mul_564 = mul_566 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_201: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_322, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_161: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_321, 1.5)
        mul_567: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_161, 4.0);  sub_161 = None
        sub_162: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_201, 0.1)
        mul_568: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_162, 2.0);  sub_162 = None
        add_323: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_567, mul_568);  mul_567 = mul_568 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_40: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_323);  add_323 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_569: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_40, 0.25)
        add_324: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_569, 0.01);  mul_569 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_325: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_199, add_324);  clamp_min_199 = add_324 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_326: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_325, clamp_min_200)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_202: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_326, 1e-06);  add_326 = None
        div_81: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_325, clamp_min_202);  clamp_min_202 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_570: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_320, slice_5381);  slice_5381 = None
        mul_571: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_570, sub_160);  mul_570 = sub_160 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_572: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_571, 0.02);  mul_571 = None
        add_327: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_39, mul_572);  clamp_max_39 = mul_572 = None
        clamp_min_203: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_327, -8.0)
        clamp_max_40: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_203, 8.0);  clamp_min_203 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_81: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_40)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_163: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_81)
        mul_573: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_163, add_325);  sub_163 = None
        clamp_min_204: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_573, 1e-06);  mul_573 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_5387: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_351, 1, 40, 41)
        copy_360: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5387, div_81);  slice_5387 = div_81 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_360: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_351, copy_360, 1, 40, 41);  slice_scatter_default_351 = copy_360 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_5401: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_352, 1, 40, 41)
        copy_361: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5401, div_80);  slice_5401 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_361: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_352, copy_361, 1, 40, 41);  slice_scatter_default_352 = copy_361 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5415: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_353, 1, 40, 41)
        copy_362: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5415, sigmoid_40);  slice_5415 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_362: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_353, copy_362, 1, 40, 41);  slice_scatter_default_353 = copy_362 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5429: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_354, 1, 40, 41)
        copy_363: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5429, clamp_min_200);  slice_5429 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_363: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_354, copy_363, 1, 40, 41);  slice_scatter_default_354 = copy_363 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5443: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_355, 1, 40, 41)
        copy_364: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5443, exp_81);  slice_5443 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_364: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_355, copy_364, 1, 40, 41);  slice_scatter_default_355 = copy_364 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5457: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_356, 1, 40, 41)
        copy_365: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5457, clamp_min_204);  slice_5457 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_365: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_356, copy_365, 1, 40, 41);  slice_scatter_default_356 = copy_365 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5471: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_357, 1, 40, 41)
        copy_366: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5471, add_321);  slice_5471 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_366: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_357, copy_366, 1, 40, 41);  slice_scatter_default_357 = copy_366 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_5485: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_358, 1, 40, 41)
        copy_367: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5485, clamp_min_201);  slice_5485 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_367: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_358, copy_367, 1, 40, 41);  slice_scatter_default_358 = copy_367 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_5499: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_359, 1, 40, 41)
        copy_368: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5499, add_320);  slice_5499 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_368: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_359, copy_368, 1, 40, 41);  slice_scatter_default_359 = copy_368 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_205: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_81, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_5510: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 41, 42)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5513: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 41, 42)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_5516: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 41, 42)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_82: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_5510, clamp_min_205);  slice_5510 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_574: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_320, 0.95)
        mul_575: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5513, 0.05);  slice_5513 = None
        add_328: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_574, mul_575);  mul_574 = mul_575 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_576: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_321, 0.95);  add_321 = None
        mul_577: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_82, 0.05)
        add_329: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_576, mul_577);  mul_576 = mul_577 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_164: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_82, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_578: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_201, 0.95);  clamp_min_201 = None
        mul_579: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_164, sub_164)
        mul_580: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_579, 0.05);  mul_579 = None
        add_330: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_578, mul_580);  mul_578 = mul_580 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_206: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_330, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_165: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_329, 1.5)
        mul_581: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_165, 4.0);  sub_165 = None
        sub_166: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_206, 0.1)
        mul_582: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_166, 2.0);  sub_166 = None
        add_331: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_581, mul_582);  mul_581 = mul_582 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_41: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_331);  add_331 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_583: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_41, 0.25)
        add_332: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_583, 0.01);  mul_583 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_333: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_204, add_332);  clamp_min_204 = add_332 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_334: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_333, clamp_min_205)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_207: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_334, 1e-06);  add_334 = None
        div_83: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_333, clamp_min_207);  clamp_min_207 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_584: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_328, slice_5516);  slice_5516 = None
        mul_585: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_584, sub_164);  mul_584 = sub_164 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_586: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_585, 0.02);  mul_585 = None
        add_335: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_40, mul_586);  clamp_max_40 = mul_586 = None
        clamp_min_208: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_335, -8.0)
        clamp_max_41: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_208, 8.0);  clamp_min_208 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_83: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_41)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_167: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_83)
        mul_587: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_167, add_333);  sub_167 = None
        clamp_min_209: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_587, 1e-06);  mul_587 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_5522: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_360, 1, 41, 42)
        copy_369: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5522, div_83);  slice_5522 = div_83 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_369: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_360, copy_369, 1, 41, 42);  slice_scatter_default_360 = copy_369 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_5536: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_361, 1, 41, 42)
        copy_370: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5536, div_82);  slice_5536 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_370: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_361, copy_370, 1, 41, 42);  slice_scatter_default_361 = copy_370 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5550: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_362, 1, 41, 42)
        copy_371: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5550, sigmoid_41);  slice_5550 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_371: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_362, copy_371, 1, 41, 42);  slice_scatter_default_362 = copy_371 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5564: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_363, 1, 41, 42)
        copy_372: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5564, clamp_min_205);  slice_5564 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_372: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_363, copy_372, 1, 41, 42);  slice_scatter_default_363 = copy_372 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5578: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_364, 1, 41, 42)
        copy_373: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5578, exp_83);  slice_5578 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_373: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_364, copy_373, 1, 41, 42);  slice_scatter_default_364 = copy_373 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5592: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_365, 1, 41, 42)
        copy_374: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5592, clamp_min_209);  slice_5592 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_374: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_365, copy_374, 1, 41, 42);  slice_scatter_default_365 = copy_374 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5606: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_366, 1, 41, 42)
        copy_375: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5606, add_329);  slice_5606 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_375: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_366, copy_375, 1, 41, 42);  slice_scatter_default_366 = copy_375 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_5620: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_367, 1, 41, 42)
        copy_376: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5620, clamp_min_206);  slice_5620 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_376: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_367, copy_376, 1, 41, 42);  slice_scatter_default_367 = copy_376 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_5634: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_368, 1, 41, 42)
        copy_377: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5634, add_328);  slice_5634 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_377: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_368, copy_377, 1, 41, 42);  slice_scatter_default_368 = copy_377 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_210: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_83, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_5645: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 42, 43)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5648: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 42, 43)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_5651: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 42, 43)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_84: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_5645, clamp_min_210);  slice_5645 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_588: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_328, 0.95)
        mul_589: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5648, 0.05);  slice_5648 = None
        add_336: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_588, mul_589);  mul_588 = mul_589 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_590: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_329, 0.95);  add_329 = None
        mul_591: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_84, 0.05)
        add_337: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_590, mul_591);  mul_590 = mul_591 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_168: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_84, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_592: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_206, 0.95);  clamp_min_206 = None
        mul_593: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_168, sub_168)
        mul_594: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_593, 0.05);  mul_593 = None
        add_338: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_592, mul_594);  mul_592 = mul_594 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_211: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_338, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_169: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_337, 1.5)
        mul_595: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_169, 4.0);  sub_169 = None
        sub_170: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_211, 0.1)
        mul_596: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_170, 2.0);  sub_170 = None
        add_339: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_595, mul_596);  mul_595 = mul_596 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_42: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_339);  add_339 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_597: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_42, 0.25)
        add_340: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_597, 0.01);  mul_597 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_341: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_209, add_340);  clamp_min_209 = add_340 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_342: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_341, clamp_min_210)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_212: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_342, 1e-06);  add_342 = None
        div_85: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_341, clamp_min_212);  clamp_min_212 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_598: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_336, slice_5651);  slice_5651 = None
        mul_599: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_598, sub_168);  mul_598 = sub_168 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_600: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_599, 0.02);  mul_599 = None
        add_343: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_41, mul_600);  clamp_max_41 = mul_600 = None
        clamp_min_213: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_343, -8.0)
        clamp_max_42: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_213, 8.0);  clamp_min_213 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_85: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_42)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_171: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_85)
        mul_601: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_171, add_341);  sub_171 = None
        clamp_min_214: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_601, 1e-06);  mul_601 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_5657: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_369, 1, 42, 43)
        copy_378: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5657, div_85);  slice_5657 = div_85 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_378: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_369, copy_378, 1, 42, 43);  slice_scatter_default_369 = copy_378 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_5671: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_370, 1, 42, 43)
        copy_379: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5671, div_84);  slice_5671 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_379: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_370, copy_379, 1, 42, 43);  slice_scatter_default_370 = copy_379 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5685: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_371, 1, 42, 43)
        copy_380: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5685, sigmoid_42);  slice_5685 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_380: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_371, copy_380, 1, 42, 43);  slice_scatter_default_371 = copy_380 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5699: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_372, 1, 42, 43)
        copy_381: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5699, clamp_min_210);  slice_5699 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_381: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_372, copy_381, 1, 42, 43);  slice_scatter_default_372 = copy_381 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5713: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_373, 1, 42, 43)
        copy_382: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5713, exp_85);  slice_5713 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_382: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_373, copy_382, 1, 42, 43);  slice_scatter_default_373 = copy_382 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5727: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_374, 1, 42, 43)
        copy_383: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5727, clamp_min_214);  slice_5727 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_383: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_374, copy_383, 1, 42, 43);  slice_scatter_default_374 = copy_383 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5741: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_375, 1, 42, 43)
        copy_384: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5741, add_337);  slice_5741 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_384: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_375, copy_384, 1, 42, 43);  slice_scatter_default_375 = copy_384 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_5755: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_376, 1, 42, 43)
        copy_385: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5755, clamp_min_211);  slice_5755 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_385: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_376, copy_385, 1, 42, 43);  slice_scatter_default_376 = copy_385 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_5769: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_377, 1, 42, 43)
        copy_386: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5769, add_336);  slice_5769 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_386: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_377, copy_386, 1, 42, 43);  slice_scatter_default_377 = copy_386 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_215: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_85, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_5780: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 43, 44)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5783: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 43, 44)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_5786: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 43, 44)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_86: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_5780, clamp_min_215);  slice_5780 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_602: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_336, 0.95)
        mul_603: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5783, 0.05);  slice_5783 = None
        add_344: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_602, mul_603);  mul_602 = mul_603 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_604: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_337, 0.95);  add_337 = None
        mul_605: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_86, 0.05)
        add_345: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_604, mul_605);  mul_604 = mul_605 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_172: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_86, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_606: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_211, 0.95);  clamp_min_211 = None
        mul_607: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_172, sub_172)
        mul_608: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_607, 0.05);  mul_607 = None
        add_346: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_606, mul_608);  mul_606 = mul_608 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_216: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_346, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_173: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_345, 1.5)
        mul_609: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_173, 4.0);  sub_173 = None
        sub_174: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_216, 0.1)
        mul_610: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_174, 2.0);  sub_174 = None
        add_347: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_609, mul_610);  mul_609 = mul_610 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_43: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_347);  add_347 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_611: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_43, 0.25)
        add_348: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_611, 0.01);  mul_611 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_349: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_214, add_348);  clamp_min_214 = add_348 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_350: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_349, clamp_min_215)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_217: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_350, 1e-06);  add_350 = None
        div_87: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_349, clamp_min_217);  clamp_min_217 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_612: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_344, slice_5786);  slice_5786 = None
        mul_613: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_612, sub_172);  mul_612 = sub_172 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_614: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_613, 0.02);  mul_613 = None
        add_351: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_42, mul_614);  clamp_max_42 = mul_614 = None
        clamp_min_218: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_351, -8.0)
        clamp_max_43: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_218, 8.0);  clamp_min_218 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_87: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_43)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_175: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_87)
        mul_615: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_175, add_349);  sub_175 = None
        clamp_min_219: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_615, 1e-06);  mul_615 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_5792: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_378, 1, 43, 44)
        copy_387: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5792, div_87);  slice_5792 = div_87 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_387: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_378, copy_387, 1, 43, 44);  slice_scatter_default_378 = copy_387 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_5806: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_379, 1, 43, 44)
        copy_388: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5806, div_86);  slice_5806 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_388: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_379, copy_388, 1, 43, 44);  slice_scatter_default_379 = copy_388 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5820: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_380, 1, 43, 44)
        copy_389: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5820, sigmoid_43);  slice_5820 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_389: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_380, copy_389, 1, 43, 44);  slice_scatter_default_380 = copy_389 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5834: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_381, 1, 43, 44)
        copy_390: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5834, clamp_min_215);  slice_5834 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_390: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_381, copy_390, 1, 43, 44);  slice_scatter_default_381 = copy_390 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5848: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_382, 1, 43, 44)
        copy_391: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5848, exp_87);  slice_5848 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_391: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_382, copy_391, 1, 43, 44);  slice_scatter_default_382 = copy_391 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5862: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_383, 1, 43, 44)
        copy_392: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5862, clamp_min_219);  slice_5862 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_392: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_383, copy_392, 1, 43, 44);  slice_scatter_default_383 = copy_392 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5876: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_384, 1, 43, 44)
        copy_393: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5876, add_345);  slice_5876 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_393: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_384, copy_393, 1, 43, 44);  slice_scatter_default_384 = copy_393 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_5890: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_385, 1, 43, 44)
        copy_394: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5890, clamp_min_216);  slice_5890 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_394: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_385, copy_394, 1, 43, 44);  slice_scatter_default_385 = copy_394 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_5904: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_386, 1, 43, 44)
        copy_395: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5904, add_344);  slice_5904 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_395: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_386, copy_395, 1, 43, 44);  slice_scatter_default_386 = copy_395 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_220: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_87, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_5915: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 44, 45)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5918: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 44, 45)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_5921: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 44, 45)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_88: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_5915, clamp_min_220);  slice_5915 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_616: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_344, 0.95)
        mul_617: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5918, 0.05);  slice_5918 = None
        add_352: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_616, mul_617);  mul_616 = mul_617 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_618: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_345, 0.95);  add_345 = None
        mul_619: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_88, 0.05)
        add_353: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_618, mul_619);  mul_618 = mul_619 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_176: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_88, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_620: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_216, 0.95);  clamp_min_216 = None
        mul_621: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_176, sub_176)
        mul_622: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_621, 0.05);  mul_621 = None
        add_354: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_620, mul_622);  mul_620 = mul_622 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_221: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_354, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_177: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_353, 1.5)
        mul_623: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_177, 4.0);  sub_177 = None
        sub_178: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_221, 0.1)
        mul_624: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_178, 2.0);  sub_178 = None
        add_355: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_623, mul_624);  mul_623 = mul_624 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_44: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_355);  add_355 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_625: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_44, 0.25)
        add_356: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_625, 0.01);  mul_625 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_357: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_219, add_356);  clamp_min_219 = add_356 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_358: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_357, clamp_min_220)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_222: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_358, 1e-06);  add_358 = None
        div_89: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_357, clamp_min_222);  clamp_min_222 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_626: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_352, slice_5921);  slice_5921 = None
        mul_627: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_626, sub_176);  mul_626 = sub_176 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_628: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_627, 0.02);  mul_627 = None
        add_359: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_43, mul_628);  clamp_max_43 = mul_628 = None
        clamp_min_223: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_359, -8.0)
        clamp_max_44: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_223, 8.0);  clamp_min_223 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_89: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_44)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_179: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_89)
        mul_629: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_179, add_357);  sub_179 = None
        clamp_min_224: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_629, 1e-06);  mul_629 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_5927: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_387, 1, 44, 45)
        copy_396: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5927, div_89);  slice_5927 = div_89 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_396: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_387, copy_396, 1, 44, 45);  slice_scatter_default_387 = copy_396 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_5941: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_388, 1, 44, 45)
        copy_397: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5941, div_88);  slice_5941 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_397: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_388, copy_397, 1, 44, 45);  slice_scatter_default_388 = copy_397 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5955: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_389, 1, 44, 45)
        copy_398: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5955, sigmoid_44);  slice_5955 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_398: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_389, copy_398, 1, 44, 45);  slice_scatter_default_389 = copy_398 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5969: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_390, 1, 44, 45)
        copy_399: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5969, clamp_min_220);  slice_5969 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_399: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_390, copy_399, 1, 44, 45);  slice_scatter_default_390 = copy_399 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5983: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_391, 1, 44, 45)
        copy_400: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5983, exp_89);  slice_5983 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_400: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_391, copy_400, 1, 44, 45);  slice_scatter_default_391 = copy_400 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5997: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_392, 1, 44, 45)
        copy_401: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5997, clamp_min_224);  slice_5997 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_401: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_392, copy_401, 1, 44, 45);  slice_scatter_default_392 = copy_401 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_6011: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_393, 1, 44, 45)
        copy_402: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6011, add_353);  slice_6011 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_402: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_393, copy_402, 1, 44, 45);  slice_scatter_default_393 = copy_402 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6025: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_394, 1, 44, 45)
        copy_403: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6025, clamp_min_221);  slice_6025 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_403: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_394, copy_403, 1, 44, 45);  slice_scatter_default_394 = copy_403 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6039: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_395, 1, 44, 45)
        copy_404: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6039, add_352);  slice_6039 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_404: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_395, copy_404, 1, 44, 45);  slice_scatter_default_395 = copy_404 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_225: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_89, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_6050: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 45, 46)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_6053: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 45, 46)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_6056: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 45, 46)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_90: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_6050, clamp_min_225);  slice_6050 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_630: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_352, 0.95)
        mul_631: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_6053, 0.05);  slice_6053 = None
        add_360: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_630, mul_631);  mul_630 = mul_631 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_632: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_353, 0.95);  add_353 = None
        mul_633: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_90, 0.05)
        add_361: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_632, mul_633);  mul_632 = mul_633 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_180: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_90, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_634: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_221, 0.95);  clamp_min_221 = None
        mul_635: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_180, sub_180)
        mul_636: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_635, 0.05);  mul_635 = None
        add_362: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_634, mul_636);  mul_634 = mul_636 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_226: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_362, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_181: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_361, 1.5)
        mul_637: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_181, 4.0);  sub_181 = None
        sub_182: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_226, 0.1)
        mul_638: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_182, 2.0);  sub_182 = None
        add_363: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_637, mul_638);  mul_637 = mul_638 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_45: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_363);  add_363 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_639: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_45, 0.25)
        add_364: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_639, 0.01);  mul_639 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_365: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_224, add_364);  clamp_min_224 = add_364 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_366: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_365, clamp_min_225)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_227: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_366, 1e-06);  add_366 = None
        div_91: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_365, clamp_min_227);  clamp_min_227 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_640: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_360, slice_6056);  slice_6056 = None
        mul_641: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_640, sub_180);  mul_640 = sub_180 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_642: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_641, 0.02);  mul_641 = None
        add_367: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_44, mul_642);  clamp_max_44 = mul_642 = None
        clamp_min_228: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_367, -8.0)
        clamp_max_45: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_228, 8.0);  clamp_min_228 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_91: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_45)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_183: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_91)
        mul_643: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_183, add_365);  sub_183 = None
        clamp_min_229: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_643, 1e-06);  mul_643 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_6062: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_396, 1, 45, 46)
        copy_405: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6062, div_91);  slice_6062 = div_91 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_405: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_396, copy_405, 1, 45, 46);  slice_scatter_default_396 = copy_405 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_6076: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_397, 1, 45, 46)
        copy_406: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6076, div_90);  slice_6076 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_406: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_397, copy_406, 1, 45, 46);  slice_scatter_default_397 = copy_406 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_6090: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_398, 1, 45, 46)
        copy_407: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6090, sigmoid_45);  slice_6090 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_407: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_398, copy_407, 1, 45, 46);  slice_scatter_default_398 = copy_407 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_6104: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_399, 1, 45, 46)
        copy_408: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6104, clamp_min_225);  slice_6104 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_408: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_399, copy_408, 1, 45, 46);  slice_scatter_default_399 = copy_408 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_6118: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_400, 1, 45, 46)
        copy_409: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6118, exp_91);  slice_6118 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_409: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_400, copy_409, 1, 45, 46);  slice_scatter_default_400 = copy_409 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_6132: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_401, 1, 45, 46)
        copy_410: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6132, clamp_min_229);  slice_6132 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_410: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_401, copy_410, 1, 45, 46);  slice_scatter_default_401 = copy_410 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_6146: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_402, 1, 45, 46)
        copy_411: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6146, add_361);  slice_6146 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_411: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_402, copy_411, 1, 45, 46);  slice_scatter_default_402 = copy_411 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6160: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_403, 1, 45, 46)
        copy_412: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6160, clamp_min_226);  slice_6160 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_412: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_403, copy_412, 1, 45, 46);  slice_scatter_default_403 = copy_412 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6174: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_404, 1, 45, 46)
        copy_413: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6174, add_360);  slice_6174 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_413: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_404, copy_413, 1, 45, 46);  slice_scatter_default_404 = copy_413 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_230: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_91, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_6185: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 46, 47)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_6188: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 46, 47)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_6191: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 46, 47)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_92: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_6185, clamp_min_230);  slice_6185 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_644: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_360, 0.95)
        mul_645: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_6188, 0.05);  slice_6188 = None
        add_368: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_644, mul_645);  mul_644 = mul_645 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_646: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_361, 0.95);  add_361 = None
        mul_647: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_92, 0.05)
        add_369: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_646, mul_647);  mul_646 = mul_647 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_184: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_92, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_648: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_226, 0.95);  clamp_min_226 = None
        mul_649: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_184, sub_184)
        mul_650: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_649, 0.05);  mul_649 = None
        add_370: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_648, mul_650);  mul_648 = mul_650 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_231: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_370, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_185: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_369, 1.5)
        mul_651: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_185, 4.0);  sub_185 = None
        sub_186: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_231, 0.1)
        mul_652: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_186, 2.0);  sub_186 = None
        add_371: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_651, mul_652);  mul_651 = mul_652 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_46: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_371);  add_371 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_653: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_46, 0.25)
        add_372: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_653, 0.01);  mul_653 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_373: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_229, add_372);  clamp_min_229 = add_372 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_374: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_373, clamp_min_230)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_232: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_374, 1e-06);  add_374 = None
        div_93: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_373, clamp_min_232);  clamp_min_232 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_654: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_368, slice_6191);  slice_6191 = None
        mul_655: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_654, sub_184);  mul_654 = sub_184 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_656: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_655, 0.02);  mul_655 = None
        add_375: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_45, mul_656);  clamp_max_45 = mul_656 = None
        clamp_min_233: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_375, -8.0)
        clamp_max_46: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_233, 8.0);  clamp_min_233 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_93: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_46)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_187: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_93)
        mul_657: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_187, add_373);  sub_187 = None
        clamp_min_234: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_657, 1e-06);  mul_657 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_6197: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_405, 1, 46, 47)
        copy_414: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6197, div_93);  slice_6197 = div_93 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_414: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_405, copy_414, 1, 46, 47);  slice_scatter_default_405 = copy_414 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_6211: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_406, 1, 46, 47)
        copy_415: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6211, div_92);  slice_6211 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_415: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_406, copy_415, 1, 46, 47);  slice_scatter_default_406 = copy_415 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_6225: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_407, 1, 46, 47)
        copy_416: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6225, sigmoid_46);  slice_6225 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_416: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_407, copy_416, 1, 46, 47);  slice_scatter_default_407 = copy_416 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_6239: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_408, 1, 46, 47)
        copy_417: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6239, clamp_min_230);  slice_6239 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_417: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_408, copy_417, 1, 46, 47);  slice_scatter_default_408 = copy_417 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_6253: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_409, 1, 46, 47)
        copy_418: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6253, exp_93);  slice_6253 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_418: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_409, copy_418, 1, 46, 47);  slice_scatter_default_409 = copy_418 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_6267: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_410, 1, 46, 47)
        copy_419: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6267, clamp_min_234);  slice_6267 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_419: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_410, copy_419, 1, 46, 47);  slice_scatter_default_410 = copy_419 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_6281: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_411, 1, 46, 47)
        copy_420: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6281, add_369);  slice_6281 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_420: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_411, copy_420, 1, 46, 47);  slice_scatter_default_411 = copy_420 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6295: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_412, 1, 46, 47)
        copy_421: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6295, clamp_min_231);  slice_6295 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_421: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_412, copy_421, 1, 46, 47);  slice_scatter_default_412 = copy_421 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6309: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_413, 1, 46, 47)
        copy_422: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6309, add_368);  slice_6309 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_422: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_413, copy_422, 1, 46, 47);  slice_scatter_default_413 = copy_422 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_235: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_93, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_6320: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 47, 48)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_6323: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 47, 48)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_6326: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 47, 48)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_94: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_6320, clamp_min_235);  slice_6320 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_658: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_368, 0.95)
        mul_659: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_6323, 0.05);  slice_6323 = None
        add_376: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_658, mul_659);  mul_658 = mul_659 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_660: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_369, 0.95);  add_369 = None
        mul_661: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_94, 0.05)
        add_377: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_660, mul_661);  mul_660 = mul_661 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_188: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_94, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_662: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_231, 0.95);  clamp_min_231 = None
        mul_663: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_188, sub_188)
        mul_664: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_663, 0.05);  mul_663 = None
        add_378: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_662, mul_664);  mul_662 = mul_664 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_236: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_378, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_189: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_377, 1.5)
        mul_665: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_189, 4.0);  sub_189 = None
        sub_190: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_236, 0.1)
        mul_666: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_190, 2.0);  sub_190 = None
        add_379: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_665, mul_666);  mul_665 = mul_666 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_47: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_379);  add_379 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_667: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_47, 0.25)
        add_380: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_667, 0.01);  mul_667 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_381: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_234, add_380);  clamp_min_234 = add_380 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_382: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_381, clamp_min_235)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_237: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_382, 1e-06);  add_382 = None
        div_95: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_381, clamp_min_237);  clamp_min_237 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_668: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_376, slice_6326);  slice_6326 = None
        mul_669: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_668, sub_188);  mul_668 = sub_188 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_670: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_669, 0.02);  mul_669 = None
        add_383: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_46, mul_670);  clamp_max_46 = mul_670 = None
        clamp_min_238: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_383, -8.0)
        clamp_max_47: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_238, 8.0);  clamp_min_238 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_95: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_47)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_191: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_95)
        mul_671: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_191, add_381);  sub_191 = None
        clamp_min_239: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_671, 1e-06);  mul_671 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_6332: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_414, 1, 47, 48)
        copy_423: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6332, div_95);  slice_6332 = div_95 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_423: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_414, copy_423, 1, 47, 48);  slice_scatter_default_414 = copy_423 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_6346: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_415, 1, 47, 48)
        copy_424: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6346, div_94);  slice_6346 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_424: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_415, copy_424, 1, 47, 48);  slice_scatter_default_415 = copy_424 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_6360: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_416, 1, 47, 48)
        copy_425: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6360, sigmoid_47);  slice_6360 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_425: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_416, copy_425, 1, 47, 48);  slice_scatter_default_416 = copy_425 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_6374: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_417, 1, 47, 48)
        copy_426: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6374, clamp_min_235);  slice_6374 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_426: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_417, copy_426, 1, 47, 48);  slice_scatter_default_417 = copy_426 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_6388: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_418, 1, 47, 48)
        copy_427: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6388, exp_95);  slice_6388 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_427: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_418, copy_427, 1, 47, 48);  slice_scatter_default_418 = copy_427 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_6402: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_419, 1, 47, 48)
        copy_428: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6402, clamp_min_239);  slice_6402 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_428: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_419, copy_428, 1, 47, 48);  slice_scatter_default_419 = copy_428 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_6416: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_420, 1, 47, 48)
        copy_429: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6416, add_377);  slice_6416 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_429: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_420, copy_429, 1, 47, 48);  slice_scatter_default_420 = copy_429 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6430: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_421, 1, 47, 48)
        copy_430: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6430, clamp_min_236);  slice_6430 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_430: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_421, copy_430, 1, 47, 48);  slice_scatter_default_421 = copy_430 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6444: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_422, 1, 47, 48)
        copy_431: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6444, add_376);  slice_6444 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_431: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_422, copy_431, 1, 47, 48);  slice_scatter_default_422 = copy_431 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_240: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_95, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_6455: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 48, 49)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_6458: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 48, 49)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_6461: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 48, 49)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_96: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_6455, clamp_min_240);  slice_6455 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_672: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_376, 0.95)
        mul_673: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_6458, 0.05);  slice_6458 = None
        add_384: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_672, mul_673);  mul_672 = mul_673 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_674: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_377, 0.95);  add_377 = None
        mul_675: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_96, 0.05)
        add_385: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_674, mul_675);  mul_674 = mul_675 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_192: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_96, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_676: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_236, 0.95);  clamp_min_236 = None
        mul_677: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_192, sub_192)
        mul_678: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_677, 0.05);  mul_677 = None
        add_386: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_676, mul_678);  mul_676 = mul_678 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_241: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_386, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_193: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_385, 1.5)
        mul_679: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_193, 4.0);  sub_193 = None
        sub_194: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_241, 0.1)
        mul_680: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_194, 2.0);  sub_194 = None
        add_387: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_679, mul_680);  mul_679 = mul_680 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_48: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_387);  add_387 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_681: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_48, 0.25)
        add_388: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_681, 0.01);  mul_681 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_389: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_239, add_388);  clamp_min_239 = add_388 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_390: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_389, clamp_min_240)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_242: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_390, 1e-06);  add_390 = None
        div_97: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_389, clamp_min_242);  clamp_min_242 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_682: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_384, slice_6461);  slice_6461 = None
        mul_683: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_682, sub_192);  mul_682 = sub_192 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_684: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_683, 0.02);  mul_683 = None
        add_391: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_47, mul_684);  clamp_max_47 = mul_684 = None
        clamp_min_243: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_391, -8.0)
        clamp_max_48: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_243, 8.0);  clamp_min_243 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_97: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_48)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_195: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_97)
        mul_685: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_195, add_389);  sub_195 = None
        clamp_min_244: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_685, 1e-06);  mul_685 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_6467: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_423, 1, 48, 49)
        copy_432: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6467, div_97);  slice_6467 = div_97 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_432: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_423, copy_432, 1, 48, 49);  slice_scatter_default_423 = copy_432 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_6481: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_424, 1, 48, 49)
        copy_433: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6481, div_96);  slice_6481 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_433: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_424, copy_433, 1, 48, 49);  slice_scatter_default_424 = copy_433 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_6495: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_425, 1, 48, 49)
        copy_434: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6495, sigmoid_48);  slice_6495 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_434: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_425, copy_434, 1, 48, 49);  slice_scatter_default_425 = copy_434 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_6509: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_426, 1, 48, 49)
        copy_435: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6509, clamp_min_240);  slice_6509 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_435: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_426, copy_435, 1, 48, 49);  slice_scatter_default_426 = copy_435 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_6523: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_427, 1, 48, 49)
        copy_436: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6523, exp_97);  slice_6523 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_436: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_427, copy_436, 1, 48, 49);  slice_scatter_default_427 = copy_436 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_6537: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_428, 1, 48, 49)
        copy_437: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6537, clamp_min_244);  slice_6537 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_437: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_428, copy_437, 1, 48, 49);  slice_scatter_default_428 = copy_437 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_6551: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_429, 1, 48, 49)
        copy_438: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6551, add_385);  slice_6551 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_438: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_429, copy_438, 1, 48, 49);  slice_scatter_default_429 = copy_438 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6565: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_430, 1, 48, 49)
        copy_439: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6565, clamp_min_241);  slice_6565 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_439: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_430, copy_439, 1, 48, 49);  slice_scatter_default_430 = copy_439 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6579: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_431, 1, 48, 49)
        copy_440: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6579, add_384);  slice_6579 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_440: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_431, copy_440, 1, 48, 49);  slice_scatter_default_431 = copy_440 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_245: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_97, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_6590: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 49, 50)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_6593: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 49, 50)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_6596: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 49, 50)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_98: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_6590, clamp_min_245);  slice_6590 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_686: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_384, 0.95)
        mul_687: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_6593, 0.05);  slice_6593 = None
        add_392: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_686, mul_687);  mul_686 = mul_687 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_688: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_385, 0.95);  add_385 = None
        mul_689: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_98, 0.05)
        add_393: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_688, mul_689);  mul_688 = mul_689 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_196: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_98, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_690: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_241, 0.95);  clamp_min_241 = None
        mul_691: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_196, sub_196)
        mul_692: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_691, 0.05);  mul_691 = None
        add_394: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_690, mul_692);  mul_690 = mul_692 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_246: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_394, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_197: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_393, 1.5)
        mul_693: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_197, 4.0);  sub_197 = None
        sub_198: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_246, 0.1)
        mul_694: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_198, 2.0);  sub_198 = None
        add_395: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_693, mul_694);  mul_693 = mul_694 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_49: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_395);  add_395 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_695: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_49, 0.25)
        add_396: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_695, 0.01);  mul_695 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_397: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_244, add_396);  clamp_min_244 = add_396 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_398: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_397, clamp_min_245)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_247: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_398, 1e-06);  add_398 = None
        div_99: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_397, clamp_min_247);  clamp_min_247 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_696: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_392, slice_6596);  slice_6596 = None
        mul_697: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_696, sub_196);  mul_696 = sub_196 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_698: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_697, 0.02);  mul_697 = None
        add_399: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_48, mul_698);  clamp_max_48 = mul_698 = None
        clamp_min_248: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_399, -8.0)
        clamp_max_49: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_248, 8.0);  clamp_min_248 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_99: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_49)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_199: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_99)
        mul_699: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_199, add_397);  sub_199 = None
        clamp_min_249: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_699, 1e-06);  mul_699 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_6602: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_432, 1, 49, 50)
        copy_441: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6602, div_99);  slice_6602 = div_99 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_441: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_432, copy_441, 1, 49, 50);  slice_scatter_default_432 = copy_441 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_6616: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_433, 1, 49, 50)
        copy_442: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6616, div_98);  slice_6616 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_442: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_433, copy_442, 1, 49, 50);  slice_scatter_default_433 = copy_442 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_6630: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_434, 1, 49, 50)
        copy_443: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6630, sigmoid_49);  slice_6630 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_443: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_434, copy_443, 1, 49, 50);  slice_scatter_default_434 = copy_443 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_6644: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_435, 1, 49, 50)
        copy_444: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6644, clamp_min_245);  slice_6644 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_444: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_435, copy_444, 1, 49, 50);  slice_scatter_default_435 = copy_444 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_6658: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_436, 1, 49, 50)
        copy_445: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6658, exp_99);  slice_6658 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_445: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_436, copy_445, 1, 49, 50);  slice_scatter_default_436 = copy_445 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_6672: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_437, 1, 49, 50)
        copy_446: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6672, clamp_min_249);  slice_6672 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_446: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_437, copy_446, 1, 49, 50);  slice_scatter_default_437 = copy_446 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_6686: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_438, 1, 49, 50)
        copy_447: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6686, add_393);  slice_6686 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_447: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_438, copy_447, 1, 49, 50);  slice_scatter_default_438 = copy_447 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6700: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_439, 1, 49, 50)
        copy_448: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6700, clamp_min_246);  slice_6700 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_448: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_439, copy_448, 1, 49, 50);  slice_scatter_default_439 = copy_448 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6714: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_440, 1, 49, 50)
        copy_449: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6714, add_392);  slice_6714 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_449: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_440, copy_449, 1, 49, 50);  slice_scatter_default_440 = copy_449 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_250: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_99, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_6725: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 50, 51)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_6728: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 50, 51)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_6731: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 50, 51)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_100: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_6725, clamp_min_250);  slice_6725 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_700: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_392, 0.95)
        mul_701: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_6728, 0.05);  slice_6728 = None
        add_400: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_700, mul_701);  mul_700 = mul_701 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_702: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_393, 0.95);  add_393 = None
        mul_703: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_100, 0.05)
        add_401: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_702, mul_703);  mul_702 = mul_703 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_200: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_100, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_704: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_246, 0.95);  clamp_min_246 = None
        mul_705: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_200, sub_200)
        mul_706: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_705, 0.05);  mul_705 = None
        add_402: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_704, mul_706);  mul_704 = mul_706 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_251: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_402, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_201: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_401, 1.5)
        mul_707: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_201, 4.0);  sub_201 = None
        sub_202: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_251, 0.1)
        mul_708: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_202, 2.0);  sub_202 = None
        add_403: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_707, mul_708);  mul_707 = mul_708 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_50: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_403);  add_403 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_709: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_50, 0.25)
        add_404: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_709, 0.01);  mul_709 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_405: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_249, add_404);  clamp_min_249 = add_404 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_406: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_405, clamp_min_250)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_252: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_406, 1e-06);  add_406 = None
        div_101: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_405, clamp_min_252);  clamp_min_252 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_710: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_400, slice_6731);  slice_6731 = None
        mul_711: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_710, sub_200);  mul_710 = sub_200 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_712: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_711, 0.02);  mul_711 = None
        add_407: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_49, mul_712);  clamp_max_49 = mul_712 = None
        clamp_min_253: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_407, -8.0)
        clamp_max_50: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_253, 8.0);  clamp_min_253 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_101: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_50)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_203: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_101)
        mul_713: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_203, add_405);  sub_203 = None
        clamp_min_254: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_713, 1e-06);  mul_713 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_6737: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_441, 1, 50, 51)
        copy_450: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6737, div_101);  slice_6737 = div_101 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_450: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_441, copy_450, 1, 50, 51);  slice_scatter_default_441 = copy_450 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_6751: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_442, 1, 50, 51)
        copy_451: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6751, div_100);  slice_6751 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_451: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_442, copy_451, 1, 50, 51);  slice_scatter_default_442 = copy_451 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_6765: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_443, 1, 50, 51)
        copy_452: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6765, sigmoid_50);  slice_6765 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_452: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_443, copy_452, 1, 50, 51);  slice_scatter_default_443 = copy_452 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_6779: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_444, 1, 50, 51)
        copy_453: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6779, clamp_min_250);  slice_6779 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_453: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_444, copy_453, 1, 50, 51);  slice_scatter_default_444 = copy_453 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_6793: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_445, 1, 50, 51)
        copy_454: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6793, exp_101);  slice_6793 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_454: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_445, copy_454, 1, 50, 51);  slice_scatter_default_445 = copy_454 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_6807: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_446, 1, 50, 51)
        copy_455: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6807, clamp_min_254);  slice_6807 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_455: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_446, copy_455, 1, 50, 51);  slice_scatter_default_446 = copy_455 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_6821: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_447, 1, 50, 51)
        copy_456: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6821, add_401);  slice_6821 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_456: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_447, copy_456, 1, 50, 51);  slice_scatter_default_447 = copy_456 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6835: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_448, 1, 50, 51)
        copy_457: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6835, clamp_min_251);  slice_6835 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_457: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_448, copy_457, 1, 50, 51);  slice_scatter_default_448 = copy_457 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6849: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_449, 1, 50, 51)
        copy_458: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6849, add_400);  slice_6849 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_458: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_449, copy_458, 1, 50, 51);  slice_scatter_default_449 = copy_458 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_255: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_101, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_6860: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 51, 52)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_6863: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 51, 52)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_6866: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 51, 52)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_102: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_6860, clamp_min_255);  slice_6860 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_714: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_400, 0.95)
        mul_715: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_6863, 0.05);  slice_6863 = None
        add_408: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_714, mul_715);  mul_714 = mul_715 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_716: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_401, 0.95);  add_401 = None
        mul_717: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_102, 0.05)
        add_409: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_716, mul_717);  mul_716 = mul_717 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_204: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_102, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_718: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_251, 0.95);  clamp_min_251 = None
        mul_719: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_204, sub_204)
        mul_720: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_719, 0.05);  mul_719 = None
        add_410: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_718, mul_720);  mul_718 = mul_720 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_256: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_410, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_205: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_409, 1.5)
        mul_721: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_205, 4.0);  sub_205 = None
        sub_206: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_256, 0.1)
        mul_722: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_206, 2.0);  sub_206 = None
        add_411: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_721, mul_722);  mul_721 = mul_722 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_51: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_411);  add_411 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_723: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_51, 0.25)
        add_412: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_723, 0.01);  mul_723 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_413: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_254, add_412);  clamp_min_254 = add_412 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_414: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_413, clamp_min_255)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_257: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_414, 1e-06);  add_414 = None
        div_103: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_413, clamp_min_257);  clamp_min_257 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_724: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_408, slice_6866);  slice_6866 = None
        mul_725: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_724, sub_204);  mul_724 = sub_204 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_726: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_725, 0.02);  mul_725 = None
        add_415: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_50, mul_726);  clamp_max_50 = mul_726 = None
        clamp_min_258: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_415, -8.0)
        clamp_max_51: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_258, 8.0);  clamp_min_258 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_103: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_51)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_207: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_103)
        mul_727: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_207, add_413);  sub_207 = None
        clamp_min_259: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_727, 1e-06);  mul_727 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_6872: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_450, 1, 51, 52)
        copy_459: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6872, div_103);  slice_6872 = div_103 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_459: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_450, copy_459, 1, 51, 52);  slice_scatter_default_450 = copy_459 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_6886: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_451, 1, 51, 52)
        copy_460: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6886, div_102);  slice_6886 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_460: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_451, copy_460, 1, 51, 52);  slice_scatter_default_451 = copy_460 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_6900: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_452, 1, 51, 52)
        copy_461: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6900, sigmoid_51);  slice_6900 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_461: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_452, copy_461, 1, 51, 52);  slice_scatter_default_452 = copy_461 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_6914: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_453, 1, 51, 52)
        copy_462: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6914, clamp_min_255);  slice_6914 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_462: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_453, copy_462, 1, 51, 52);  slice_scatter_default_453 = copy_462 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_6928: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_454, 1, 51, 52)
        copy_463: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6928, exp_103);  slice_6928 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_463: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_454, copy_463, 1, 51, 52);  slice_scatter_default_454 = copy_463 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_6942: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_455, 1, 51, 52)
        copy_464: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6942, clamp_min_259);  slice_6942 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_464: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_455, copy_464, 1, 51, 52);  slice_scatter_default_455 = copy_464 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_6956: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_456, 1, 51, 52)
        copy_465: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6956, add_409);  slice_6956 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_465: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_456, copy_465, 1, 51, 52);  slice_scatter_default_456 = copy_465 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6970: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_457, 1, 51, 52)
        copy_466: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6970, clamp_min_256);  slice_6970 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_466: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_457, copy_466, 1, 51, 52);  slice_scatter_default_457 = copy_466 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6984: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_458, 1, 51, 52)
        copy_467: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6984, add_408);  slice_6984 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_467: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_458, copy_467, 1, 51, 52);  slice_scatter_default_458 = copy_467 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_260: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_103, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_6995: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 52, 53)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_6998: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 52, 53)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_7001: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 52, 53)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_104: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_6995, clamp_min_260);  slice_6995 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_728: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_408, 0.95)
        mul_729: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_6998, 0.05);  slice_6998 = None
        add_416: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_728, mul_729);  mul_728 = mul_729 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_730: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_409, 0.95);  add_409 = None
        mul_731: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_104, 0.05)
        add_417: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_730, mul_731);  mul_730 = mul_731 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_208: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_104, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_732: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_256, 0.95);  clamp_min_256 = None
        mul_733: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_208, sub_208)
        mul_734: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_733, 0.05);  mul_733 = None
        add_418: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_732, mul_734);  mul_732 = mul_734 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_261: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_418, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_209: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_417, 1.5)
        mul_735: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_209, 4.0);  sub_209 = None
        sub_210: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_261, 0.1)
        mul_736: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_210, 2.0);  sub_210 = None
        add_419: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_735, mul_736);  mul_735 = mul_736 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_52: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_419);  add_419 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_737: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_52, 0.25)
        add_420: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_737, 0.01);  mul_737 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_421: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_259, add_420);  clamp_min_259 = add_420 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_422: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_421, clamp_min_260)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_262: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_422, 1e-06);  add_422 = None
        div_105: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_421, clamp_min_262);  clamp_min_262 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_738: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_416, slice_7001);  slice_7001 = None
        mul_739: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_738, sub_208);  mul_738 = sub_208 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_740: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_739, 0.02);  mul_739 = None
        add_423: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_51, mul_740);  clamp_max_51 = mul_740 = None
        clamp_min_263: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_423, -8.0)
        clamp_max_52: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_263, 8.0);  clamp_min_263 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_105: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_52)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_211: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_105)
        mul_741: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_211, add_421);  sub_211 = None
        clamp_min_264: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_741, 1e-06);  mul_741 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_7007: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_459, 1, 52, 53)
        copy_468: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7007, div_105);  slice_7007 = div_105 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_468: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_459, copy_468, 1, 52, 53);  slice_scatter_default_459 = copy_468 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_7021: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_460, 1, 52, 53)
        copy_469: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7021, div_104);  slice_7021 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_469: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_460, copy_469, 1, 52, 53);  slice_scatter_default_460 = copy_469 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_7035: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_461, 1, 52, 53)
        copy_470: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7035, sigmoid_52);  slice_7035 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_470: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_461, copy_470, 1, 52, 53);  slice_scatter_default_461 = copy_470 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_7049: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_462, 1, 52, 53)
        copy_471: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7049, clamp_min_260);  slice_7049 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_471: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_462, copy_471, 1, 52, 53);  slice_scatter_default_462 = copy_471 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_7063: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_463, 1, 52, 53)
        copy_472: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7063, exp_105);  slice_7063 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_472: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_463, copy_472, 1, 52, 53);  slice_scatter_default_463 = copy_472 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_7077: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_464, 1, 52, 53)
        copy_473: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7077, clamp_min_264);  slice_7077 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_473: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_464, copy_473, 1, 52, 53);  slice_scatter_default_464 = copy_473 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_7091: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_465, 1, 52, 53)
        copy_474: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7091, add_417);  slice_7091 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_474: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_465, copy_474, 1, 52, 53);  slice_scatter_default_465 = copy_474 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_7105: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_466, 1, 52, 53)
        copy_475: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7105, clamp_min_261);  slice_7105 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_475: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_466, copy_475, 1, 52, 53);  slice_scatter_default_466 = copy_475 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_7119: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_467, 1, 52, 53)
        copy_476: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7119, add_416);  slice_7119 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_476: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_467, copy_476, 1, 52, 53);  slice_scatter_default_467 = copy_476 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_265: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_105, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_7130: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 53, 54)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_7133: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 53, 54)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_7136: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 53, 54)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_106: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_7130, clamp_min_265);  slice_7130 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_742: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_416, 0.95)
        mul_743: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_7133, 0.05);  slice_7133 = None
        add_424: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_742, mul_743);  mul_742 = mul_743 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_744: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_417, 0.95);  add_417 = None
        mul_745: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_106, 0.05)
        add_425: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_744, mul_745);  mul_744 = mul_745 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_212: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_106, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_746: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_261, 0.95);  clamp_min_261 = None
        mul_747: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_212, sub_212)
        mul_748: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_747, 0.05);  mul_747 = None
        add_426: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_746, mul_748);  mul_746 = mul_748 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_266: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_426, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_213: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_425, 1.5)
        mul_749: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_213, 4.0);  sub_213 = None
        sub_214: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_266, 0.1)
        mul_750: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_214, 2.0);  sub_214 = None
        add_427: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_749, mul_750);  mul_749 = mul_750 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_53: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_427);  add_427 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_751: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_53, 0.25)
        add_428: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_751, 0.01);  mul_751 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_429: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_264, add_428);  clamp_min_264 = add_428 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_430: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_429, clamp_min_265)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_267: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_430, 1e-06);  add_430 = None
        div_107: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_429, clamp_min_267);  clamp_min_267 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_752: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_424, slice_7136);  slice_7136 = None
        mul_753: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_752, sub_212);  mul_752 = sub_212 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_754: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_753, 0.02);  mul_753 = None
        add_431: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_52, mul_754);  clamp_max_52 = mul_754 = None
        clamp_min_268: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_431, -8.0)
        clamp_max_53: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_268, 8.0);  clamp_min_268 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_107: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_53)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_215: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_107)
        mul_755: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_215, add_429);  sub_215 = None
        clamp_min_269: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_755, 1e-06);  mul_755 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_7142: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_468, 1, 53, 54)
        copy_477: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7142, div_107);  slice_7142 = div_107 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_477: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_468, copy_477, 1, 53, 54);  slice_scatter_default_468 = copy_477 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_7156: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_469, 1, 53, 54)
        copy_478: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7156, div_106);  slice_7156 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_478: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_469, copy_478, 1, 53, 54);  slice_scatter_default_469 = copy_478 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_7170: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_470, 1, 53, 54)
        copy_479: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7170, sigmoid_53);  slice_7170 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_479: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_470, copy_479, 1, 53, 54);  slice_scatter_default_470 = copy_479 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_7184: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_471, 1, 53, 54)
        copy_480: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7184, clamp_min_265);  slice_7184 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_480: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_471, copy_480, 1, 53, 54);  slice_scatter_default_471 = copy_480 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_7198: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_472, 1, 53, 54)
        copy_481: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7198, exp_107);  slice_7198 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_481: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_472, copy_481, 1, 53, 54);  slice_scatter_default_472 = copy_481 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_7212: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_473, 1, 53, 54)
        copy_482: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7212, clamp_min_269);  slice_7212 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_482: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_473, copy_482, 1, 53, 54);  slice_scatter_default_473 = copy_482 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_7226: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_474, 1, 53, 54)
        copy_483: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7226, add_425);  slice_7226 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_483: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_474, copy_483, 1, 53, 54);  slice_scatter_default_474 = copy_483 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_7240: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_475, 1, 53, 54)
        copy_484: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7240, clamp_min_266);  slice_7240 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_484: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_475, copy_484, 1, 53, 54);  slice_scatter_default_475 = copy_484 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_7254: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_476, 1, 53, 54)
        copy_485: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7254, add_424);  slice_7254 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_485: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_476, copy_485, 1, 53, 54);  slice_scatter_default_476 = copy_485 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_270: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_107, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_7265: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 54, 55)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_7268: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 54, 55)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_7271: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 54, 55)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_108: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_7265, clamp_min_270);  slice_7265 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_756: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_424, 0.95)
        mul_757: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_7268, 0.05);  slice_7268 = None
        add_432: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_756, mul_757);  mul_756 = mul_757 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_758: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_425, 0.95);  add_425 = None
        mul_759: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_108, 0.05)
        add_433: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_758, mul_759);  mul_758 = mul_759 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_216: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_108, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_760: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_266, 0.95);  clamp_min_266 = None
        mul_761: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_216, sub_216)
        mul_762: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_761, 0.05);  mul_761 = None
        add_434: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_760, mul_762);  mul_760 = mul_762 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_271: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_434, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_217: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_433, 1.5)
        mul_763: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_217, 4.0);  sub_217 = None
        sub_218: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_271, 0.1)
        mul_764: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_218, 2.0);  sub_218 = None
        add_435: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_763, mul_764);  mul_763 = mul_764 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_54: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_435);  add_435 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_765: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_54, 0.25)
        add_436: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_765, 0.01);  mul_765 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_437: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_269, add_436);  clamp_min_269 = add_436 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_438: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_437, clamp_min_270)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_272: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_438, 1e-06);  add_438 = None
        div_109: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_437, clamp_min_272);  clamp_min_272 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_766: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_432, slice_7271);  slice_7271 = None
        mul_767: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_766, sub_216);  mul_766 = sub_216 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_768: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_767, 0.02);  mul_767 = None
        add_439: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_53, mul_768);  clamp_max_53 = mul_768 = None
        clamp_min_273: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_439, -8.0)
        clamp_max_54: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_273, 8.0);  clamp_min_273 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_109: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_54)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_219: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_109)
        mul_769: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_219, add_437);  sub_219 = None
        clamp_min_274: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_769, 1e-06);  mul_769 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_7277: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_477, 1, 54, 55)
        copy_486: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7277, div_109);  slice_7277 = div_109 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_486: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_477, copy_486, 1, 54, 55);  slice_scatter_default_477 = copy_486 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_7291: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_478, 1, 54, 55)
        copy_487: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7291, div_108);  slice_7291 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_487: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_478, copy_487, 1, 54, 55);  slice_scatter_default_478 = copy_487 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_7305: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_479, 1, 54, 55)
        copy_488: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7305, sigmoid_54);  slice_7305 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_488: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_479, copy_488, 1, 54, 55);  slice_scatter_default_479 = copy_488 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_7319: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_480, 1, 54, 55)
        copy_489: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7319, clamp_min_270);  slice_7319 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_489: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_480, copy_489, 1, 54, 55);  slice_scatter_default_480 = copy_489 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_7333: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_481, 1, 54, 55)
        copy_490: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7333, exp_109);  slice_7333 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_490: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_481, copy_490, 1, 54, 55);  slice_scatter_default_481 = copy_490 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_7347: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_482, 1, 54, 55)
        copy_491: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7347, clamp_min_274);  slice_7347 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_491: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_482, copy_491, 1, 54, 55);  slice_scatter_default_482 = copy_491 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_7361: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_483, 1, 54, 55)
        copy_492: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7361, add_433);  slice_7361 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_492: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_483, copy_492, 1, 54, 55);  slice_scatter_default_483 = copy_492 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_7375: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_484, 1, 54, 55)
        copy_493: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7375, clamp_min_271);  slice_7375 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_493: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_484, copy_493, 1, 54, 55);  slice_scatter_default_484 = copy_493 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_7389: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_485, 1, 54, 55)
        copy_494: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7389, add_432);  slice_7389 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_494: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_485, copy_494, 1, 54, 55);  slice_scatter_default_485 = copy_494 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_275: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_109, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_7400: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 55, 56)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_7403: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 55, 56)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_7406: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 55, 56)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_110: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_7400, clamp_min_275);  slice_7400 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_770: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_432, 0.95)
        mul_771: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_7403, 0.05);  slice_7403 = None
        add_440: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_770, mul_771);  mul_770 = mul_771 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_772: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_433, 0.95);  add_433 = None
        mul_773: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_110, 0.05)
        add_441: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_772, mul_773);  mul_772 = mul_773 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_220: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_110, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_774: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_271, 0.95);  clamp_min_271 = None
        mul_775: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_220, sub_220)
        mul_776: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_775, 0.05);  mul_775 = None
        add_442: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_774, mul_776);  mul_774 = mul_776 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_276: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_442, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_221: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_441, 1.5)
        mul_777: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_221, 4.0);  sub_221 = None
        sub_222: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_276, 0.1)
        mul_778: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_222, 2.0);  sub_222 = None
        add_443: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_777, mul_778);  mul_777 = mul_778 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_55: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_443);  add_443 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_779: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_55, 0.25)
        add_444: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_779, 0.01);  mul_779 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_445: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_274, add_444);  clamp_min_274 = add_444 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_446: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_445, clamp_min_275)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_277: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_446, 1e-06);  add_446 = None
        div_111: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_445, clamp_min_277);  clamp_min_277 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_780: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_440, slice_7406);  slice_7406 = None
        mul_781: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_780, sub_220);  mul_780 = sub_220 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_782: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_781, 0.02);  mul_781 = None
        add_447: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_54, mul_782);  clamp_max_54 = mul_782 = None
        clamp_min_278: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_447, -8.0)
        clamp_max_55: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_278, 8.0);  clamp_min_278 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_111: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_55)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_223: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_111)
        mul_783: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_223, add_445);  sub_223 = None
        clamp_min_279: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_783, 1e-06);  mul_783 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_7412: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_486, 1, 55, 56)
        copy_495: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7412, div_111);  slice_7412 = div_111 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_495: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_486, copy_495, 1, 55, 56);  slice_scatter_default_486 = copy_495 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_7426: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_487, 1, 55, 56)
        copy_496: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7426, div_110);  slice_7426 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_496: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_487, copy_496, 1, 55, 56);  slice_scatter_default_487 = copy_496 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_7440: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_488, 1, 55, 56)
        copy_497: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7440, sigmoid_55);  slice_7440 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_497: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_488, copy_497, 1, 55, 56);  slice_scatter_default_488 = copy_497 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_7454: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_489, 1, 55, 56)
        copy_498: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7454, clamp_min_275);  slice_7454 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_498: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_489, copy_498, 1, 55, 56);  slice_scatter_default_489 = copy_498 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_7468: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_490, 1, 55, 56)
        copy_499: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7468, exp_111);  slice_7468 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_499: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_490, copy_499, 1, 55, 56);  slice_scatter_default_490 = copy_499 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_7482: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_491, 1, 55, 56)
        copy_500: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7482, clamp_min_279);  slice_7482 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_500: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_491, copy_500, 1, 55, 56);  slice_scatter_default_491 = copy_500 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_7496: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_492, 1, 55, 56)
        copy_501: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7496, add_441);  slice_7496 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_501: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_492, copy_501, 1, 55, 56);  slice_scatter_default_492 = copy_501 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_7510: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_493, 1, 55, 56)
        copy_502: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7510, clamp_min_276);  slice_7510 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_502: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_493, copy_502, 1, 55, 56);  slice_scatter_default_493 = copy_502 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_7524: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_494, 1, 55, 56)
        copy_503: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7524, add_440);  slice_7524 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_503: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_494, copy_503, 1, 55, 56);  slice_scatter_default_494 = copy_503 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_280: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_111, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_7535: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 56, 57)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_7538: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 56, 57)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_7541: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 56, 57)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_112: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_7535, clamp_min_280);  slice_7535 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_784: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_440, 0.95)
        mul_785: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_7538, 0.05);  slice_7538 = None
        add_448: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_784, mul_785);  mul_784 = mul_785 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_786: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_441, 0.95);  add_441 = None
        mul_787: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_112, 0.05)
        add_449: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_786, mul_787);  mul_786 = mul_787 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_224: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_112, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_788: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_276, 0.95);  clamp_min_276 = None
        mul_789: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_224, sub_224)
        mul_790: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_789, 0.05);  mul_789 = None
        add_450: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_788, mul_790);  mul_788 = mul_790 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_281: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_450, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_225: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_449, 1.5)
        mul_791: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_225, 4.0);  sub_225 = None
        sub_226: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_281, 0.1)
        mul_792: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_226, 2.0);  sub_226 = None
        add_451: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_791, mul_792);  mul_791 = mul_792 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_56: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_451);  add_451 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_793: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_56, 0.25)
        add_452: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_793, 0.01);  mul_793 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_453: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_279, add_452);  clamp_min_279 = add_452 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_454: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_453, clamp_min_280)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_282: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_454, 1e-06);  add_454 = None
        div_113: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_453, clamp_min_282);  clamp_min_282 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_794: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_448, slice_7541);  slice_7541 = None
        mul_795: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_794, sub_224);  mul_794 = sub_224 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_796: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_795, 0.02);  mul_795 = None
        add_455: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_55, mul_796);  clamp_max_55 = mul_796 = None
        clamp_min_283: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_455, -8.0)
        clamp_max_56: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_283, 8.0);  clamp_min_283 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_113: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_56)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_227: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_113)
        mul_797: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_227, add_453);  sub_227 = None
        clamp_min_284: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_797, 1e-06);  mul_797 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_7547: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_495, 1, 56, 57)
        copy_504: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7547, div_113);  slice_7547 = div_113 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_504: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_495, copy_504, 1, 56, 57);  slice_scatter_default_495 = copy_504 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_7561: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_496, 1, 56, 57)
        copy_505: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7561, div_112);  slice_7561 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_505: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_496, copy_505, 1, 56, 57);  slice_scatter_default_496 = copy_505 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_7575: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_497, 1, 56, 57)
        copy_506: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7575, sigmoid_56);  slice_7575 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_506: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_497, copy_506, 1, 56, 57);  slice_scatter_default_497 = copy_506 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_7589: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_498, 1, 56, 57)
        copy_507: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7589, clamp_min_280);  slice_7589 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_507: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_498, copy_507, 1, 56, 57);  slice_scatter_default_498 = copy_507 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_7603: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_499, 1, 56, 57)
        copy_508: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7603, exp_113);  slice_7603 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_508: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_499, copy_508, 1, 56, 57);  slice_scatter_default_499 = copy_508 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_7617: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_500, 1, 56, 57)
        copy_509: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7617, clamp_min_284);  slice_7617 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_509: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_500, copy_509, 1, 56, 57);  slice_scatter_default_500 = copy_509 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_7631: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_501, 1, 56, 57)
        copy_510: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7631, add_449);  slice_7631 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_510: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_501, copy_510, 1, 56, 57);  slice_scatter_default_501 = copy_510 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_7645: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_502, 1, 56, 57)
        copy_511: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7645, clamp_min_281);  slice_7645 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_511: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_502, copy_511, 1, 56, 57);  slice_scatter_default_502 = copy_511 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_7659: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_503, 1, 56, 57)
        copy_512: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7659, add_448);  slice_7659 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_512: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_503, copy_512, 1, 56, 57);  slice_scatter_default_503 = copy_512 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_285: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_113, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_7670: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 57, 58)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_7673: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 57, 58)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_7676: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 57, 58)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_114: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_7670, clamp_min_285);  slice_7670 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_798: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_448, 0.95)
        mul_799: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_7673, 0.05);  slice_7673 = None
        add_456: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_798, mul_799);  mul_798 = mul_799 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_800: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_449, 0.95);  add_449 = None
        mul_801: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_114, 0.05)
        add_457: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_800, mul_801);  mul_800 = mul_801 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_228: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_114, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_802: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_281, 0.95);  clamp_min_281 = None
        mul_803: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_228, sub_228)
        mul_804: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_803, 0.05);  mul_803 = None
        add_458: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_802, mul_804);  mul_802 = mul_804 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_286: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_458, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_229: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_457, 1.5)
        mul_805: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_229, 4.0);  sub_229 = None
        sub_230: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_286, 0.1)
        mul_806: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_230, 2.0);  sub_230 = None
        add_459: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_805, mul_806);  mul_805 = mul_806 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_57: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_459);  add_459 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_807: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_57, 0.25)
        add_460: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_807, 0.01);  mul_807 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_461: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_284, add_460);  clamp_min_284 = add_460 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_462: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_461, clamp_min_285)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_287: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_462, 1e-06);  add_462 = None
        div_115: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_461, clamp_min_287);  clamp_min_287 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_808: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_456, slice_7676);  slice_7676 = None
        mul_809: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_808, sub_228);  mul_808 = sub_228 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_810: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_809, 0.02);  mul_809 = None
        add_463: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_56, mul_810);  clamp_max_56 = mul_810 = None
        clamp_min_288: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_463, -8.0)
        clamp_max_57: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_288, 8.0);  clamp_min_288 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_115: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_57)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_231: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_115)
        mul_811: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_231, add_461);  sub_231 = None
        clamp_min_289: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_811, 1e-06);  mul_811 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_7682: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_504, 1, 57, 58)
        copy_513: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7682, div_115);  slice_7682 = div_115 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_513: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_504, copy_513, 1, 57, 58);  slice_scatter_default_504 = copy_513 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_7696: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_505, 1, 57, 58)
        copy_514: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7696, div_114);  slice_7696 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_514: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_505, copy_514, 1, 57, 58);  slice_scatter_default_505 = copy_514 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_7710: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_506, 1, 57, 58)
        copy_515: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7710, sigmoid_57);  slice_7710 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_515: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_506, copy_515, 1, 57, 58);  slice_scatter_default_506 = copy_515 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_7724: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_507, 1, 57, 58)
        copy_516: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7724, clamp_min_285);  slice_7724 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_516: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_507, copy_516, 1, 57, 58);  slice_scatter_default_507 = copy_516 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_7738: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_508, 1, 57, 58)
        copy_517: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7738, exp_115);  slice_7738 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_517: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_508, copy_517, 1, 57, 58);  slice_scatter_default_508 = copy_517 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_7752: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_509, 1, 57, 58)
        copy_518: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7752, clamp_min_289);  slice_7752 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_518: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_509, copy_518, 1, 57, 58);  slice_scatter_default_509 = copy_518 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_7766: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_510, 1, 57, 58)
        copy_519: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7766, add_457);  slice_7766 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_519: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_510, copy_519, 1, 57, 58);  slice_scatter_default_510 = copy_519 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_7780: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_511, 1, 57, 58)
        copy_520: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7780, clamp_min_286);  slice_7780 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_520: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_511, copy_520, 1, 57, 58);  slice_scatter_default_511 = copy_520 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_7794: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_512, 1, 57, 58)
        copy_521: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7794, add_456);  slice_7794 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_521: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_512, copy_521, 1, 57, 58);  slice_scatter_default_512 = copy_521 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_290: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_115, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_7805: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 58, 59)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_7808: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 58, 59)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_7811: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 58, 59)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_116: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_7805, clamp_min_290);  slice_7805 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_812: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_456, 0.95)
        mul_813: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_7808, 0.05);  slice_7808 = None
        add_464: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_812, mul_813);  mul_812 = mul_813 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_814: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_457, 0.95);  add_457 = None
        mul_815: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_116, 0.05)
        add_465: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_814, mul_815);  mul_814 = mul_815 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_232: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_116, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_816: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_286, 0.95);  clamp_min_286 = None
        mul_817: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_232, sub_232)
        mul_818: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_817, 0.05);  mul_817 = None
        add_466: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_816, mul_818);  mul_816 = mul_818 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_291: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_466, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_233: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_465, 1.5)
        mul_819: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_233, 4.0);  sub_233 = None
        sub_234: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_291, 0.1)
        mul_820: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_234, 2.0);  sub_234 = None
        add_467: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_819, mul_820);  mul_819 = mul_820 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_58: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_467);  add_467 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_821: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_58, 0.25)
        add_468: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_821, 0.01);  mul_821 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_469: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_289, add_468);  clamp_min_289 = add_468 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_470: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_469, clamp_min_290)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_292: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_470, 1e-06);  add_470 = None
        div_117: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_469, clamp_min_292);  clamp_min_292 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_822: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_464, slice_7811);  slice_7811 = None
        mul_823: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_822, sub_232);  mul_822 = sub_232 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_824: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_823, 0.02);  mul_823 = None
        add_471: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_57, mul_824);  clamp_max_57 = mul_824 = None
        clamp_min_293: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_471, -8.0)
        clamp_max_58: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_293, 8.0);  clamp_min_293 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_117: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_58)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_235: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_117)
        mul_825: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_235, add_469);  sub_235 = None
        clamp_min_294: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_825, 1e-06);  mul_825 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_7817: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_513, 1, 58, 59)
        copy_522: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7817, div_117);  slice_7817 = div_117 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_522: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_513, copy_522, 1, 58, 59);  slice_scatter_default_513 = copy_522 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_7831: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_514, 1, 58, 59)
        copy_523: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7831, div_116);  slice_7831 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_523: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_514, copy_523, 1, 58, 59);  slice_scatter_default_514 = copy_523 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_7845: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_515, 1, 58, 59)
        copy_524: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7845, sigmoid_58);  slice_7845 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_524: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_515, copy_524, 1, 58, 59);  slice_scatter_default_515 = copy_524 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_7859: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_516, 1, 58, 59)
        copy_525: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7859, clamp_min_290);  slice_7859 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_525: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_516, copy_525, 1, 58, 59);  slice_scatter_default_516 = copy_525 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_7873: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_517, 1, 58, 59)
        copy_526: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7873, exp_117);  slice_7873 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_526: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_517, copy_526, 1, 58, 59);  slice_scatter_default_517 = copy_526 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_7887: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_518, 1, 58, 59)
        copy_527: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7887, clamp_min_294);  slice_7887 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_527: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_518, copy_527, 1, 58, 59);  slice_scatter_default_518 = copy_527 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_7901: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_519, 1, 58, 59)
        copy_528: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7901, add_465);  slice_7901 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_528: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_519, copy_528, 1, 58, 59);  slice_scatter_default_519 = copy_528 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_7915: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_520, 1, 58, 59)
        copy_529: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7915, clamp_min_291);  slice_7915 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_529: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_520, copy_529, 1, 58, 59);  slice_scatter_default_520 = copy_529 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_7929: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_521, 1, 58, 59)
        copy_530: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7929, add_464);  slice_7929 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_530: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_521, copy_530, 1, 58, 59);  slice_scatter_default_521 = copy_530 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_295: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_117, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_7940: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 59, 60)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_7943: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 59, 60)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_7946: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 59, 60)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_118: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_7940, clamp_min_295);  slice_7940 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_826: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_464, 0.95)
        mul_827: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_7943, 0.05);  slice_7943 = None
        add_472: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_826, mul_827);  mul_826 = mul_827 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_828: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_465, 0.95);  add_465 = None
        mul_829: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_118, 0.05)
        add_473: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_828, mul_829);  mul_828 = mul_829 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_236: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_118, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_830: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_291, 0.95);  clamp_min_291 = None
        mul_831: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_236, sub_236)
        mul_832: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_831, 0.05);  mul_831 = None
        add_474: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_830, mul_832);  mul_830 = mul_832 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_296: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_474, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_237: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_473, 1.5)
        mul_833: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_237, 4.0);  sub_237 = None
        sub_238: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_296, 0.1)
        mul_834: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_238, 2.0);  sub_238 = None
        add_475: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_833, mul_834);  mul_833 = mul_834 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_59: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_475);  add_475 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_835: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_59, 0.25)
        add_476: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_835, 0.01);  mul_835 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_477: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_294, add_476);  clamp_min_294 = add_476 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_478: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_477, clamp_min_295)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_297: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_478, 1e-06);  add_478 = None
        div_119: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_477, clamp_min_297);  clamp_min_297 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_836: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_472, slice_7946);  slice_7946 = None
        mul_837: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_836, sub_236);  mul_836 = sub_236 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_838: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_837, 0.02);  mul_837 = None
        add_479: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_58, mul_838);  clamp_max_58 = mul_838 = None
        clamp_min_298: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_479, -8.0)
        clamp_max_59: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_298, 8.0);  clamp_min_298 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_119: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_59)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_239: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_119)
        mul_839: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_239, add_477);  sub_239 = None
        clamp_min_299: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_839, 1e-06);  mul_839 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_7952: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_522, 1, 59, 60)
        copy_531: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7952, div_119);  slice_7952 = div_119 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_531: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_522, copy_531, 1, 59, 60);  slice_scatter_default_522 = copy_531 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_7966: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_523, 1, 59, 60)
        copy_532: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7966, div_118);  slice_7966 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_532: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_523, copy_532, 1, 59, 60);  slice_scatter_default_523 = copy_532 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_7980: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_524, 1, 59, 60)
        copy_533: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7980, sigmoid_59);  slice_7980 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_533: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_524, copy_533, 1, 59, 60);  slice_scatter_default_524 = copy_533 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_7994: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_525, 1, 59, 60)
        copy_534: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_7994, clamp_min_295);  slice_7994 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_534: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_525, copy_534, 1, 59, 60);  slice_scatter_default_525 = copy_534 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_8008: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_526, 1, 59, 60)
        copy_535: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8008, exp_119);  slice_8008 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_535: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_526, copy_535, 1, 59, 60);  slice_scatter_default_526 = copy_535 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_8022: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_527, 1, 59, 60)
        copy_536: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8022, clamp_min_299);  slice_8022 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_536: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_527, copy_536, 1, 59, 60);  slice_scatter_default_527 = copy_536 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_8036: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_528, 1, 59, 60)
        copy_537: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8036, add_473);  slice_8036 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_537: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_528, copy_537, 1, 59, 60);  slice_scatter_default_528 = copy_537 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_8050: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_529, 1, 59, 60)
        copy_538: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8050, clamp_min_296);  slice_8050 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_538: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_529, copy_538, 1, 59, 60);  slice_scatter_default_529 = copy_538 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_8064: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_530, 1, 59, 60)
        copy_539: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8064, add_472);  slice_8064 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_539: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_530, copy_539, 1, 59, 60);  slice_scatter_default_530 = copy_539 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_300: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_119, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_8075: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 60, 61)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_8078: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 60, 61)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_8081: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 60, 61)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_120: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_8075, clamp_min_300);  slice_8075 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_840: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_472, 0.95)
        mul_841: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_8078, 0.05);  slice_8078 = None
        add_480: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_840, mul_841);  mul_840 = mul_841 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_842: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_473, 0.95);  add_473 = None
        mul_843: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_120, 0.05)
        add_481: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_842, mul_843);  mul_842 = mul_843 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_240: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_120, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_844: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_296, 0.95);  clamp_min_296 = None
        mul_845: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_240, sub_240)
        mul_846: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_845, 0.05);  mul_845 = None
        add_482: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_844, mul_846);  mul_844 = mul_846 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_301: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_482, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_241: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_481, 1.5)
        mul_847: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_241, 4.0);  sub_241 = None
        sub_242: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_301, 0.1)
        mul_848: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_242, 2.0);  sub_242 = None
        add_483: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_847, mul_848);  mul_847 = mul_848 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_60: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_483);  add_483 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_849: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_60, 0.25)
        add_484: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_849, 0.01);  mul_849 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_485: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_299, add_484);  clamp_min_299 = add_484 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_486: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_485, clamp_min_300)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_302: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_486, 1e-06);  add_486 = None
        div_121: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_485, clamp_min_302);  clamp_min_302 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_850: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_480, slice_8081);  slice_8081 = None
        mul_851: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_850, sub_240);  mul_850 = sub_240 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_852: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_851, 0.02);  mul_851 = None
        add_487: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_59, mul_852);  clamp_max_59 = mul_852 = None
        clamp_min_303: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_487, -8.0)
        clamp_max_60: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_303, 8.0);  clamp_min_303 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_121: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_60)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_243: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_121)
        mul_853: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_243, add_485);  sub_243 = None
        clamp_min_304: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_853, 1e-06);  mul_853 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_8087: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_531, 1, 60, 61)
        copy_540: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8087, div_121);  slice_8087 = div_121 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_540: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_531, copy_540, 1, 60, 61);  slice_scatter_default_531 = copy_540 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_8101: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_532, 1, 60, 61)
        copy_541: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8101, div_120);  slice_8101 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_541: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_532, copy_541, 1, 60, 61);  slice_scatter_default_532 = copy_541 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_8115: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_533, 1, 60, 61)
        copy_542: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8115, sigmoid_60);  slice_8115 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_542: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_533, copy_542, 1, 60, 61);  slice_scatter_default_533 = copy_542 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_8129: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_534, 1, 60, 61)
        copy_543: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8129, clamp_min_300);  slice_8129 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_543: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_534, copy_543, 1, 60, 61);  slice_scatter_default_534 = copy_543 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_8143: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_535, 1, 60, 61)
        copy_544: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8143, exp_121);  slice_8143 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_544: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_535, copy_544, 1, 60, 61);  slice_scatter_default_535 = copy_544 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_8157: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_536, 1, 60, 61)
        copy_545: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8157, clamp_min_304);  slice_8157 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_545: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_536, copy_545, 1, 60, 61);  slice_scatter_default_536 = copy_545 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_8171: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_537, 1, 60, 61)
        copy_546: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8171, add_481);  slice_8171 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_546: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_537, copy_546, 1, 60, 61);  slice_scatter_default_537 = copy_546 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_8185: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_538, 1, 60, 61)
        copy_547: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8185, clamp_min_301);  slice_8185 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_547: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_538, copy_547, 1, 60, 61);  slice_scatter_default_538 = copy_547 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_8199: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_539, 1, 60, 61)
        copy_548: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8199, add_480);  slice_8199 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_548: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_539, copy_548, 1, 60, 61);  slice_scatter_default_539 = copy_548 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_305: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_121, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_8210: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 61, 62)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_8213: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 61, 62)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_8216: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 61, 62)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_122: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_8210, clamp_min_305);  slice_8210 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_854: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_480, 0.95)
        mul_855: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_8213, 0.05);  slice_8213 = None
        add_488: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_854, mul_855);  mul_854 = mul_855 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_856: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_481, 0.95);  add_481 = None
        mul_857: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_122, 0.05)
        add_489: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_856, mul_857);  mul_856 = mul_857 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_244: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_122, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_858: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_301, 0.95);  clamp_min_301 = None
        mul_859: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_244, sub_244)
        mul_860: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_859, 0.05);  mul_859 = None
        add_490: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_858, mul_860);  mul_858 = mul_860 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_306: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_490, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_245: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_489, 1.5)
        mul_861: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_245, 4.0);  sub_245 = None
        sub_246: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_306, 0.1)
        mul_862: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_246, 2.0);  sub_246 = None
        add_491: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_861, mul_862);  mul_861 = mul_862 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_61: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_491);  add_491 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_863: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_61, 0.25)
        add_492: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_863, 0.01);  mul_863 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_493: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_304, add_492);  clamp_min_304 = add_492 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_494: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_493, clamp_min_305)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_307: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_494, 1e-06);  add_494 = None
        div_123: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_493, clamp_min_307);  clamp_min_307 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_864: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_488, slice_8216);  slice_8216 = None
        mul_865: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_864, sub_244);  mul_864 = sub_244 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_866: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_865, 0.02);  mul_865 = None
        add_495: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_60, mul_866);  clamp_max_60 = mul_866 = None
        clamp_min_308: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_495, -8.0)
        clamp_max_61: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_308, 8.0);  clamp_min_308 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_123: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_61)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_247: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_123)
        mul_867: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_247, add_493);  sub_247 = None
        clamp_min_309: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_867, 1e-06);  mul_867 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_8222: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_540, 1, 61, 62)
        copy_549: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8222, div_123);  slice_8222 = div_123 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_549: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_540, copy_549, 1, 61, 62);  slice_scatter_default_540 = copy_549 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_8236: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_541, 1, 61, 62)
        copy_550: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8236, div_122);  slice_8236 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_550: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_541, copy_550, 1, 61, 62);  slice_scatter_default_541 = copy_550 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_8250: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_542, 1, 61, 62)
        copy_551: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8250, sigmoid_61);  slice_8250 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_551: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_542, copy_551, 1, 61, 62);  slice_scatter_default_542 = copy_551 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_8264: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_543, 1, 61, 62)
        copy_552: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8264, clamp_min_305);  slice_8264 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_552: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_543, copy_552, 1, 61, 62);  slice_scatter_default_543 = copy_552 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_8278: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_544, 1, 61, 62)
        copy_553: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8278, exp_123);  slice_8278 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_553: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_544, copy_553, 1, 61, 62);  slice_scatter_default_544 = copy_553 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_8292: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_545, 1, 61, 62)
        copy_554: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8292, clamp_min_309);  slice_8292 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_554: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_545, copy_554, 1, 61, 62);  slice_scatter_default_545 = copy_554 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_8306: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_546, 1, 61, 62)
        copy_555: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8306, add_489);  slice_8306 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_555: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_546, copy_555, 1, 61, 62);  slice_scatter_default_546 = copy_555 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_8320: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_547, 1, 61, 62)
        copy_556: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8320, clamp_min_306);  slice_8320 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_556: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_547, copy_556, 1, 61, 62);  slice_scatter_default_547 = copy_556 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_8334: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_548, 1, 61, 62)
        copy_557: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8334, add_488);  slice_8334 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_557: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_548, copy_557, 1, 61, 62);  slice_scatter_default_548 = copy_557 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_310: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_123, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_8345: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 62, 63)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_8348: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 62, 63)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_8351: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 62, 63)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_124: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_8345, clamp_min_310);  slice_8345 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_868: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_488, 0.95)
        mul_869: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_8348, 0.05);  slice_8348 = None
        add_496: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_868, mul_869);  mul_868 = mul_869 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_870: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_489, 0.95);  add_489 = None
        mul_871: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_124, 0.05)
        add_497: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_870, mul_871);  mul_870 = mul_871 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_248: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_124, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_872: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_306, 0.95);  clamp_min_306 = None
        mul_873: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_248, sub_248)
        mul_874: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_873, 0.05);  mul_873 = None
        add_498: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_872, mul_874);  mul_872 = mul_874 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_311: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_498, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_249: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_497, 1.5)
        mul_875: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_249, 4.0);  sub_249 = None
        sub_250: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_311, 0.1)
        mul_876: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_250, 2.0);  sub_250 = None
        add_499: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_875, mul_876);  mul_875 = mul_876 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_62: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_499);  add_499 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_877: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_62, 0.25)
        add_500: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_877, 0.01);  mul_877 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_501: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_309, add_500);  clamp_min_309 = add_500 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_502: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_501, clamp_min_310)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_312: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_502, 1e-06);  add_502 = None
        div_125: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_501, clamp_min_312);  clamp_min_312 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_878: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_496, slice_8351);  slice_8351 = None
        mul_879: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_878, sub_248);  mul_878 = sub_248 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_880: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_879, 0.02);  mul_879 = None
        add_503: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_61, mul_880);  clamp_max_61 = mul_880 = None
        clamp_min_313: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_503, -8.0)
        clamp_max_62: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_313, 8.0);  clamp_min_313 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_125: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_62)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_251: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_125)
        mul_881: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_251, add_501);  sub_251 = None
        clamp_min_314: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_881, 1e-06);  mul_881 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_8357: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_549, 1, 62, 63)
        copy_558: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8357, div_125);  slice_8357 = div_125 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_558: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_549, copy_558, 1, 62, 63);  slice_scatter_default_549 = copy_558 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_8371: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_550, 1, 62, 63)
        copy_559: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8371, div_124);  slice_8371 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_559: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_550, copy_559, 1, 62, 63);  slice_scatter_default_550 = copy_559 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_8385: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_551, 1, 62, 63)
        copy_560: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8385, sigmoid_62);  slice_8385 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_560: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_551, copy_560, 1, 62, 63);  slice_scatter_default_551 = copy_560 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_8399: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_552, 1, 62, 63)
        copy_561: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8399, clamp_min_310);  slice_8399 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_561: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_552, copy_561, 1, 62, 63);  slice_scatter_default_552 = copy_561 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_8413: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_553, 1, 62, 63)
        copy_562: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8413, exp_125);  slice_8413 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_562: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_553, copy_562, 1, 62, 63);  slice_scatter_default_553 = copy_562 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_8427: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_554, 1, 62, 63)
        copy_563: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8427, clamp_min_314);  slice_8427 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_563: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_554, copy_563, 1, 62, 63);  slice_scatter_default_554 = copy_563 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_8441: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_555, 1, 62, 63)
        copy_564: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8441, add_497);  slice_8441 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_564: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_555, copy_564, 1, 62, 63);  slice_scatter_default_555 = copy_564 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_8455: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_556, 1, 62, 63)
        copy_565: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8455, clamp_min_311);  slice_8455 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_565: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_556, copy_565, 1, 62, 63);  slice_scatter_default_556 = copy_565 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_8469: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_557, 1, 62, 63)
        copy_566: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8469, add_496);  slice_8469 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_566: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_557, copy_566, 1, 62, 63);  slice_scatter_default_557 = copy_566 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_315: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_125, 1e-06)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_8480: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_1, 1, 63, 64);  primals_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_8483: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_3, 1, 63, 64);  primals_3 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_8486: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(primals_4, 1, 63, 64)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_126: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_8480, clamp_min_315);  slice_8480 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_882: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_496, 0.95)
        mul_883: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_8483, 0.05);  slice_8483 = None
        add_504: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_882, mul_883);  mul_882 = mul_883 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_884: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_497, 0.95);  add_497 = None
        mul_885: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div_126, 0.05)
        add_505: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_884, mul_885);  mul_884 = mul_885 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub_252: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div_126, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_886: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(clamp_min_311, 0.95);  clamp_min_311 = None
        mul_887: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_252, sub_252)
        mul_888: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_887, 0.05);  mul_887 = None
        add_506: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_886, mul_888);  mul_886 = mul_888 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_316: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_506, 0.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:231 in _control_scan_block, code: c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        sub_253: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(add_505, 1.5)
        mul_889: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_253, 4.0);  sub_253 = None
        sub_254: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(clamp_min_316, 0.1)
        mul_890: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_254, 2.0);  sub_254 = None
        add_507: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_889, mul_890);  mul_889 = mul_890 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:123 in _sigmoid, code: return torch.sigmoid(x)
        sigmoid_63: "f32[2, 1, 1]" = torch.ops.aten.sigmoid.default(add_507);  add_507 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:233 in _control_scan_block, code: Q = Q0 + Q1 * c
        mul_891: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sigmoid_63, 0.25)
        add_508: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_891, 0.01);  mul_891 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:234 in _control_scan_block, code: P_prior = P + Q
        add_509: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_min_314, add_508);  clamp_min_314 = add_508 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:235 in _control_scan_block, code: denom = P_prior + R_minus
        add_510: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(add_509, clamp_min_315)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:236 in _control_scan_block, code: K = P_prior / torch.clamp(denom, min=min_var)
        clamp_min_317: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_510, 1e-06);  add_510 = None
        div_127: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(add_509, clamp_min_317);  clamp_min_317 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:238 in _control_scan_block, code: update = E * G_t * diff
        mul_892: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_504, slice_8486);  slice_8486 = None
        mul_893: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_892, sub_252);  mul_892 = sub_252 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_894: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_893, 0.02);  mul_893 = None
        add_511: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_62, mul_894);  clamp_max_62 = mul_894 = None
        clamp_min_318: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_511, -8.0)
        clamp_max_63: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_318, 8.0);  clamp_min_318 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_127: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_63)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_255: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_127)
        mul_895: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_255, add_509);  sub_255 = None
        clamp_min_319: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_895, 1e-06);  mul_895 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_8492: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_558, 1, 63, 64)
        copy_567: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8492, div_127);  slice_8492 = div_127 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_567: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_558, copy_567, 1, 63, 64);  slice_scatter_default_558 = copy_567 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_8506: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_559, 1, 63, 64)
        copy_568: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8506, div_126);  slice_8506 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_568: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_559, copy_568, 1, 63, 64);  slice_scatter_default_559 = copy_568 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_8520: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_560, 1, 63, 64)
        copy_569: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8520, sigmoid_63);  slice_8520 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_569: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_560, copy_569, 1, 63, 64);  slice_scatter_default_560 = copy_569 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_8534: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_561, 1, 63, 64)
        copy_570: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8534, clamp_min_315);  slice_8534 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_570: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_561, copy_570, 1, 63, 64);  slice_scatter_default_561 = copy_570 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_8548: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_562, 1, 63, 64)
        copy_571: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8548, exp_127);  slice_8548 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_571: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_562, copy_571, 1, 63, 64);  slice_scatter_default_562 = copy_571 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_8562: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_563, 1, 63, 64)
        copy_572: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8562, clamp_min_319);  slice_8562 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_572: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_563, copy_572, 1, 63, 64);  slice_scatter_default_563 = copy_572 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_8576: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_564, 1, 63, 64)
        copy_573: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8576, add_505);  slice_8576 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_573: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_564, copy_573, 1, 63, 64);  slice_scatter_default_564 = copy_573 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_8590: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_565, 1, 63, 64)
        copy_574: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8590, clamp_min_316);  slice_8590 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_574: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_565, copy_574, 1, 63, 64);  slice_scatter_default_565 = copy_574 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_8604: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_default_566, 1, 63, 64)
        copy_575: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_8604, add_504);  slice_8604 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_575: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_566, copy_575, 1, 63, 64);  slice_scatter_default_566 = copy_575 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_1: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_511, -8.0)
        le: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_511, 8.0);  add_511 = None
        logical_and: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_1, le);  ge_1 = le = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_3: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_506, 0.0);  add_506 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_6: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_503, -8.0)
        le_1: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_503, 8.0);  add_503 = None
        logical_and_1: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_6, le_1);  ge_6 = le_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_8: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_498, 0.0);  add_498 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_11: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_495, -8.0)
        le_2: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_495, 8.0);  add_495 = None
        logical_and_2: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_11, le_2);  ge_11 = le_2 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_13: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_490, 0.0);  add_490 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_16: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_487, -8.0)
        le_3: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_487, 8.0);  add_487 = None
        logical_and_3: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_16, le_3);  ge_16 = le_3 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_18: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_482, 0.0);  add_482 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_21: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_479, -8.0)
        le_4: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_479, 8.0);  add_479 = None
        logical_and_4: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_21, le_4);  ge_21 = le_4 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_23: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_474, 0.0);  add_474 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_26: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_471, -8.0)
        le_5: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_471, 8.0);  add_471 = None
        logical_and_5: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_26, le_5);  ge_26 = le_5 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_28: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_466, 0.0);  add_466 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_31: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_463, -8.0)
        le_6: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_463, 8.0);  add_463 = None
        logical_and_6: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_31, le_6);  ge_31 = le_6 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_33: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_458, 0.0);  add_458 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_36: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_455, -8.0)
        le_7: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_455, 8.0);  add_455 = None
        logical_and_7: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_36, le_7);  ge_36 = le_7 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_38: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_450, 0.0);  add_450 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_41: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_447, -8.0)
        le_8: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_447, 8.0);  add_447 = None
        logical_and_8: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_41, le_8);  ge_41 = le_8 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_43: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_442, 0.0);  add_442 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_46: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_439, -8.0)
        le_9: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_439, 8.0);  add_439 = None
        logical_and_9: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_46, le_9);  ge_46 = le_9 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_48: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_434, 0.0);  add_434 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_51: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_431, -8.0)
        le_10: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_431, 8.0);  add_431 = None
        logical_and_10: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_51, le_10);  ge_51 = le_10 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_53: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_426, 0.0);  add_426 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_56: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_423, -8.0)
        le_11: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_423, 8.0);  add_423 = None
        logical_and_11: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_56, le_11);  ge_56 = le_11 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_58: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_418, 0.0);  add_418 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_61: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_415, -8.0)
        le_12: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_415, 8.0);  add_415 = None
        logical_and_12: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_61, le_12);  ge_61 = le_12 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_63: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_410, 0.0);  add_410 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_66: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_407, -8.0)
        le_13: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_407, 8.0);  add_407 = None
        logical_and_13: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_66, le_13);  ge_66 = le_13 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_68: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_402, 0.0);  add_402 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_71: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_399, -8.0)
        le_14: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_399, 8.0);  add_399 = None
        logical_and_14: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_71, le_14);  ge_71 = le_14 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_73: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_394, 0.0);  add_394 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_76: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_391, -8.0)
        le_15: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_391, 8.0);  add_391 = None
        logical_and_15: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_76, le_15);  ge_76 = le_15 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_78: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_386, 0.0);  add_386 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_81: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_383, -8.0)
        le_16: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_383, 8.0);  add_383 = None
        logical_and_16: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_81, le_16);  ge_81 = le_16 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_83: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_378, 0.0);  add_378 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_86: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_375, -8.0)
        le_17: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_375, 8.0);  add_375 = None
        logical_and_17: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_86, le_17);  ge_86 = le_17 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_88: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_370, 0.0);  add_370 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_91: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_367, -8.0)
        le_18: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_367, 8.0);  add_367 = None
        logical_and_18: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_91, le_18);  ge_91 = le_18 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_93: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_362, 0.0);  add_362 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_96: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_359, -8.0)
        le_19: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_359, 8.0);  add_359 = None
        logical_and_19: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_96, le_19);  ge_96 = le_19 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_98: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_354, 0.0);  add_354 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_101: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_351, -8.0)
        le_20: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_351, 8.0);  add_351 = None
        logical_and_20: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_101, le_20);  ge_101 = le_20 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_103: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_346, 0.0);  add_346 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_106: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_343, -8.0)
        le_21: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_343, 8.0);  add_343 = None
        logical_and_21: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_106, le_21);  ge_106 = le_21 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_108: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_338, 0.0);  add_338 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_111: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_335, -8.0)
        le_22: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_335, 8.0);  add_335 = None
        logical_and_22: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_111, le_22);  ge_111 = le_22 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_113: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_330, 0.0);  add_330 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_116: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_327, -8.0)
        le_23: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_327, 8.0);  add_327 = None
        logical_and_23: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_116, le_23);  ge_116 = le_23 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_118: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_322, 0.0);  add_322 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_121: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_319, -8.0)
        le_24: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_319, 8.0);  add_319 = None
        logical_and_24: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_121, le_24);  ge_121 = le_24 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_123: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_314, 0.0);  add_314 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_126: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_311, -8.0)
        le_25: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_311, 8.0);  add_311 = None
        logical_and_25: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_126, le_25);  ge_126 = le_25 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_128: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_306, 0.0);  add_306 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_131: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_303, -8.0)
        le_26: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_303, 8.0);  add_303 = None
        logical_and_26: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_131, le_26);  ge_131 = le_26 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_133: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_298, 0.0);  add_298 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_136: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_295, -8.0)
        le_27: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_295, 8.0);  add_295 = None
        logical_and_27: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_136, le_27);  ge_136 = le_27 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_138: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_290, 0.0);  add_290 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_141: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_287, -8.0)
        le_28: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_287, 8.0);  add_287 = None
        logical_and_28: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_141, le_28);  ge_141 = le_28 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_143: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_282, 0.0);  add_282 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_146: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_279, -8.0)
        le_29: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_279, 8.0);  add_279 = None
        logical_and_29: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_146, le_29);  ge_146 = le_29 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_148: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_274, 0.0);  add_274 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_151: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_271, -8.0)
        le_30: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_271, 8.0);  add_271 = None
        logical_and_30: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_151, le_30);  ge_151 = le_30 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_153: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_266, 0.0);  add_266 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_156: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_263, -8.0)
        le_31: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_263, 8.0);  add_263 = None
        logical_and_31: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_156, le_31);  ge_156 = le_31 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_158: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_258, 0.0);  add_258 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_161: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_255, -8.0)
        le_32: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_255, 8.0);  add_255 = None
        logical_and_32: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_161, le_32);  ge_161 = le_32 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_163: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_250, 0.0);  add_250 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_166: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_247, -8.0)
        le_33: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_247, 8.0);  add_247 = None
        logical_and_33: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_166, le_33);  ge_166 = le_33 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_168: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_242, 0.0);  add_242 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_171: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_239, -8.0)
        le_34: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_239, 8.0);  add_239 = None
        logical_and_34: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_171, le_34);  ge_171 = le_34 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_173: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_234, 0.0);  add_234 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_176: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_231, -8.0)
        le_35: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_231, 8.0);  add_231 = None
        logical_and_35: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_176, le_35);  ge_176 = le_35 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_178: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_226, 0.0);  add_226 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_181: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_223, -8.0)
        le_36: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_223, 8.0);  add_223 = None
        logical_and_36: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_181, le_36);  ge_181 = le_36 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_183: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_218, 0.0);  add_218 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_186: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_215, -8.0)
        le_37: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_215, 8.0);  add_215 = None
        logical_and_37: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_186, le_37);  ge_186 = le_37 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_188: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_210, 0.0);  add_210 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_191: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_207, -8.0)
        le_38: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_207, 8.0);  add_207 = None
        logical_and_38: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_191, le_38);  ge_191 = le_38 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_193: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_202, 0.0);  add_202 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_196: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_199, -8.0)
        le_39: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_199, 8.0);  add_199 = None
        logical_and_39: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_196, le_39);  ge_196 = le_39 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_198: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_194, 0.0);  add_194 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_201: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_191, -8.0)
        le_40: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_191, 8.0);  add_191 = None
        logical_and_40: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_201, le_40);  ge_201 = le_40 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_203: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_186, 0.0);  add_186 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_206: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_183, -8.0)
        le_41: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_183, 8.0);  add_183 = None
        logical_and_41: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_206, le_41);  ge_206 = le_41 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_208: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_178, 0.0);  add_178 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_211: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_175, -8.0)
        le_42: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_175, 8.0);  add_175 = None
        logical_and_42: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_211, le_42);  ge_211 = le_42 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_213: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_170, 0.0);  add_170 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_216: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_167, -8.0)
        le_43: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_167, 8.0);  add_167 = None
        logical_and_43: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_216, le_43);  ge_216 = le_43 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_218: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_162, 0.0);  add_162 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_221: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_159, -8.0)
        le_44: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_159, 8.0);  add_159 = None
        logical_and_44: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_221, le_44);  ge_221 = le_44 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_223: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_154, 0.0);  add_154 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_226: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_151, -8.0)
        le_45: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_151, 8.0);  add_151 = None
        logical_and_45: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_226, le_45);  ge_226 = le_45 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_228: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_146, 0.0);  add_146 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_231: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_143, -8.0)
        le_46: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_143, 8.0);  add_143 = None
        logical_and_46: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_231, le_46);  ge_231 = le_46 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_233: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_138, 0.0);  add_138 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_236: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_135, -8.0)
        le_47: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_135, 8.0);  add_135 = None
        logical_and_47: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_236, le_47);  ge_236 = le_47 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_238: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_130, 0.0);  add_130 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_241: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_127, -8.0)
        le_48: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_127, 8.0);  add_127 = None
        logical_and_48: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_241, le_48);  ge_241 = le_48 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_243: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_122, 0.0);  add_122 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_246: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_119, -8.0)
        le_49: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_119, 8.0);  add_119 = None
        logical_and_49: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_246, le_49);  ge_246 = le_49 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_248: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_114, 0.0);  add_114 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_251: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_111, -8.0)
        le_50: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_111, 8.0);  add_111 = None
        logical_and_50: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_251, le_50);  ge_251 = le_50 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_253: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_106, 0.0);  add_106 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_256: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_103, -8.0)
        le_51: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_103, 8.0);  add_103 = None
        logical_and_51: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_256, le_51);  ge_256 = le_51 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_258: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_98, 0.0);  add_98 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_261: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_95, -8.0)
        le_52: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_95, 8.0);  add_95 = None
        logical_and_52: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_261, le_52);  ge_261 = le_52 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_263: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_90, 0.0);  add_90 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_266: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_87, -8.0)
        le_53: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_87, 8.0);  add_87 = None
        logical_and_53: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_266, le_53);  ge_266 = le_53 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_268: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_82, 0.0);  add_82 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_271: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_79, -8.0)
        le_54: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_79, 8.0);  add_79 = None
        logical_and_54: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_271, le_54);  ge_271 = le_54 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_273: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_74, 0.0);  add_74 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_276: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_71, -8.0)
        le_55: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_71, 8.0);  add_71 = None
        logical_and_55: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_276, le_55);  ge_276 = le_55 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_278: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_66, 0.0);  add_66 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_281: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_63, -8.0)
        le_56: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_63, 8.0);  add_63 = None
        logical_and_56: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_281, le_56);  ge_281 = le_56 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_283: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_58, 0.0);  add_58 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_286: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_55, -8.0)
        le_57: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_55, 8.0);  add_55 = None
        logical_and_57: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_286, le_57);  ge_286 = le_57 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_288: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_50, 0.0);  add_50 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_291: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_47, -8.0)
        le_58: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_47, 8.0);  add_47 = None
        logical_and_58: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_291, le_58);  ge_291 = le_58 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_293: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_42, 0.0);  add_42 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_296: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_39, -8.0)
        le_59: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_39, 8.0);  add_39 = None
        logical_and_59: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_296, le_59);  ge_296 = le_59 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_298: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_34, 0.0);  add_34 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_301: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_31, -8.0)
        le_60: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_31, 8.0);  add_31 = None
        logical_and_60: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_301, le_60);  ge_301 = le_60 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_303: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_26, 0.0);  add_26 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_306: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_23, -8.0)
        le_61: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_23, 8.0);  add_23 = None
        logical_and_61: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_306, le_61);  ge_306 = le_61 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_308: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_18, 0.0);  add_18 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        ge_311: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_15, -8.0)
        le_62: "b8[2, 1, 1]" = torch.ops.aten.le.Scalar(add_15, 8.0);  add_15 = None
        logical_and_62: "b8[2, 1, 1]" = torch.ops.aten.logical_and.default(ge_311, le_62);  ge_311 = le_62 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        ge_313: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_10, 0.0);  add_10 = None
        ge_318: "b8[2, 1, 1]" = torch.ops.aten.ge.Scalar(add_2, 0.0);  add_2 = None
        return (slice_scatter_default_567, slice_scatter_default_568, slice_scatter_default_569, slice_scatter_default_570, slice_scatter_default_571, slice_scatter_default_572, slice_scatter_default_573, slice_scatter_default_574, slice_scatter_default_575, clamp_max_63, clamp_min_319, add_505, clamp_min_316, add_504, primals_2, primals_4, primals_8, div, add, sigmoid, clamp_min_5, div_2, add_8, sigmoid_1, add_13, exp_3, clamp_min_10, div_4, add_16, sigmoid_2, add_21, exp_5, clamp_min_15, div_6, add_24, sigmoid_3, add_29, exp_7, clamp_min_20, div_8, add_32, sigmoid_4, add_37, exp_9, clamp_min_25, div_10, add_40, sigmoid_5, add_45, exp_11, clamp_min_30, div_12, add_48, sigmoid_6, add_53, exp_13, clamp_min_35, div_14, add_56, sigmoid_7, add_61, exp_15, clamp_min_40, div_16, add_64, sigmoid_8, add_69, exp_17, clamp_min_45, div_18, add_72, sigmoid_9, add_77, exp_19, clamp_min_50, div_20, add_80, sigmoid_10, add_85, exp_21, clamp_min_55, div_22, add_88, sigmoid_11, add_93, exp_23, clamp_min_60, div_24, add_96, sigmoid_12, add_101, exp_25, clamp_min_65, div_26, add_104, sigmoid_13, add_109, exp_27, clamp_min_70, div_28, add_112, sigmoid_14, add_117, exp_29, clamp_min_75, div_30, add_120, sigmoid_15, add_125, exp_31, clamp_min_80, div_32, add_128, sigmoid_16, add_133, exp_33, clamp_min_85, div_34, add_136, sigmoid_17, add_141, exp_35, clamp_min_90, div_36, add_144, sigmoid_18, add_149, exp_37, clamp_min_95, div_38, add_152, sigmoid_19, add_157, exp_39, clamp_min_100, div_40, add_160, sigmoid_20, add_165, exp_41, clamp_min_105, div_42, add_168, sigmoid_21, add_173, exp_43, clamp_min_110, div_44, add_176, sigmoid_22, add_181, exp_45, clamp_min_115, div_46, add_184, sigmoid_23, add_189, exp_47, clamp_min_120, div_48, add_192, sigmoid_24, add_197, exp_49, clamp_min_125, div_50, add_200, sigmoid_25, add_205, exp_51, clamp_min_130, div_52, add_208, sigmoid_26, add_213, exp_53, clamp_min_135, div_54, add_216, sigmoid_27, add_221, exp_55, clamp_min_140, div_56, add_224, sigmoid_28, add_229, exp_57, clamp_min_145, div_58, add_232, sigmoid_29, add_237, exp_59, clamp_min_150, div_60, add_240, sigmoid_30, add_245, exp_61, clamp_min_155, div_62, add_248, sigmoid_31, add_253, exp_63, clamp_min_160, div_64, add_256, sigmoid_32, add_261, exp_65, clamp_min_165, div_66, add_264, sigmoid_33, add_269, exp_67, clamp_min_170, div_68, add_272, sigmoid_34, add_277, exp_69, clamp_min_175, div_70, add_280, sigmoid_35, add_285, exp_71, clamp_min_180, div_72, add_288, sigmoid_36, add_293, exp_73, clamp_min_185, div_74, add_296, sigmoid_37, add_301, exp_75, clamp_min_190, div_76, add_304, sigmoid_38, add_309, exp_77, clamp_min_195, div_78, add_312, sigmoid_39, add_317, exp_79, clamp_min_200, div_80, add_320, sigmoid_40, add_325, exp_81, clamp_min_205, div_82, add_328, sigmoid_41, add_333, exp_83, clamp_min_210, div_84, add_336, sigmoid_42, add_341, exp_85, clamp_min_215, div_86, add_344, sigmoid_43, add_349, exp_87, clamp_min_220, div_88, add_352, sigmoid_44, add_357, exp_89, clamp_min_225, div_90, add_360, sigmoid_45, add_365, exp_91, clamp_min_230, div_92, add_368, sigmoid_46, add_373, exp_93, clamp_min_235, div_94, add_376, sigmoid_47, add_381, exp_95, clamp_min_240, div_96, add_384, sigmoid_48, add_389, exp_97, clamp_min_245, div_98, add_392, sigmoid_49, add_397, exp_99, clamp_min_250, div_100, add_400, sigmoid_50, add_405, exp_101, clamp_min_255, div_102, add_408, sigmoid_51, add_413, exp_103, clamp_min_260, div_104, add_416, sigmoid_52, add_421, exp_105, clamp_min_265, div_106, add_424, sigmoid_53, add_429, exp_107, clamp_min_270, div_108, add_432, sigmoid_54, add_437, exp_109, clamp_min_275, div_110, add_440, sigmoid_55, add_445, exp_111, clamp_min_280, div_112, add_448, sigmoid_56, add_453, exp_113, clamp_min_285, div_114, add_456, sigmoid_57, add_461, exp_115, clamp_min_290, div_116, add_464, sigmoid_58, add_469, exp_117, clamp_min_295, div_118, add_472, sigmoid_59, add_477, exp_119, clamp_min_300, div_120, add_480, sigmoid_60, add_485, exp_121, clamp_min_305, div_122, add_488, sigmoid_61, add_493, exp_123, clamp_min_310, div_124, add_496, sigmoid_62, add_501, exp_125, clamp_min_315, div_126, add_504, sigmoid_63, add_509, exp_127, logical_and, ge_3, logical_and_1, ge_8, logical_and_2, ge_13, logical_and_3, ge_18, logical_and_4, ge_23, logical_and_5, ge_28, logical_and_6, ge_33, logical_and_7, ge_38, logical_and_8, ge_43, logical_and_9, ge_48, logical_and_10, ge_53, logical_and_11, ge_58, logical_and_12, ge_63, logical_and_13, ge_68, logical_and_14, ge_73, logical_and_15, ge_78, logical_and_16, ge_83, logical_and_17, ge_88, logical_and_18, ge_93, logical_and_19, ge_98, logical_and_20, ge_103, logical_and_21, ge_108, logical_and_22, ge_113, logical_and_23, ge_118, logical_and_24, ge_123, logical_and_25, ge_128, logical_and_26, ge_133, logical_and_27, ge_138, logical_and_28, ge_143, logical_and_29, ge_148, logical_and_30, ge_153, logical_and_31, ge_158, logical_and_32, ge_163, logical_and_33, ge_168, logical_and_34, ge_173, logical_and_35, ge_178, logical_and_36, ge_183, logical_and_37, ge_188, logical_and_38, ge_193, logical_and_39, ge_198, logical_and_40, ge_203, logical_and_41, ge_208, logical_and_42, ge_213, logical_and_43, ge_218, logical_and_44, ge_223, logical_and_45, ge_228, logical_and_46, ge_233, logical_and_47, ge_238, logical_and_48, ge_243, logical_and_49, ge_248, logical_and_50, ge_253, logical_and_51, ge_258, logical_and_52, ge_263, logical_and_53, ge_268, logical_and_54, ge_273, logical_and_55, ge_278, logical_and_56, ge_283, logical_and_57, ge_288, logical_and_58, ge_293, logical_and_59, ge_298, logical_and_60, ge_303, logical_and_61, ge_308, logical_and_62, ge_313, ge_318)
        