class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2, 64, 1]", arg1_1: "f32[2, 1, 1]", arg2_1: "bf16[2, 64, 1]", arg3_1: "f32[2, 64, 1]", arg4_1: "f32[2, 1, 1]", arg5_1: "f32[2, 1, 1]", arg6_1: "f32[2, 1, 1]", arg7_1: "f32[2, 1, 1]"):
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
        exp: "f32[2, 1, 1]" = torch.ops.aten.exp.default(arg1_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp, 1e-06);  exp = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 0, 1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 0, 1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_8: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 0, 1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2, clamp_min);  slice_2 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(arg4_1, 0.95);  arg4_1 = None
        mul_1: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5, 0.05);  slice_5 = None
        add: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul, mul_1);  mul = mul_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:226 in _control_scan_block, code: M = (1.0 - lam_M) * M + lam_M * z2
        mul_2: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(arg5_1, 0.95);  arg5_1 = None
        mul_3: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(div, 0.05)
        add_1: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:227 in _control_scan_block, code: diff = z2 - 1.0
        sub: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(div, 1.0)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:228 in _control_scan_block, code: V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        mul_4: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(arg6_1, 0.95);  arg6_1 = None
        mul_5: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub, sub)
        mul_6: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_5, 0.05);  mul_5 = None
        add_2: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(mul_4, mul_6);  mul_4 = mul_6 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:229 in _control_scan_block, code: V = torch.clamp(V, min=0.0)
        clamp_min_1: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_2, 0.0);  add_2 = None
        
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
        add_5: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(arg7_1, add_4);  arg7_1 = add_4 = None
        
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
        add_7: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(arg1_1, mul_12);  arg1_1 = mul_12 = None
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
        slice_14: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute, 1, 0, 1);  slice_14 = None
        slice_scatter_1: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute, copy, 1, 0, 1);  permute = copy = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_19: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_1, 1, 0, 1)
        copy_1: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_19, div);  slice_19 = div = None
        slice_22: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_1, 1, 0, 1);  slice_22 = None
        slice_scatter_4: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute_1, copy_1, 1, 0, 1);  permute_1 = copy_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_27: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_2, 1, 0, 1)
        copy_2: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_27, sigmoid);  slice_27 = sigmoid = None
        slice_30: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_2, 1, 0, 1);  slice_30 = None
        slice_scatter_7: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute_2, copy_2, 1, 0, 1);  permute_2 = copy_2 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_35: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_3, 1, 0, 1)
        copy_3: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_35, clamp_min);  slice_35 = clamp_min = None
        slice_38: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_3, 1, 0, 1);  slice_38 = None
        slice_scatter_10: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute_3, copy_3, 1, 0, 1);  permute_3 = copy_3 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_43: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_4, 1, 0, 1)
        copy_4: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_43, exp_1);  slice_43 = exp_1 = None
        slice_46: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_4, 1, 0, 1);  slice_46 = None
        slice_scatter_13: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute_4, copy_4, 1, 0, 1);  permute_4 = copy_4 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_51: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_5, 1, 0, 1)
        copy_5: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_51, clamp_min_4);  slice_51 = None
        slice_54: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_5, 1, 0, 1);  slice_54 = None
        slice_scatter_16: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute_5, copy_5, 1, 0, 1);  permute_5 = copy_5 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_59: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_6, 1, 0, 1)
        copy_6: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_59, add_1);  slice_59 = None
        slice_62: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_6, 1, 0, 1);  slice_62 = None
        slice_scatter_19: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute_6, copy_6, 1, 0, 1);  permute_6 = copy_6 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_67: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_7, 1, 0, 1)
        copy_7: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_67, clamp_min_1);  slice_67 = None
        slice_70: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_7, 1, 0, 1);  slice_70 = None
        slice_scatter_22: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute_7, copy_7, 1, 0, 1);  permute_7 = copy_7 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_75: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_8, 1, 0, 1)
        copy_8: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_75, add);  slice_75 = None
        slice_78: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(permute_8, 1, 0, 1);  slice_78 = None
        slice_scatter_25: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(permute_8, copy_8, 1, 0, 1);  permute_8 = copy_8 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_2: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_5: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_2, 1e-06);  exp_2 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_83: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 1, 2)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_86: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 1, 2)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_89: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 1, 2)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_2: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_83, clamp_min_5);  slice_83 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_14: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add, 0.95);  add = None
        mul_15: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_86, 0.05);  slice_86 = None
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
        clamp_min_6: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_10, 0.0);  add_10 = None
        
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
        mul_24: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_8, slice_89);  slice_89 = None
        mul_25: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_24, sub_4);  mul_24 = sub_4 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_26: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_25, 0.02);  mul_25 = None
        add_15: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max, mul_26);  clamp_max = mul_26 = None
        clamp_min_8: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_15, -8.0);  add_15 = None
        clamp_max_1: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_8, 8.0);  clamp_min_8 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_3: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_7: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_3)
        mul_27: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_7, add_13);  sub_7 = add_13 = None
        clamp_min_9: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_27, 1e-06);  mul_27 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_95: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1, 1, 1, 2)
        copy_9: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_95, div_3);  slice_95 = div_3 = None
        slice_98: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1, 1, 1, 2);  slice_98 = None
        slice_scatter_28: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1, copy_9, 1, 1, 2);  slice_scatter_1 = copy_9 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_106: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_4, 1, 1, 2)
        copy_10: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_106, div_2);  slice_106 = div_2 = None
        slice_109: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_4, 1, 1, 2);  slice_109 = None
        slice_scatter_31: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_4, copy_10, 1, 1, 2);  slice_scatter_4 = copy_10 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_117: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_7, 1, 1, 2)
        copy_11: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_117, sigmoid_1);  slice_117 = sigmoid_1 = None
        slice_120: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_7, 1, 1, 2);  slice_120 = None
        slice_scatter_34: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_7, copy_11, 1, 1, 2);  slice_scatter_7 = copy_11 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_128: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_10, 1, 1, 2)
        copy_12: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_128, clamp_min_5);  slice_128 = clamp_min_5 = None
        slice_131: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_10, 1, 1, 2);  slice_131 = None
        slice_scatter_37: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_10, copy_12, 1, 1, 2);  slice_scatter_10 = copy_12 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_139: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_13, 1, 1, 2)
        copy_13: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_139, exp_3);  slice_139 = exp_3 = None
        slice_142: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_13, 1, 1, 2);  slice_142 = None
        slice_scatter_40: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_13, copy_13, 1, 1, 2);  slice_scatter_13 = copy_13 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_150: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_16, 1, 1, 2)
        copy_14: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_150, clamp_min_9);  slice_150 = None
        slice_153: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_16, 1, 1, 2);  slice_153 = None
        slice_scatter_43: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_16, copy_14, 1, 1, 2);  slice_scatter_16 = copy_14 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_161: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_19, 1, 1, 2)
        copy_15: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_161, add_9);  slice_161 = None
        slice_164: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_19, 1, 1, 2);  slice_164 = None
        slice_scatter_46: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_19, copy_15, 1, 1, 2);  slice_scatter_19 = copy_15 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_172: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_22, 1, 1, 2)
        copy_16: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_172, clamp_min_6);  slice_172 = None
        slice_175: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_22, 1, 1, 2);  slice_175 = None
        slice_scatter_49: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_22, copy_16, 1, 1, 2);  slice_scatter_22 = copy_16 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_183: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_25, 1, 1, 2)
        copy_17: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_183, add_8);  slice_183 = None
        slice_186: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_25, 1, 1, 2);  slice_186 = None
        slice_scatter_52: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_25, copy_17, 1, 1, 2);  slice_scatter_25 = copy_17 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_4: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_10: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_4, 1e-06);  exp_4 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_191: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 2, 3)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_194: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 2, 3)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_197: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 2, 3)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_4: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_191, clamp_min_10);  slice_191 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_28: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_8, 0.95);  add_8 = None
        mul_29: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_194, 0.05);  slice_194 = None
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
        clamp_min_11: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_18, 0.0);  add_18 = None
        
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
        mul_38: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_16, slice_197);  slice_197 = None
        mul_39: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_38, sub_8);  mul_38 = sub_8 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_40: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_39, 0.02);  mul_39 = None
        add_23: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_1, mul_40);  clamp_max_1 = mul_40 = None
        clamp_min_13: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_23, -8.0);  add_23 = None
        clamp_max_2: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_13, 8.0);  clamp_min_13 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_5: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_2)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_11: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_5)
        mul_41: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_11, add_21);  sub_11 = add_21 = None
        clamp_min_14: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_41, 1e-06);  mul_41 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_203: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_28, 1, 2, 3)
        copy_18: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_203, div_5);  slice_203 = div_5 = None
        slice_206: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_28, 1, 2, 3);  slice_206 = None
        slice_scatter_55: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_28, copy_18, 1, 2, 3);  slice_scatter_28 = copy_18 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_214: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_31, 1, 2, 3)
        copy_19: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_214, div_4);  slice_214 = div_4 = None
        slice_217: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_31, 1, 2, 3);  slice_217 = None
        slice_scatter_58: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_31, copy_19, 1, 2, 3);  slice_scatter_31 = copy_19 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_225: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_34, 1, 2, 3)
        copy_20: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_225, sigmoid_2);  slice_225 = sigmoid_2 = None
        slice_228: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_34, 1, 2, 3);  slice_228 = None
        slice_scatter_61: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_34, copy_20, 1, 2, 3);  slice_scatter_34 = copy_20 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_236: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_37, 1, 2, 3)
        copy_21: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_236, clamp_min_10);  slice_236 = clamp_min_10 = None
        slice_239: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_37, 1, 2, 3);  slice_239 = None
        slice_scatter_64: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_37, copy_21, 1, 2, 3);  slice_scatter_37 = copy_21 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_247: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_40, 1, 2, 3)
        copy_22: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_247, exp_5);  slice_247 = exp_5 = None
        slice_250: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_40, 1, 2, 3);  slice_250 = None
        slice_scatter_67: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_40, copy_22, 1, 2, 3);  slice_scatter_40 = copy_22 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_258: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_43, 1, 2, 3)
        copy_23: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_258, clamp_min_14);  slice_258 = None
        slice_261: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_43, 1, 2, 3);  slice_261 = None
        slice_scatter_70: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_43, copy_23, 1, 2, 3);  slice_scatter_43 = copy_23 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_269: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_46, 1, 2, 3)
        copy_24: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_269, add_17);  slice_269 = None
        slice_272: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_46, 1, 2, 3);  slice_272 = None
        slice_scatter_73: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_46, copy_24, 1, 2, 3);  slice_scatter_46 = copy_24 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_280: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_49, 1, 2, 3)
        copy_25: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_280, clamp_min_11);  slice_280 = None
        slice_283: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_49, 1, 2, 3);  slice_283 = None
        slice_scatter_76: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_49, copy_25, 1, 2, 3);  slice_scatter_49 = copy_25 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_291: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_52, 1, 2, 3)
        copy_26: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_291, add_16);  slice_291 = None
        slice_294: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_52, 1, 2, 3);  slice_294 = None
        slice_scatter_79: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_52, copy_26, 1, 2, 3);  slice_scatter_52 = copy_26 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_6: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_2)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_15: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_6, 1e-06);  exp_6 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_299: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 3, 4)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_302: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 3, 4)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_305: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 3, 4)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_6: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_299, clamp_min_15);  slice_299 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_42: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_16, 0.95);  add_16 = None
        mul_43: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_302, 0.05);  slice_302 = None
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
        clamp_min_16: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_26, 0.0);  add_26 = None
        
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
        mul_52: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_24, slice_305);  slice_305 = None
        mul_53: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_52, sub_12);  mul_52 = sub_12 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_54: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_53, 0.02);  mul_53 = None
        add_31: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_2, mul_54);  clamp_max_2 = mul_54 = None
        clamp_min_18: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_31, -8.0);  add_31 = None
        clamp_max_3: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_18, 8.0);  clamp_min_18 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_7: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_3)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_15: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_7)
        mul_55: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_15, add_29);  sub_15 = add_29 = None
        clamp_min_19: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_55, 1e-06);  mul_55 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_311: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_55, 1, 3, 4)
        copy_27: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_311, div_7);  slice_311 = div_7 = None
        slice_314: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_55, 1, 3, 4);  slice_314 = None
        slice_scatter_82: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_55, copy_27, 1, 3, 4);  slice_scatter_55 = copy_27 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_322: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_58, 1, 3, 4)
        copy_28: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_322, div_6);  slice_322 = div_6 = None
        slice_325: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_58, 1, 3, 4);  slice_325 = None
        slice_scatter_85: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_58, copy_28, 1, 3, 4);  slice_scatter_58 = copy_28 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_333: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_61, 1, 3, 4)
        copy_29: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_333, sigmoid_3);  slice_333 = sigmoid_3 = None
        slice_336: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_61, 1, 3, 4);  slice_336 = None
        slice_scatter_88: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_61, copy_29, 1, 3, 4);  slice_scatter_61 = copy_29 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_344: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_64, 1, 3, 4)
        copy_30: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_344, clamp_min_15);  slice_344 = clamp_min_15 = None
        slice_347: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_64, 1, 3, 4);  slice_347 = None
        slice_scatter_91: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_64, copy_30, 1, 3, 4);  slice_scatter_64 = copy_30 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_355: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_67, 1, 3, 4)
        copy_31: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_355, exp_7);  slice_355 = exp_7 = None
        slice_358: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_67, 1, 3, 4);  slice_358 = None
        slice_scatter_94: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_67, copy_31, 1, 3, 4);  slice_scatter_67 = copy_31 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_366: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_70, 1, 3, 4)
        copy_32: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_366, clamp_min_19);  slice_366 = None
        slice_369: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_70, 1, 3, 4);  slice_369 = None
        slice_scatter_97: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_70, copy_32, 1, 3, 4);  slice_scatter_70 = copy_32 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_377: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_73, 1, 3, 4)
        copy_33: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_377, add_25);  slice_377 = None
        slice_380: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_73, 1, 3, 4);  slice_380 = None
        slice_scatter_100: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_73, copy_33, 1, 3, 4);  slice_scatter_73 = copy_33 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_388: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_76, 1, 3, 4)
        copy_34: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_388, clamp_min_16);  slice_388 = None
        slice_391: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_76, 1, 3, 4);  slice_391 = None
        slice_scatter_103: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_76, copy_34, 1, 3, 4);  slice_scatter_76 = copy_34 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_399: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_79, 1, 3, 4)
        copy_35: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_399, add_24);  slice_399 = None
        slice_402: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_79, 1, 3, 4);  slice_402 = None
        slice_scatter_106: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_79, copy_35, 1, 3, 4);  slice_scatter_79 = copy_35 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_8: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_3)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_20: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_8, 1e-06);  exp_8 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_407: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 4, 5)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_410: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 4, 5)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_413: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 4, 5)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_8: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_407, clamp_min_20);  slice_407 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_56: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_24, 0.95);  add_24 = None
        mul_57: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_410, 0.05);  slice_410 = None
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
        clamp_min_21: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_34, 0.0);  add_34 = None
        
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
        mul_66: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_32, slice_413);  slice_413 = None
        mul_67: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_66, sub_16);  mul_66 = sub_16 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_68: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_67, 0.02);  mul_67 = None
        add_39: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_3, mul_68);  clamp_max_3 = mul_68 = None
        clamp_min_23: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_39, -8.0);  add_39 = None
        clamp_max_4: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_23, 8.0);  clamp_min_23 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_9: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_4)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_19: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_9)
        mul_69: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_19, add_37);  sub_19 = add_37 = None
        clamp_min_24: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_69, 1e-06);  mul_69 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_419: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_82, 1, 4, 5)
        copy_36: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_419, div_9);  slice_419 = div_9 = None
        slice_422: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_82, 1, 4, 5);  slice_422 = None
        slice_scatter_109: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_82, copy_36, 1, 4, 5);  slice_scatter_82 = copy_36 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_430: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_85, 1, 4, 5)
        copy_37: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_430, div_8);  slice_430 = div_8 = None
        slice_433: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_85, 1, 4, 5);  slice_433 = None
        slice_scatter_112: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_85, copy_37, 1, 4, 5);  slice_scatter_85 = copy_37 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_441: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_88, 1, 4, 5)
        copy_38: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_441, sigmoid_4);  slice_441 = sigmoid_4 = None
        slice_444: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_88, 1, 4, 5);  slice_444 = None
        slice_scatter_115: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_88, copy_38, 1, 4, 5);  slice_scatter_88 = copy_38 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_452: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_91, 1, 4, 5)
        copy_39: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_452, clamp_min_20);  slice_452 = clamp_min_20 = None
        slice_455: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_91, 1, 4, 5);  slice_455 = None
        slice_scatter_118: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_91, copy_39, 1, 4, 5);  slice_scatter_91 = copy_39 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_463: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_94, 1, 4, 5)
        copy_40: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_463, exp_9);  slice_463 = exp_9 = None
        slice_466: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_94, 1, 4, 5);  slice_466 = None
        slice_scatter_121: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_94, copy_40, 1, 4, 5);  slice_scatter_94 = copy_40 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_474: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_97, 1, 4, 5)
        copy_41: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_474, clamp_min_24);  slice_474 = None
        slice_477: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_97, 1, 4, 5);  slice_477 = None
        slice_scatter_124: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_97, copy_41, 1, 4, 5);  slice_scatter_97 = copy_41 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_485: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_100, 1, 4, 5)
        copy_42: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_485, add_33);  slice_485 = None
        slice_488: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_100, 1, 4, 5);  slice_488 = None
        slice_scatter_127: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_100, copy_42, 1, 4, 5);  slice_scatter_100 = copy_42 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_496: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_103, 1, 4, 5)
        copy_43: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_496, clamp_min_21);  slice_496 = None
        slice_499: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_103, 1, 4, 5);  slice_499 = None
        slice_scatter_130: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_103, copy_43, 1, 4, 5);  slice_scatter_103 = copy_43 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_507: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_106, 1, 4, 5)
        copy_44: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_507, add_32);  slice_507 = None
        slice_510: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_106, 1, 4, 5);  slice_510 = None
        slice_scatter_133: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_106, copy_44, 1, 4, 5);  slice_scatter_106 = copy_44 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_10: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_4)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_25: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_10, 1e-06);  exp_10 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_515: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 5, 6)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_518: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 5, 6)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_521: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 5, 6)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_10: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_515, clamp_min_25);  slice_515 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_70: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_32, 0.95);  add_32 = None
        mul_71: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_518, 0.05);  slice_518 = None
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
        clamp_min_26: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_42, 0.0);  add_42 = None
        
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
        mul_80: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_40, slice_521);  slice_521 = None
        mul_81: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_80, sub_20);  mul_80 = sub_20 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_82: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_81, 0.02);  mul_81 = None
        add_47: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_4, mul_82);  clamp_max_4 = mul_82 = None
        clamp_min_28: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_47, -8.0);  add_47 = None
        clamp_max_5: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_28, 8.0);  clamp_min_28 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_11: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_5)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_23: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_11)
        mul_83: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_23, add_45);  sub_23 = add_45 = None
        clamp_min_29: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_83, 1e-06);  mul_83 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_527: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_109, 1, 5, 6)
        copy_45: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_527, div_11);  slice_527 = div_11 = None
        slice_530: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_109, 1, 5, 6);  slice_530 = None
        slice_scatter_136: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_109, copy_45, 1, 5, 6);  slice_scatter_109 = copy_45 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_538: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_112, 1, 5, 6)
        copy_46: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_538, div_10);  slice_538 = div_10 = None
        slice_541: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_112, 1, 5, 6);  slice_541 = None
        slice_scatter_139: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_112, copy_46, 1, 5, 6);  slice_scatter_112 = copy_46 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_549: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_115, 1, 5, 6)
        copy_47: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_549, sigmoid_5);  slice_549 = sigmoid_5 = None
        slice_552: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_115, 1, 5, 6);  slice_552 = None
        slice_scatter_142: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_115, copy_47, 1, 5, 6);  slice_scatter_115 = copy_47 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_560: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_118, 1, 5, 6)
        copy_48: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_560, clamp_min_25);  slice_560 = clamp_min_25 = None
        slice_563: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_118, 1, 5, 6);  slice_563 = None
        slice_scatter_145: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_118, copy_48, 1, 5, 6);  slice_scatter_118 = copy_48 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_571: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_121, 1, 5, 6)
        copy_49: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_571, exp_11);  slice_571 = exp_11 = None
        slice_574: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_121, 1, 5, 6);  slice_574 = None
        slice_scatter_148: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_121, copy_49, 1, 5, 6);  slice_scatter_121 = copy_49 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_582: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_124, 1, 5, 6)
        copy_50: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_582, clamp_min_29);  slice_582 = None
        slice_585: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_124, 1, 5, 6);  slice_585 = None
        slice_scatter_151: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_124, copy_50, 1, 5, 6);  slice_scatter_124 = copy_50 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_593: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_127, 1, 5, 6)
        copy_51: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_593, add_41);  slice_593 = None
        slice_596: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_127, 1, 5, 6);  slice_596 = None
        slice_scatter_154: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_127, copy_51, 1, 5, 6);  slice_scatter_127 = copy_51 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_604: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_130, 1, 5, 6)
        copy_52: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_604, clamp_min_26);  slice_604 = None
        slice_607: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_130, 1, 5, 6);  slice_607 = None
        slice_scatter_157: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_130, copy_52, 1, 5, 6);  slice_scatter_130 = copy_52 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_615: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_133, 1, 5, 6)
        copy_53: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_615, add_40);  slice_615 = None
        slice_618: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_133, 1, 5, 6);  slice_618 = None
        slice_scatter_160: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_133, copy_53, 1, 5, 6);  slice_scatter_133 = copy_53 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_12: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_5)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_30: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_12, 1e-06);  exp_12 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_623: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 6, 7)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_626: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 6, 7)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_629: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 6, 7)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_12: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_623, clamp_min_30);  slice_623 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_84: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_40, 0.95);  add_40 = None
        mul_85: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_626, 0.05);  slice_626 = None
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
        clamp_min_31: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_50, 0.0);  add_50 = None
        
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
        mul_94: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_48, slice_629);  slice_629 = None
        mul_95: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_94, sub_24);  mul_94 = sub_24 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_96: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_95, 0.02);  mul_95 = None
        add_55: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_5, mul_96);  clamp_max_5 = mul_96 = None
        clamp_min_33: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_55, -8.0);  add_55 = None
        clamp_max_6: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_33, 8.0);  clamp_min_33 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_13: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_6)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_27: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_13)
        mul_97: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_27, add_53);  sub_27 = add_53 = None
        clamp_min_34: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_97, 1e-06);  mul_97 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_635: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_136, 1, 6, 7)
        copy_54: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_635, div_13);  slice_635 = div_13 = None
        slice_638: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_136, 1, 6, 7);  slice_638 = None
        slice_scatter_163: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_136, copy_54, 1, 6, 7);  slice_scatter_136 = copy_54 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_646: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_139, 1, 6, 7)
        copy_55: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_646, div_12);  slice_646 = div_12 = None
        slice_649: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_139, 1, 6, 7);  slice_649 = None
        slice_scatter_166: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_139, copy_55, 1, 6, 7);  slice_scatter_139 = copy_55 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_657: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_142, 1, 6, 7)
        copy_56: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_657, sigmoid_6);  slice_657 = sigmoid_6 = None
        slice_660: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_142, 1, 6, 7);  slice_660 = None
        slice_scatter_169: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_142, copy_56, 1, 6, 7);  slice_scatter_142 = copy_56 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_668: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_145, 1, 6, 7)
        copy_57: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_668, clamp_min_30);  slice_668 = clamp_min_30 = None
        slice_671: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_145, 1, 6, 7);  slice_671 = None
        slice_scatter_172: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_145, copy_57, 1, 6, 7);  slice_scatter_145 = copy_57 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_679: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_148, 1, 6, 7)
        copy_58: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_679, exp_13);  slice_679 = exp_13 = None
        slice_682: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_148, 1, 6, 7);  slice_682 = None
        slice_scatter_175: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_148, copy_58, 1, 6, 7);  slice_scatter_148 = copy_58 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_690: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_151, 1, 6, 7)
        copy_59: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_690, clamp_min_34);  slice_690 = None
        slice_693: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_151, 1, 6, 7);  slice_693 = None
        slice_scatter_178: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_151, copy_59, 1, 6, 7);  slice_scatter_151 = copy_59 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_701: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_154, 1, 6, 7)
        copy_60: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_701, add_49);  slice_701 = None
        slice_704: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_154, 1, 6, 7);  slice_704 = None
        slice_scatter_181: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_154, copy_60, 1, 6, 7);  slice_scatter_154 = copy_60 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_712: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_157, 1, 6, 7)
        copy_61: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_712, clamp_min_31);  slice_712 = None
        slice_715: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_157, 1, 6, 7);  slice_715 = None
        slice_scatter_184: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_157, copy_61, 1, 6, 7);  slice_scatter_157 = copy_61 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_723: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_160, 1, 6, 7)
        copy_62: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_723, add_48);  slice_723 = None
        slice_726: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_160, 1, 6, 7);  slice_726 = None
        slice_scatter_187: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_160, copy_62, 1, 6, 7);  slice_scatter_160 = copy_62 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_14: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_6)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_35: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_14, 1e-06);  exp_14 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_731: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 7, 8)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_734: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 7, 8)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_737: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 7, 8)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_14: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_731, clamp_min_35);  slice_731 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_98: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_48, 0.95);  add_48 = None
        mul_99: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_734, 0.05);  slice_734 = None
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
        clamp_min_36: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_58, 0.0);  add_58 = None
        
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
        mul_108: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_56, slice_737);  slice_737 = None
        mul_109: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_108, sub_28);  mul_108 = sub_28 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_110: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_109, 0.02);  mul_109 = None
        add_63: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_6, mul_110);  clamp_max_6 = mul_110 = None
        clamp_min_38: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_63, -8.0);  add_63 = None
        clamp_max_7: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_38, 8.0);  clamp_min_38 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_15: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_7)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_31: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_15)
        mul_111: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_31, add_61);  sub_31 = add_61 = None
        clamp_min_39: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_111, 1e-06);  mul_111 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_743: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_163, 1, 7, 8)
        copy_63: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_743, div_15);  slice_743 = div_15 = None
        slice_746: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_163, 1, 7, 8);  slice_746 = None
        slice_scatter_190: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_163, copy_63, 1, 7, 8);  slice_scatter_163 = copy_63 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_754: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_166, 1, 7, 8)
        copy_64: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_754, div_14);  slice_754 = div_14 = None
        slice_757: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_166, 1, 7, 8);  slice_757 = None
        slice_scatter_193: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_166, copy_64, 1, 7, 8);  slice_scatter_166 = copy_64 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_765: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_169, 1, 7, 8)
        copy_65: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_765, sigmoid_7);  slice_765 = sigmoid_7 = None
        slice_768: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_169, 1, 7, 8);  slice_768 = None
        slice_scatter_196: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_169, copy_65, 1, 7, 8);  slice_scatter_169 = copy_65 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_776: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_172, 1, 7, 8)
        copy_66: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_776, clamp_min_35);  slice_776 = clamp_min_35 = None
        slice_779: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_172, 1, 7, 8);  slice_779 = None
        slice_scatter_199: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_172, copy_66, 1, 7, 8);  slice_scatter_172 = copy_66 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_787: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_175, 1, 7, 8)
        copy_67: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_787, exp_15);  slice_787 = exp_15 = None
        slice_790: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_175, 1, 7, 8);  slice_790 = None
        slice_scatter_202: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_175, copy_67, 1, 7, 8);  slice_scatter_175 = copy_67 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_798: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_178, 1, 7, 8)
        copy_68: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_798, clamp_min_39);  slice_798 = None
        slice_801: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_178, 1, 7, 8);  slice_801 = None
        slice_scatter_205: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_178, copy_68, 1, 7, 8);  slice_scatter_178 = copy_68 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_809: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_181, 1, 7, 8)
        copy_69: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_809, add_57);  slice_809 = None
        slice_812: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_181, 1, 7, 8);  slice_812 = None
        slice_scatter_208: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_181, copy_69, 1, 7, 8);  slice_scatter_181 = copy_69 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_820: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_184, 1, 7, 8)
        copy_70: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_820, clamp_min_36);  slice_820 = None
        slice_823: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_184, 1, 7, 8);  slice_823 = None
        slice_scatter_211: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_184, copy_70, 1, 7, 8);  slice_scatter_184 = copy_70 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_831: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_187, 1, 7, 8)
        copy_71: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_831, add_56);  slice_831 = None
        slice_834: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_187, 1, 7, 8);  slice_834 = None
        slice_scatter_214: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_187, copy_71, 1, 7, 8);  slice_scatter_187 = copy_71 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_16: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_7)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_40: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_16, 1e-06);  exp_16 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_839: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 8, 9)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_842: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 8, 9)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_845: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 8, 9)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_16: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_839, clamp_min_40);  slice_839 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_112: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_56, 0.95);  add_56 = None
        mul_113: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_842, 0.05);  slice_842 = None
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
        clamp_min_41: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_66, 0.0);  add_66 = None
        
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
        mul_122: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_64, slice_845);  slice_845 = None
        mul_123: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_122, sub_32);  mul_122 = sub_32 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_124: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_123, 0.02);  mul_123 = None
        add_71: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_7, mul_124);  clamp_max_7 = mul_124 = None
        clamp_min_43: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_71, -8.0);  add_71 = None
        clamp_max_8: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_43, 8.0);  clamp_min_43 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_17: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_8)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_35: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_17)
        mul_125: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_35, add_69);  sub_35 = add_69 = None
        clamp_min_44: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_125, 1e-06);  mul_125 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_851: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_190, 1, 8, 9)
        copy_72: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_851, div_17);  slice_851 = div_17 = None
        slice_854: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_190, 1, 8, 9);  slice_854 = None
        slice_scatter_217: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_190, copy_72, 1, 8, 9);  slice_scatter_190 = copy_72 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_862: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_193, 1, 8, 9)
        copy_73: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_862, div_16);  slice_862 = div_16 = None
        slice_865: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_193, 1, 8, 9);  slice_865 = None
        slice_scatter_220: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_193, copy_73, 1, 8, 9);  slice_scatter_193 = copy_73 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_873: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_196, 1, 8, 9)
        copy_74: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_873, sigmoid_8);  slice_873 = sigmoid_8 = None
        slice_876: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_196, 1, 8, 9);  slice_876 = None
        slice_scatter_223: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_196, copy_74, 1, 8, 9);  slice_scatter_196 = copy_74 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_884: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_199, 1, 8, 9)
        copy_75: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_884, clamp_min_40);  slice_884 = clamp_min_40 = None
        slice_887: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_199, 1, 8, 9);  slice_887 = None
        slice_scatter_226: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_199, copy_75, 1, 8, 9);  slice_scatter_199 = copy_75 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_895: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_202, 1, 8, 9)
        copy_76: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_895, exp_17);  slice_895 = exp_17 = None
        slice_898: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_202, 1, 8, 9);  slice_898 = None
        slice_scatter_229: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_202, copy_76, 1, 8, 9);  slice_scatter_202 = copy_76 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_906: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_205, 1, 8, 9)
        copy_77: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_906, clamp_min_44);  slice_906 = None
        slice_909: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_205, 1, 8, 9);  slice_909 = None
        slice_scatter_232: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_205, copy_77, 1, 8, 9);  slice_scatter_205 = copy_77 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_917: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_208, 1, 8, 9)
        copy_78: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_917, add_65);  slice_917 = None
        slice_920: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_208, 1, 8, 9);  slice_920 = None
        slice_scatter_235: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_208, copy_78, 1, 8, 9);  slice_scatter_208 = copy_78 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_928: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_211, 1, 8, 9)
        copy_79: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_928, clamp_min_41);  slice_928 = None
        slice_931: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_211, 1, 8, 9);  slice_931 = None
        slice_scatter_238: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_211, copy_79, 1, 8, 9);  slice_scatter_211 = copy_79 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_939: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_214, 1, 8, 9)
        copy_80: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_939, add_64);  slice_939 = None
        slice_942: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_214, 1, 8, 9);  slice_942 = None
        slice_scatter_241: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_214, copy_80, 1, 8, 9);  slice_scatter_214 = copy_80 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_18: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_8)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_45: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_18, 1e-06);  exp_18 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_947: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 9, 10)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_950: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 9, 10)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_953: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 9, 10)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_18: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_947, clamp_min_45);  slice_947 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_126: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_64, 0.95);  add_64 = None
        mul_127: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_950, 0.05);  slice_950 = None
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
        clamp_min_46: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_74, 0.0);  add_74 = None
        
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
        mul_136: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_72, slice_953);  slice_953 = None
        mul_137: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_136, sub_36);  mul_136 = sub_36 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_138: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_137, 0.02);  mul_137 = None
        add_79: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_8, mul_138);  clamp_max_8 = mul_138 = None
        clamp_min_48: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_79, -8.0);  add_79 = None
        clamp_max_9: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_48, 8.0);  clamp_min_48 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_19: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_9)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_39: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_19)
        mul_139: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_39, add_77);  sub_39 = add_77 = None
        clamp_min_49: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_139, 1e-06);  mul_139 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_959: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_217, 1, 9, 10)
        copy_81: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_959, div_19);  slice_959 = div_19 = None
        slice_962: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_217, 1, 9, 10);  slice_962 = None
        slice_scatter_244: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_217, copy_81, 1, 9, 10);  slice_scatter_217 = copy_81 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_970: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_220, 1, 9, 10)
        copy_82: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_970, div_18);  slice_970 = div_18 = None
        slice_973: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_220, 1, 9, 10);  slice_973 = None
        slice_scatter_247: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_220, copy_82, 1, 9, 10);  slice_scatter_220 = copy_82 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_981: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_223, 1, 9, 10)
        copy_83: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_981, sigmoid_9);  slice_981 = sigmoid_9 = None
        slice_984: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_223, 1, 9, 10);  slice_984 = None
        slice_scatter_250: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_223, copy_83, 1, 9, 10);  slice_scatter_223 = copy_83 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_992: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_226, 1, 9, 10)
        copy_84: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_992, clamp_min_45);  slice_992 = clamp_min_45 = None
        slice_995: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_226, 1, 9, 10);  slice_995 = None
        slice_scatter_253: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_226, copy_84, 1, 9, 10);  slice_scatter_226 = copy_84 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1003: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_229, 1, 9, 10)
        copy_85: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1003, exp_19);  slice_1003 = exp_19 = None
        slice_1006: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_229, 1, 9, 10);  slice_1006 = None
        slice_scatter_256: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_229, copy_85, 1, 9, 10);  slice_scatter_229 = copy_85 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1014: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_232, 1, 9, 10)
        copy_86: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1014, clamp_min_49);  slice_1014 = None
        slice_1017: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_232, 1, 9, 10);  slice_1017 = None
        slice_scatter_259: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_232, copy_86, 1, 9, 10);  slice_scatter_232 = copy_86 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1025: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_235, 1, 9, 10)
        copy_87: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1025, add_73);  slice_1025 = None
        slice_1028: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_235, 1, 9, 10);  slice_1028 = None
        slice_scatter_262: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_235, copy_87, 1, 9, 10);  slice_scatter_235 = copy_87 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1036: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_238, 1, 9, 10)
        copy_88: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1036, clamp_min_46);  slice_1036 = None
        slice_1039: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_238, 1, 9, 10);  slice_1039 = None
        slice_scatter_265: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_238, copy_88, 1, 9, 10);  slice_scatter_238 = copy_88 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1047: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_241, 1, 9, 10)
        copy_89: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1047, add_72);  slice_1047 = None
        slice_1050: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_241, 1, 9, 10);  slice_1050 = None
        slice_scatter_268: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_241, copy_89, 1, 9, 10);  slice_scatter_241 = copy_89 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_20: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_9)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_50: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_20, 1e-06);  exp_20 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_1055: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 10, 11)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_1058: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 10, 11)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_1061: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 10, 11)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_20: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_1055, clamp_min_50);  slice_1055 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_140: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_72, 0.95);  add_72 = None
        mul_141: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_1058, 0.05);  slice_1058 = None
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
        clamp_min_51: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_82, 0.0);  add_82 = None
        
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
        mul_150: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_80, slice_1061);  slice_1061 = None
        mul_151: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_150, sub_40);  mul_150 = sub_40 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_152: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_151, 0.02);  mul_151 = None
        add_87: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_9, mul_152);  clamp_max_9 = mul_152 = None
        clamp_min_53: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_87, -8.0);  add_87 = None
        clamp_max_10: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_53, 8.0);  clamp_min_53 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_21: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_10)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_43: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_21)
        mul_153: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_43, add_85);  sub_43 = add_85 = None
        clamp_min_54: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_153, 1e-06);  mul_153 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_1067: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_244, 1, 10, 11)
        copy_90: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1067, div_21);  slice_1067 = div_21 = None
        slice_1070: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_244, 1, 10, 11);  slice_1070 = None
        slice_scatter_271: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_244, copy_90, 1, 10, 11);  slice_scatter_244 = copy_90 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_1078: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_247, 1, 10, 11)
        copy_91: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1078, div_20);  slice_1078 = div_20 = None
        slice_1081: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_247, 1, 10, 11);  slice_1081 = None
        slice_scatter_274: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_247, copy_91, 1, 10, 11);  slice_scatter_247 = copy_91 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_1089: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_250, 1, 10, 11)
        copy_92: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1089, sigmoid_10);  slice_1089 = sigmoid_10 = None
        slice_1092: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_250, 1, 10, 11);  slice_1092 = None
        slice_scatter_277: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_250, copy_92, 1, 10, 11);  slice_scatter_250 = copy_92 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_1100: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_253, 1, 10, 11)
        copy_93: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1100, clamp_min_50);  slice_1100 = clamp_min_50 = None
        slice_1103: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_253, 1, 10, 11);  slice_1103 = None
        slice_scatter_280: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_253, copy_93, 1, 10, 11);  slice_scatter_253 = copy_93 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1111: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_256, 1, 10, 11)
        copy_94: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1111, exp_21);  slice_1111 = exp_21 = None
        slice_1114: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_256, 1, 10, 11);  slice_1114 = None
        slice_scatter_283: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_256, copy_94, 1, 10, 11);  slice_scatter_256 = copy_94 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1122: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_259, 1, 10, 11)
        copy_95: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1122, clamp_min_54);  slice_1122 = None
        slice_1125: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_259, 1, 10, 11);  slice_1125 = None
        slice_scatter_286: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_259, copy_95, 1, 10, 11);  slice_scatter_259 = copy_95 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1133: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_262, 1, 10, 11)
        copy_96: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1133, add_81);  slice_1133 = None
        slice_1136: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_262, 1, 10, 11);  slice_1136 = None
        slice_scatter_289: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_262, copy_96, 1, 10, 11);  slice_scatter_262 = copy_96 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1144: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_265, 1, 10, 11)
        copy_97: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1144, clamp_min_51);  slice_1144 = None
        slice_1147: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_265, 1, 10, 11);  slice_1147 = None
        slice_scatter_292: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_265, copy_97, 1, 10, 11);  slice_scatter_265 = copy_97 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1155: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_268, 1, 10, 11)
        copy_98: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1155, add_80);  slice_1155 = None
        slice_1158: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_268, 1, 10, 11);  slice_1158 = None
        slice_scatter_295: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_268, copy_98, 1, 10, 11);  slice_scatter_268 = copy_98 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_22: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_10)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_55: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_22, 1e-06);  exp_22 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_1163: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 11, 12)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_1166: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 11, 12)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_1169: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 11, 12)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_22: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_1163, clamp_min_55);  slice_1163 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_154: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_80, 0.95);  add_80 = None
        mul_155: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_1166, 0.05);  slice_1166 = None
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
        clamp_min_56: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_90, 0.0);  add_90 = None
        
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
        mul_164: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_88, slice_1169);  slice_1169 = None
        mul_165: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_164, sub_44);  mul_164 = sub_44 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_166: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_165, 0.02);  mul_165 = None
        add_95: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_10, mul_166);  clamp_max_10 = mul_166 = None
        clamp_min_58: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_95, -8.0);  add_95 = None
        clamp_max_11: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_58, 8.0);  clamp_min_58 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_23: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_11)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_47: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_23)
        mul_167: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_47, add_93);  sub_47 = add_93 = None
        clamp_min_59: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_167, 1e-06);  mul_167 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_1175: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_271, 1, 11, 12)
        copy_99: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1175, div_23);  slice_1175 = div_23 = None
        slice_1178: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_271, 1, 11, 12);  slice_1178 = None
        slice_scatter_298: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_271, copy_99, 1, 11, 12);  slice_scatter_271 = copy_99 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_1186: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_274, 1, 11, 12)
        copy_100: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1186, div_22);  slice_1186 = div_22 = None
        slice_1189: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_274, 1, 11, 12);  slice_1189 = None
        slice_scatter_301: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_274, copy_100, 1, 11, 12);  slice_scatter_274 = copy_100 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_1197: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_277, 1, 11, 12)
        copy_101: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1197, sigmoid_11);  slice_1197 = sigmoid_11 = None
        slice_1200: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_277, 1, 11, 12);  slice_1200 = None
        slice_scatter_304: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_277, copy_101, 1, 11, 12);  slice_scatter_277 = copy_101 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_1208: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_280, 1, 11, 12)
        copy_102: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1208, clamp_min_55);  slice_1208 = clamp_min_55 = None
        slice_1211: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_280, 1, 11, 12);  slice_1211 = None
        slice_scatter_307: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_280, copy_102, 1, 11, 12);  slice_scatter_280 = copy_102 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1219: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_283, 1, 11, 12)
        copy_103: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1219, exp_23);  slice_1219 = exp_23 = None
        slice_1222: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_283, 1, 11, 12);  slice_1222 = None
        slice_scatter_310: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_283, copy_103, 1, 11, 12);  slice_scatter_283 = copy_103 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1230: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_286, 1, 11, 12)
        copy_104: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1230, clamp_min_59);  slice_1230 = None
        slice_1233: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_286, 1, 11, 12);  slice_1233 = None
        slice_scatter_313: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_286, copy_104, 1, 11, 12);  slice_scatter_286 = copy_104 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1241: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_289, 1, 11, 12)
        copy_105: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1241, add_89);  slice_1241 = None
        slice_1244: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_289, 1, 11, 12);  slice_1244 = None
        slice_scatter_316: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_289, copy_105, 1, 11, 12);  slice_scatter_289 = copy_105 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1252: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_292, 1, 11, 12)
        copy_106: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1252, clamp_min_56);  slice_1252 = None
        slice_1255: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_292, 1, 11, 12);  slice_1255 = None
        slice_scatter_319: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_292, copy_106, 1, 11, 12);  slice_scatter_292 = copy_106 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1263: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_295, 1, 11, 12)
        copy_107: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1263, add_88);  slice_1263 = None
        slice_1266: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_295, 1, 11, 12);  slice_1266 = None
        slice_scatter_322: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_295, copy_107, 1, 11, 12);  slice_scatter_295 = copy_107 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_24: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_11)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_60: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_24, 1e-06);  exp_24 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_1271: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 12, 13)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_1274: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 12, 13)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_1277: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 12, 13)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_24: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_1271, clamp_min_60);  slice_1271 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_168: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_88, 0.95);  add_88 = None
        mul_169: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_1274, 0.05);  slice_1274 = None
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
        clamp_min_61: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_98, 0.0);  add_98 = None
        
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
        mul_178: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_96, slice_1277);  slice_1277 = None
        mul_179: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_178, sub_48);  mul_178 = sub_48 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_180: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_179, 0.02);  mul_179 = None
        add_103: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_11, mul_180);  clamp_max_11 = mul_180 = None
        clamp_min_63: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_103, -8.0);  add_103 = None
        clamp_max_12: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_63, 8.0);  clamp_min_63 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_25: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_12)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_51: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_25)
        mul_181: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_51, add_101);  sub_51 = add_101 = None
        clamp_min_64: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_181, 1e-06);  mul_181 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_1283: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_298, 1, 12, 13)
        copy_108: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1283, div_25);  slice_1283 = div_25 = None
        slice_1286: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_298, 1, 12, 13);  slice_1286 = None
        slice_scatter_325: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_298, copy_108, 1, 12, 13);  slice_scatter_298 = copy_108 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_1294: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_301, 1, 12, 13)
        copy_109: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1294, div_24);  slice_1294 = div_24 = None
        slice_1297: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_301, 1, 12, 13);  slice_1297 = None
        slice_scatter_328: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_301, copy_109, 1, 12, 13);  slice_scatter_301 = copy_109 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_1305: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_304, 1, 12, 13)
        copy_110: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1305, sigmoid_12);  slice_1305 = sigmoid_12 = None
        slice_1308: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_304, 1, 12, 13);  slice_1308 = None
        slice_scatter_331: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_304, copy_110, 1, 12, 13);  slice_scatter_304 = copy_110 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_1316: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_307, 1, 12, 13)
        copy_111: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1316, clamp_min_60);  slice_1316 = clamp_min_60 = None
        slice_1319: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_307, 1, 12, 13);  slice_1319 = None
        slice_scatter_334: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_307, copy_111, 1, 12, 13);  slice_scatter_307 = copy_111 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1327: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_310, 1, 12, 13)
        copy_112: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1327, exp_25);  slice_1327 = exp_25 = None
        slice_1330: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_310, 1, 12, 13);  slice_1330 = None
        slice_scatter_337: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_310, copy_112, 1, 12, 13);  slice_scatter_310 = copy_112 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1338: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_313, 1, 12, 13)
        copy_113: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1338, clamp_min_64);  slice_1338 = None
        slice_1341: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_313, 1, 12, 13);  slice_1341 = None
        slice_scatter_340: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_313, copy_113, 1, 12, 13);  slice_scatter_313 = copy_113 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1349: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_316, 1, 12, 13)
        copy_114: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1349, add_97);  slice_1349 = None
        slice_1352: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_316, 1, 12, 13);  slice_1352 = None
        slice_scatter_343: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_316, copy_114, 1, 12, 13);  slice_scatter_316 = copy_114 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1360: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_319, 1, 12, 13)
        copy_115: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1360, clamp_min_61);  slice_1360 = None
        slice_1363: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_319, 1, 12, 13);  slice_1363 = None
        slice_scatter_346: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_319, copy_115, 1, 12, 13);  slice_scatter_319 = copy_115 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1371: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_322, 1, 12, 13)
        copy_116: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1371, add_96);  slice_1371 = None
        slice_1374: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_322, 1, 12, 13);  slice_1374 = None
        slice_scatter_349: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_322, copy_116, 1, 12, 13);  slice_scatter_322 = copy_116 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_26: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_12)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_65: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_26, 1e-06);  exp_26 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_1379: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 13, 14)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_1382: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 13, 14)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_1385: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 13, 14)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_26: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_1379, clamp_min_65);  slice_1379 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_182: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_96, 0.95);  add_96 = None
        mul_183: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_1382, 0.05);  slice_1382 = None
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
        clamp_min_66: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_106, 0.0);  add_106 = None
        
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
        mul_192: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_104, slice_1385);  slice_1385 = None
        mul_193: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_192, sub_52);  mul_192 = sub_52 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_194: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_193, 0.02);  mul_193 = None
        add_111: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_12, mul_194);  clamp_max_12 = mul_194 = None
        clamp_min_68: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_111, -8.0);  add_111 = None
        clamp_max_13: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_68, 8.0);  clamp_min_68 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_27: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_13)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_55: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_27)
        mul_195: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_55, add_109);  sub_55 = add_109 = None
        clamp_min_69: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_195, 1e-06);  mul_195 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_1391: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_325, 1, 13, 14)
        copy_117: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1391, div_27);  slice_1391 = div_27 = None
        slice_1394: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_325, 1, 13, 14);  slice_1394 = None
        slice_scatter_352: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_325, copy_117, 1, 13, 14);  slice_scatter_325 = copy_117 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_1402: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_328, 1, 13, 14)
        copy_118: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1402, div_26);  slice_1402 = div_26 = None
        slice_1405: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_328, 1, 13, 14);  slice_1405 = None
        slice_scatter_355: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_328, copy_118, 1, 13, 14);  slice_scatter_328 = copy_118 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_1413: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_331, 1, 13, 14)
        copy_119: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1413, sigmoid_13);  slice_1413 = sigmoid_13 = None
        slice_1416: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_331, 1, 13, 14);  slice_1416 = None
        slice_scatter_358: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_331, copy_119, 1, 13, 14);  slice_scatter_331 = copy_119 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_1424: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_334, 1, 13, 14)
        copy_120: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1424, clamp_min_65);  slice_1424 = clamp_min_65 = None
        slice_1427: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_334, 1, 13, 14);  slice_1427 = None
        slice_scatter_361: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_334, copy_120, 1, 13, 14);  slice_scatter_334 = copy_120 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1435: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_337, 1, 13, 14)
        copy_121: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1435, exp_27);  slice_1435 = exp_27 = None
        slice_1438: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_337, 1, 13, 14);  slice_1438 = None
        slice_scatter_364: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_337, copy_121, 1, 13, 14);  slice_scatter_337 = copy_121 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1446: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_340, 1, 13, 14)
        copy_122: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1446, clamp_min_69);  slice_1446 = None
        slice_1449: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_340, 1, 13, 14);  slice_1449 = None
        slice_scatter_367: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_340, copy_122, 1, 13, 14);  slice_scatter_340 = copy_122 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1457: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_343, 1, 13, 14)
        copy_123: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1457, add_105);  slice_1457 = None
        slice_1460: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_343, 1, 13, 14);  slice_1460 = None
        slice_scatter_370: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_343, copy_123, 1, 13, 14);  slice_scatter_343 = copy_123 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1468: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_346, 1, 13, 14)
        copy_124: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1468, clamp_min_66);  slice_1468 = None
        slice_1471: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_346, 1, 13, 14);  slice_1471 = None
        slice_scatter_373: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_346, copy_124, 1, 13, 14);  slice_scatter_346 = copy_124 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1479: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_349, 1, 13, 14)
        copy_125: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1479, add_104);  slice_1479 = None
        slice_1482: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_349, 1, 13, 14);  slice_1482 = None
        slice_scatter_376: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_349, copy_125, 1, 13, 14);  slice_scatter_349 = copy_125 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_28: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_13)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_70: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_28, 1e-06);  exp_28 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_1487: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 14, 15)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_1490: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 14, 15)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_1493: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 14, 15)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_28: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_1487, clamp_min_70);  slice_1487 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_196: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_104, 0.95);  add_104 = None
        mul_197: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_1490, 0.05);  slice_1490 = None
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
        clamp_min_71: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_114, 0.0);  add_114 = None
        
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
        mul_206: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_112, slice_1493);  slice_1493 = None
        mul_207: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_206, sub_56);  mul_206 = sub_56 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_208: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_207, 0.02);  mul_207 = None
        add_119: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_13, mul_208);  clamp_max_13 = mul_208 = None
        clamp_min_73: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_119, -8.0);  add_119 = None
        clamp_max_14: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_73, 8.0);  clamp_min_73 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_29: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_14)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_59: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_29)
        mul_209: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_59, add_117);  sub_59 = add_117 = None
        clamp_min_74: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_209, 1e-06);  mul_209 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_1499: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_352, 1, 14, 15)
        copy_126: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1499, div_29);  slice_1499 = div_29 = None
        slice_1502: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_352, 1, 14, 15);  slice_1502 = None
        slice_scatter_379: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_352, copy_126, 1, 14, 15);  slice_scatter_352 = copy_126 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_1510: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_355, 1, 14, 15)
        copy_127: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1510, div_28);  slice_1510 = div_28 = None
        slice_1513: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_355, 1, 14, 15);  slice_1513 = None
        slice_scatter_382: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_355, copy_127, 1, 14, 15);  slice_scatter_355 = copy_127 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_1521: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_358, 1, 14, 15)
        copy_128: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1521, sigmoid_14);  slice_1521 = sigmoid_14 = None
        slice_1524: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_358, 1, 14, 15);  slice_1524 = None
        slice_scatter_385: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_358, copy_128, 1, 14, 15);  slice_scatter_358 = copy_128 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_1532: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_361, 1, 14, 15)
        copy_129: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1532, clamp_min_70);  slice_1532 = clamp_min_70 = None
        slice_1535: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_361, 1, 14, 15);  slice_1535 = None
        slice_scatter_388: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_361, copy_129, 1, 14, 15);  slice_scatter_361 = copy_129 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1543: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_364, 1, 14, 15)
        copy_130: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1543, exp_29);  slice_1543 = exp_29 = None
        slice_1546: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_364, 1, 14, 15);  slice_1546 = None
        slice_scatter_391: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_364, copy_130, 1, 14, 15);  slice_scatter_364 = copy_130 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1554: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_367, 1, 14, 15)
        copy_131: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1554, clamp_min_74);  slice_1554 = None
        slice_1557: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_367, 1, 14, 15);  slice_1557 = None
        slice_scatter_394: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_367, copy_131, 1, 14, 15);  slice_scatter_367 = copy_131 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1565: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_370, 1, 14, 15)
        copy_132: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1565, add_113);  slice_1565 = None
        slice_1568: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_370, 1, 14, 15);  slice_1568 = None
        slice_scatter_397: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_370, copy_132, 1, 14, 15);  slice_scatter_370 = copy_132 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1576: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_373, 1, 14, 15)
        copy_133: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1576, clamp_min_71);  slice_1576 = None
        slice_1579: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_373, 1, 14, 15);  slice_1579 = None
        slice_scatter_400: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_373, copy_133, 1, 14, 15);  slice_scatter_373 = copy_133 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1587: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_376, 1, 14, 15)
        copy_134: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1587, add_112);  slice_1587 = None
        slice_1590: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_376, 1, 14, 15);  slice_1590 = None
        slice_scatter_403: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_376, copy_134, 1, 14, 15);  slice_scatter_376 = copy_134 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_30: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_14)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_75: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_30, 1e-06);  exp_30 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_1595: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 15, 16)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_1598: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 15, 16)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_1601: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 15, 16)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_30: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_1595, clamp_min_75);  slice_1595 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_210: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_112, 0.95);  add_112 = None
        mul_211: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_1598, 0.05);  slice_1598 = None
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
        clamp_min_76: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_122, 0.0);  add_122 = None
        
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
        mul_220: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_120, slice_1601);  slice_1601 = None
        mul_221: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_220, sub_60);  mul_220 = sub_60 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_222: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_221, 0.02);  mul_221 = None
        add_127: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_14, mul_222);  clamp_max_14 = mul_222 = None
        clamp_min_78: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_127, -8.0);  add_127 = None
        clamp_max_15: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_78, 8.0);  clamp_min_78 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_31: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_15)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_63: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_31)
        mul_223: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_63, add_125);  sub_63 = add_125 = None
        clamp_min_79: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_223, 1e-06);  mul_223 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_1607: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_379, 1, 15, 16)
        copy_135: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1607, div_31);  slice_1607 = div_31 = None
        slice_1610: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_379, 1, 15, 16);  slice_1610 = None
        slice_scatter_406: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_379, copy_135, 1, 15, 16);  slice_scatter_379 = copy_135 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_1618: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_382, 1, 15, 16)
        copy_136: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1618, div_30);  slice_1618 = div_30 = None
        slice_1621: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_382, 1, 15, 16);  slice_1621 = None
        slice_scatter_409: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_382, copy_136, 1, 15, 16);  slice_scatter_382 = copy_136 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_1629: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_385, 1, 15, 16)
        copy_137: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1629, sigmoid_15);  slice_1629 = sigmoid_15 = None
        slice_1632: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_385, 1, 15, 16);  slice_1632 = None
        slice_scatter_412: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_385, copy_137, 1, 15, 16);  slice_scatter_385 = copy_137 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_1640: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_388, 1, 15, 16)
        copy_138: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1640, clamp_min_75);  slice_1640 = clamp_min_75 = None
        slice_1643: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_388, 1, 15, 16);  slice_1643 = None
        slice_scatter_415: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_388, copy_138, 1, 15, 16);  slice_scatter_388 = copy_138 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1651: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_391, 1, 15, 16)
        copy_139: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1651, exp_31);  slice_1651 = exp_31 = None
        slice_1654: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_391, 1, 15, 16);  slice_1654 = None
        slice_scatter_418: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_391, copy_139, 1, 15, 16);  slice_scatter_391 = copy_139 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1662: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_394, 1, 15, 16)
        copy_140: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1662, clamp_min_79);  slice_1662 = None
        slice_1665: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_394, 1, 15, 16);  slice_1665 = None
        slice_scatter_421: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_394, copy_140, 1, 15, 16);  slice_scatter_394 = copy_140 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1673: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_397, 1, 15, 16)
        copy_141: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1673, add_121);  slice_1673 = None
        slice_1676: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_397, 1, 15, 16);  slice_1676 = None
        slice_scatter_424: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_397, copy_141, 1, 15, 16);  slice_scatter_397 = copy_141 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1684: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_400, 1, 15, 16)
        copy_142: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1684, clamp_min_76);  slice_1684 = None
        slice_1687: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_400, 1, 15, 16);  slice_1687 = None
        slice_scatter_427: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_400, copy_142, 1, 15, 16);  slice_scatter_400 = copy_142 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1695: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_403, 1, 15, 16)
        copy_143: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1695, add_120);  slice_1695 = None
        slice_1698: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_403, 1, 15, 16);  slice_1698 = None
        slice_scatter_430: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_403, copy_143, 1, 15, 16);  slice_scatter_403 = copy_143 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_32: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_15)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_80: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_32, 1e-06);  exp_32 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_1703: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 16, 17)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_1706: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 16, 17)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_1709: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 16, 17)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_32: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_1703, clamp_min_80);  slice_1703 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_224: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_120, 0.95);  add_120 = None
        mul_225: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_1706, 0.05);  slice_1706 = None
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
        clamp_min_81: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_130, 0.0);  add_130 = None
        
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
        mul_234: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_128, slice_1709);  slice_1709 = None
        mul_235: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_234, sub_64);  mul_234 = sub_64 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_236: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_235, 0.02);  mul_235 = None
        add_135: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_15, mul_236);  clamp_max_15 = mul_236 = None
        clamp_min_83: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_135, -8.0);  add_135 = None
        clamp_max_16: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_83, 8.0);  clamp_min_83 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_33: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_16)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_67: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_33)
        mul_237: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_67, add_133);  sub_67 = add_133 = None
        clamp_min_84: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_237, 1e-06);  mul_237 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_1715: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_406, 1, 16, 17)
        copy_144: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1715, div_33);  slice_1715 = div_33 = None
        slice_1718: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_406, 1, 16, 17);  slice_1718 = None
        slice_scatter_433: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_406, copy_144, 1, 16, 17);  slice_scatter_406 = copy_144 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_1726: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_409, 1, 16, 17)
        copy_145: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1726, div_32);  slice_1726 = div_32 = None
        slice_1729: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_409, 1, 16, 17);  slice_1729 = None
        slice_scatter_436: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_409, copy_145, 1, 16, 17);  slice_scatter_409 = copy_145 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_1737: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_412, 1, 16, 17)
        copy_146: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1737, sigmoid_16);  slice_1737 = sigmoid_16 = None
        slice_1740: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_412, 1, 16, 17);  slice_1740 = None
        slice_scatter_439: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_412, copy_146, 1, 16, 17);  slice_scatter_412 = copy_146 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_1748: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_415, 1, 16, 17)
        copy_147: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1748, clamp_min_80);  slice_1748 = clamp_min_80 = None
        slice_1751: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_415, 1, 16, 17);  slice_1751 = None
        slice_scatter_442: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_415, copy_147, 1, 16, 17);  slice_scatter_415 = copy_147 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1759: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_418, 1, 16, 17)
        copy_148: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1759, exp_33);  slice_1759 = exp_33 = None
        slice_1762: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_418, 1, 16, 17);  slice_1762 = None
        slice_scatter_445: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_418, copy_148, 1, 16, 17);  slice_scatter_418 = copy_148 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1770: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_421, 1, 16, 17)
        copy_149: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1770, clamp_min_84);  slice_1770 = None
        slice_1773: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_421, 1, 16, 17);  slice_1773 = None
        slice_scatter_448: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_421, copy_149, 1, 16, 17);  slice_scatter_421 = copy_149 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1781: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_424, 1, 16, 17)
        copy_150: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1781, add_129);  slice_1781 = None
        slice_1784: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_424, 1, 16, 17);  slice_1784 = None
        slice_scatter_451: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_424, copy_150, 1, 16, 17);  slice_scatter_424 = copy_150 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1792: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_427, 1, 16, 17)
        copy_151: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1792, clamp_min_81);  slice_1792 = None
        slice_1795: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_427, 1, 16, 17);  slice_1795 = None
        slice_scatter_454: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_427, copy_151, 1, 16, 17);  slice_scatter_427 = copy_151 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1803: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_430, 1, 16, 17)
        copy_152: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1803, add_128);  slice_1803 = None
        slice_1806: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_430, 1, 16, 17);  slice_1806 = None
        slice_scatter_457: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_430, copy_152, 1, 16, 17);  slice_scatter_430 = copy_152 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_34: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_16)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_85: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_34, 1e-06);  exp_34 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_1811: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 17, 18)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_1814: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 17, 18)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_1817: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 17, 18)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_34: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_1811, clamp_min_85);  slice_1811 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_238: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_128, 0.95);  add_128 = None
        mul_239: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_1814, 0.05);  slice_1814 = None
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
        clamp_min_86: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_138, 0.0);  add_138 = None
        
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
        mul_248: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_136, slice_1817);  slice_1817 = None
        mul_249: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_248, sub_68);  mul_248 = sub_68 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_250: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_249, 0.02);  mul_249 = None
        add_143: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_16, mul_250);  clamp_max_16 = mul_250 = None
        clamp_min_88: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_143, -8.0);  add_143 = None
        clamp_max_17: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_88, 8.0);  clamp_min_88 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_35: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_17)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_71: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_35)
        mul_251: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_71, add_141);  sub_71 = add_141 = None
        clamp_min_89: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_251, 1e-06);  mul_251 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_1823: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_433, 1, 17, 18)
        copy_153: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1823, div_35);  slice_1823 = div_35 = None
        slice_1826: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_433, 1, 17, 18);  slice_1826 = None
        slice_scatter_460: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_433, copy_153, 1, 17, 18);  slice_scatter_433 = copy_153 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_1834: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_436, 1, 17, 18)
        copy_154: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1834, div_34);  slice_1834 = div_34 = None
        slice_1837: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_436, 1, 17, 18);  slice_1837 = None
        slice_scatter_463: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_436, copy_154, 1, 17, 18);  slice_scatter_436 = copy_154 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_1845: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_439, 1, 17, 18)
        copy_155: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1845, sigmoid_17);  slice_1845 = sigmoid_17 = None
        slice_1848: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_439, 1, 17, 18);  slice_1848 = None
        slice_scatter_466: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_439, copy_155, 1, 17, 18);  slice_scatter_439 = copy_155 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_1856: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_442, 1, 17, 18)
        copy_156: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1856, clamp_min_85);  slice_1856 = clamp_min_85 = None
        slice_1859: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_442, 1, 17, 18);  slice_1859 = None
        slice_scatter_469: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_442, copy_156, 1, 17, 18);  slice_scatter_442 = copy_156 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1867: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_445, 1, 17, 18)
        copy_157: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1867, exp_35);  slice_1867 = exp_35 = None
        slice_1870: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_445, 1, 17, 18);  slice_1870 = None
        slice_scatter_472: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_445, copy_157, 1, 17, 18);  slice_scatter_445 = copy_157 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1878: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_448, 1, 17, 18)
        copy_158: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1878, clamp_min_89);  slice_1878 = None
        slice_1881: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_448, 1, 17, 18);  slice_1881 = None
        slice_scatter_475: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_448, copy_158, 1, 17, 18);  slice_scatter_448 = copy_158 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1889: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_451, 1, 17, 18)
        copy_159: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1889, add_137);  slice_1889 = None
        slice_1892: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_451, 1, 17, 18);  slice_1892 = None
        slice_scatter_478: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_451, copy_159, 1, 17, 18);  slice_scatter_451 = copy_159 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_1900: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_454, 1, 17, 18)
        copy_160: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1900, clamp_min_86);  slice_1900 = None
        slice_1903: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_454, 1, 17, 18);  slice_1903 = None
        slice_scatter_481: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_454, copy_160, 1, 17, 18);  slice_scatter_454 = copy_160 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_1911: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_457, 1, 17, 18)
        copy_161: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1911, add_136);  slice_1911 = None
        slice_1914: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_457, 1, 17, 18);  slice_1914 = None
        slice_scatter_484: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_457, copy_161, 1, 17, 18);  slice_scatter_457 = copy_161 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_36: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_17)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_90: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_36, 1e-06);  exp_36 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_1919: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 18, 19)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_1922: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 18, 19)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_1925: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 18, 19)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_36: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_1919, clamp_min_90);  slice_1919 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_252: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_136, 0.95);  add_136 = None
        mul_253: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_1922, 0.05);  slice_1922 = None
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
        clamp_min_91: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_146, 0.0);  add_146 = None
        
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
        mul_262: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_144, slice_1925);  slice_1925 = None
        mul_263: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_262, sub_72);  mul_262 = sub_72 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_264: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_263, 0.02);  mul_263 = None
        add_151: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_17, mul_264);  clamp_max_17 = mul_264 = None
        clamp_min_93: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_151, -8.0);  add_151 = None
        clamp_max_18: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_93, 8.0);  clamp_min_93 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_37: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_18)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_75: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_37)
        mul_265: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_75, add_149);  sub_75 = add_149 = None
        clamp_min_94: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_265, 1e-06);  mul_265 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_1931: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_460, 1, 18, 19)
        copy_162: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1931, div_37);  slice_1931 = div_37 = None
        slice_1934: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_460, 1, 18, 19);  slice_1934 = None
        slice_scatter_487: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_460, copy_162, 1, 18, 19);  slice_scatter_460 = copy_162 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_1942: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_463, 1, 18, 19)
        copy_163: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1942, div_36);  slice_1942 = div_36 = None
        slice_1945: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_463, 1, 18, 19);  slice_1945 = None
        slice_scatter_490: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_463, copy_163, 1, 18, 19);  slice_scatter_463 = copy_163 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_1953: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_466, 1, 18, 19)
        copy_164: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1953, sigmoid_18);  slice_1953 = sigmoid_18 = None
        slice_1956: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_466, 1, 18, 19);  slice_1956 = None
        slice_scatter_493: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_466, copy_164, 1, 18, 19);  slice_scatter_466 = copy_164 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_1964: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_469, 1, 18, 19)
        copy_165: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1964, clamp_min_90);  slice_1964 = clamp_min_90 = None
        slice_1967: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_469, 1, 18, 19);  slice_1967 = None
        slice_scatter_496: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_469, copy_165, 1, 18, 19);  slice_scatter_469 = copy_165 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_1975: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_472, 1, 18, 19)
        copy_166: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1975, exp_37);  slice_1975 = exp_37 = None
        slice_1978: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_472, 1, 18, 19);  slice_1978 = None
        slice_scatter_499: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_472, copy_166, 1, 18, 19);  slice_scatter_472 = copy_166 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_1986: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_475, 1, 18, 19)
        copy_167: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1986, clamp_min_94);  slice_1986 = None
        slice_1989: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_475, 1, 18, 19);  slice_1989 = None
        slice_scatter_502: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_475, copy_167, 1, 18, 19);  slice_scatter_475 = copy_167 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_1997: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_478, 1, 18, 19)
        copy_168: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_1997, add_145);  slice_1997 = None
        slice_2000: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_478, 1, 18, 19);  slice_2000 = None
        slice_scatter_505: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_478, copy_168, 1, 18, 19);  slice_scatter_478 = copy_168 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2008: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_481, 1, 18, 19)
        copy_169: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2008, clamp_min_91);  slice_2008 = None
        slice_2011: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_481, 1, 18, 19);  slice_2011 = None
        slice_scatter_508: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_481, copy_169, 1, 18, 19);  slice_scatter_481 = copy_169 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2019: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_484, 1, 18, 19)
        copy_170: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2019, add_144);  slice_2019 = None
        slice_2022: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_484, 1, 18, 19);  slice_2022 = None
        slice_scatter_511: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_484, copy_170, 1, 18, 19);  slice_scatter_484 = copy_170 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_38: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_18)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_95: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_38, 1e-06);  exp_38 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2027: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 19, 20)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2030: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 19, 20)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2033: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 19, 20)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_38: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2027, clamp_min_95);  slice_2027 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_266: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_144, 0.95);  add_144 = None
        mul_267: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2030, 0.05);  slice_2030 = None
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
        clamp_min_96: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_154, 0.0);  add_154 = None
        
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
        mul_276: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_152, slice_2033);  slice_2033 = None
        mul_277: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_276, sub_76);  mul_276 = sub_76 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_278: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_277, 0.02);  mul_277 = None
        add_159: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_18, mul_278);  clamp_max_18 = mul_278 = None
        clamp_min_98: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_159, -8.0);  add_159 = None
        clamp_max_19: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_98, 8.0);  clamp_min_98 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_39: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_19)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_79: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_39)
        mul_279: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_79, add_157);  sub_79 = add_157 = None
        clamp_min_99: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_279, 1e-06);  mul_279 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2039: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_487, 1, 19, 20)
        copy_171: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2039, div_39);  slice_2039 = div_39 = None
        slice_2042: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_487, 1, 19, 20);  slice_2042 = None
        slice_scatter_514: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_487, copy_171, 1, 19, 20);  slice_scatter_487 = copy_171 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2050: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_490, 1, 19, 20)
        copy_172: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2050, div_38);  slice_2050 = div_38 = None
        slice_2053: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_490, 1, 19, 20);  slice_2053 = None
        slice_scatter_517: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_490, copy_172, 1, 19, 20);  slice_scatter_490 = copy_172 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2061: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_493, 1, 19, 20)
        copy_173: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2061, sigmoid_19);  slice_2061 = sigmoid_19 = None
        slice_2064: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_493, 1, 19, 20);  slice_2064 = None
        slice_scatter_520: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_493, copy_173, 1, 19, 20);  slice_scatter_493 = copy_173 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2072: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_496, 1, 19, 20)
        copy_174: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2072, clamp_min_95);  slice_2072 = clamp_min_95 = None
        slice_2075: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_496, 1, 19, 20);  slice_2075 = None
        slice_scatter_523: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_496, copy_174, 1, 19, 20);  slice_scatter_496 = copy_174 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_2083: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_499, 1, 19, 20)
        copy_175: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2083, exp_39);  slice_2083 = exp_39 = None
        slice_2086: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_499, 1, 19, 20);  slice_2086 = None
        slice_scatter_526: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_499, copy_175, 1, 19, 20);  slice_scatter_499 = copy_175 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_2094: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_502, 1, 19, 20)
        copy_176: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2094, clamp_min_99);  slice_2094 = None
        slice_2097: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_502, 1, 19, 20);  slice_2097 = None
        slice_scatter_529: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_502, copy_176, 1, 19, 20);  slice_scatter_502 = copy_176 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_2105: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_505, 1, 19, 20)
        copy_177: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2105, add_153);  slice_2105 = None
        slice_2108: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_505, 1, 19, 20);  slice_2108 = None
        slice_scatter_532: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_505, copy_177, 1, 19, 20);  slice_scatter_505 = copy_177 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2116: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_508, 1, 19, 20)
        copy_178: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2116, clamp_min_96);  slice_2116 = None
        slice_2119: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_508, 1, 19, 20);  slice_2119 = None
        slice_scatter_535: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_508, copy_178, 1, 19, 20);  slice_scatter_508 = copy_178 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2127: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_511, 1, 19, 20)
        copy_179: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2127, add_152);  slice_2127 = None
        slice_2130: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_511, 1, 19, 20);  slice_2130 = None
        slice_scatter_538: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_511, copy_179, 1, 19, 20);  slice_scatter_511 = copy_179 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_40: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_19)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_100: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_40, 1e-06);  exp_40 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2135: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 20, 21)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2138: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 20, 21)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2141: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 20, 21)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_40: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2135, clamp_min_100);  slice_2135 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_280: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_152, 0.95);  add_152 = None
        mul_281: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2138, 0.05);  slice_2138 = None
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
        clamp_min_101: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_162, 0.0);  add_162 = None
        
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
        mul_290: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_160, slice_2141);  slice_2141 = None
        mul_291: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_290, sub_80);  mul_290 = sub_80 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_292: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_291, 0.02);  mul_291 = None
        add_167: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_19, mul_292);  clamp_max_19 = mul_292 = None
        clamp_min_103: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_167, -8.0);  add_167 = None
        clamp_max_20: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_103, 8.0);  clamp_min_103 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_41: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_20)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_83: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_41)
        mul_293: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_83, add_165);  sub_83 = add_165 = None
        clamp_min_104: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_293, 1e-06);  mul_293 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2147: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_514, 1, 20, 21)
        copy_180: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2147, div_41);  slice_2147 = div_41 = None
        slice_2150: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_514, 1, 20, 21);  slice_2150 = None
        slice_scatter_541: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_514, copy_180, 1, 20, 21);  slice_scatter_514 = copy_180 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2158: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_517, 1, 20, 21)
        copy_181: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2158, div_40);  slice_2158 = div_40 = None
        slice_2161: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_517, 1, 20, 21);  slice_2161 = None
        slice_scatter_544: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_517, copy_181, 1, 20, 21);  slice_scatter_517 = copy_181 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2169: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_520, 1, 20, 21)
        copy_182: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2169, sigmoid_20);  slice_2169 = sigmoid_20 = None
        slice_2172: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_520, 1, 20, 21);  slice_2172 = None
        slice_scatter_547: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_520, copy_182, 1, 20, 21);  slice_scatter_520 = copy_182 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2180: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_523, 1, 20, 21)
        copy_183: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2180, clamp_min_100);  slice_2180 = clamp_min_100 = None
        slice_2183: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_523, 1, 20, 21);  slice_2183 = None
        slice_scatter_550: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_523, copy_183, 1, 20, 21);  slice_scatter_523 = copy_183 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_2191: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_526, 1, 20, 21)
        copy_184: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2191, exp_41);  slice_2191 = exp_41 = None
        slice_2194: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_526, 1, 20, 21);  slice_2194 = None
        slice_scatter_553: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_526, copy_184, 1, 20, 21);  slice_scatter_526 = copy_184 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_2202: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_529, 1, 20, 21)
        copy_185: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2202, clamp_min_104);  slice_2202 = None
        slice_2205: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_529, 1, 20, 21);  slice_2205 = None
        slice_scatter_556: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_529, copy_185, 1, 20, 21);  slice_scatter_529 = copy_185 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_2213: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_532, 1, 20, 21)
        copy_186: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2213, add_161);  slice_2213 = None
        slice_2216: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_532, 1, 20, 21);  slice_2216 = None
        slice_scatter_559: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_532, copy_186, 1, 20, 21);  slice_scatter_532 = copy_186 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2224: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_535, 1, 20, 21)
        copy_187: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2224, clamp_min_101);  slice_2224 = None
        slice_2227: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_535, 1, 20, 21);  slice_2227 = None
        slice_scatter_562: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_535, copy_187, 1, 20, 21);  slice_scatter_535 = copy_187 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2235: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_538, 1, 20, 21)
        copy_188: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2235, add_160);  slice_2235 = None
        slice_2238: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_538, 1, 20, 21);  slice_2238 = None
        slice_scatter_565: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_538, copy_188, 1, 20, 21);  slice_scatter_538 = copy_188 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_42: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_20)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_105: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_42, 1e-06);  exp_42 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2243: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 21, 22)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2246: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 21, 22)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2249: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 21, 22)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_42: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2243, clamp_min_105);  slice_2243 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_294: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_160, 0.95);  add_160 = None
        mul_295: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2246, 0.05);  slice_2246 = None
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
        clamp_min_106: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_170, 0.0);  add_170 = None
        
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
        mul_304: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_168, slice_2249);  slice_2249 = None
        mul_305: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_304, sub_84);  mul_304 = sub_84 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_306: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_305, 0.02);  mul_305 = None
        add_175: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_20, mul_306);  clamp_max_20 = mul_306 = None
        clamp_min_108: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_175, -8.0);  add_175 = None
        clamp_max_21: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_108, 8.0);  clamp_min_108 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_43: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_21)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_87: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_43)
        mul_307: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_87, add_173);  sub_87 = add_173 = None
        clamp_min_109: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_307, 1e-06);  mul_307 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2255: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_541, 1, 21, 22)
        copy_189: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2255, div_43);  slice_2255 = div_43 = None
        slice_2258: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_541, 1, 21, 22);  slice_2258 = None
        slice_scatter_568: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_541, copy_189, 1, 21, 22);  slice_scatter_541 = copy_189 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2266: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_544, 1, 21, 22)
        copy_190: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2266, div_42);  slice_2266 = div_42 = None
        slice_2269: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_544, 1, 21, 22);  slice_2269 = None
        slice_scatter_571: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_544, copy_190, 1, 21, 22);  slice_scatter_544 = copy_190 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2277: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_547, 1, 21, 22)
        copy_191: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2277, sigmoid_21);  slice_2277 = sigmoid_21 = None
        slice_2280: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_547, 1, 21, 22);  slice_2280 = None
        slice_scatter_574: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_547, copy_191, 1, 21, 22);  slice_scatter_547 = copy_191 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2288: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_550, 1, 21, 22)
        copy_192: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2288, clamp_min_105);  slice_2288 = clamp_min_105 = None
        slice_2291: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_550, 1, 21, 22);  slice_2291 = None
        slice_scatter_577: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_550, copy_192, 1, 21, 22);  slice_scatter_550 = copy_192 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_2299: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_553, 1, 21, 22)
        copy_193: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2299, exp_43);  slice_2299 = exp_43 = None
        slice_2302: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_553, 1, 21, 22);  slice_2302 = None
        slice_scatter_580: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_553, copy_193, 1, 21, 22);  slice_scatter_553 = copy_193 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_2310: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_556, 1, 21, 22)
        copy_194: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2310, clamp_min_109);  slice_2310 = None
        slice_2313: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_556, 1, 21, 22);  slice_2313 = None
        slice_scatter_583: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_556, copy_194, 1, 21, 22);  slice_scatter_556 = copy_194 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_2321: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_559, 1, 21, 22)
        copy_195: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2321, add_169);  slice_2321 = None
        slice_2324: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_559, 1, 21, 22);  slice_2324 = None
        slice_scatter_586: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_559, copy_195, 1, 21, 22);  slice_scatter_559 = copy_195 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2332: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_562, 1, 21, 22)
        copy_196: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2332, clamp_min_106);  slice_2332 = None
        slice_2335: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_562, 1, 21, 22);  slice_2335 = None
        slice_scatter_589: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_562, copy_196, 1, 21, 22);  slice_scatter_562 = copy_196 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2343: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_565, 1, 21, 22)
        copy_197: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2343, add_168);  slice_2343 = None
        slice_2346: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_565, 1, 21, 22);  slice_2346 = None
        slice_scatter_592: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_565, copy_197, 1, 21, 22);  slice_scatter_565 = copy_197 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_44: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_21)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_110: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_44, 1e-06);  exp_44 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2351: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 22, 23)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2354: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 22, 23)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2357: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 22, 23)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_44: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2351, clamp_min_110);  slice_2351 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_308: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_168, 0.95);  add_168 = None
        mul_309: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2354, 0.05);  slice_2354 = None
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
        clamp_min_111: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_178, 0.0);  add_178 = None
        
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
        mul_318: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_176, slice_2357);  slice_2357 = None
        mul_319: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_318, sub_88);  mul_318 = sub_88 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_320: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_319, 0.02);  mul_319 = None
        add_183: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_21, mul_320);  clamp_max_21 = mul_320 = None
        clamp_min_113: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_183, -8.0);  add_183 = None
        clamp_max_22: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_113, 8.0);  clamp_min_113 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_45: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_22)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_91: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_45)
        mul_321: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_91, add_181);  sub_91 = add_181 = None
        clamp_min_114: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_321, 1e-06);  mul_321 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2363: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_568, 1, 22, 23)
        copy_198: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2363, div_45);  slice_2363 = div_45 = None
        slice_2366: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_568, 1, 22, 23);  slice_2366 = None
        slice_scatter_595: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_568, copy_198, 1, 22, 23);  slice_scatter_568 = copy_198 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2374: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_571, 1, 22, 23)
        copy_199: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2374, div_44);  slice_2374 = div_44 = None
        slice_2377: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_571, 1, 22, 23);  slice_2377 = None
        slice_scatter_598: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_571, copy_199, 1, 22, 23);  slice_scatter_571 = copy_199 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2385: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_574, 1, 22, 23)
        copy_200: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2385, sigmoid_22);  slice_2385 = sigmoid_22 = None
        slice_2388: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_574, 1, 22, 23);  slice_2388 = None
        slice_scatter_601: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_574, copy_200, 1, 22, 23);  slice_scatter_574 = copy_200 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2396: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_577, 1, 22, 23)
        copy_201: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2396, clamp_min_110);  slice_2396 = clamp_min_110 = None
        slice_2399: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_577, 1, 22, 23);  slice_2399 = None
        slice_scatter_604: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_577, copy_201, 1, 22, 23);  slice_scatter_577 = copy_201 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_2407: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_580, 1, 22, 23)
        copy_202: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2407, exp_45);  slice_2407 = exp_45 = None
        slice_2410: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_580, 1, 22, 23);  slice_2410 = None
        slice_scatter_607: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_580, copy_202, 1, 22, 23);  slice_scatter_580 = copy_202 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_2418: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_583, 1, 22, 23)
        copy_203: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2418, clamp_min_114);  slice_2418 = None
        slice_2421: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_583, 1, 22, 23);  slice_2421 = None
        slice_scatter_610: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_583, copy_203, 1, 22, 23);  slice_scatter_583 = copy_203 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_2429: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_586, 1, 22, 23)
        copy_204: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2429, add_177);  slice_2429 = None
        slice_2432: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_586, 1, 22, 23);  slice_2432 = None
        slice_scatter_613: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_586, copy_204, 1, 22, 23);  slice_scatter_586 = copy_204 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2440: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_589, 1, 22, 23)
        copy_205: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2440, clamp_min_111);  slice_2440 = None
        slice_2443: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_589, 1, 22, 23);  slice_2443 = None
        slice_scatter_616: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_589, copy_205, 1, 22, 23);  slice_scatter_589 = copy_205 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2451: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_592, 1, 22, 23)
        copy_206: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2451, add_176);  slice_2451 = None
        slice_2454: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_592, 1, 22, 23);  slice_2454 = None
        slice_scatter_619: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_592, copy_206, 1, 22, 23);  slice_scatter_592 = copy_206 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_46: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_22)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_115: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_46, 1e-06);  exp_46 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2459: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 23, 24)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2462: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 23, 24)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2465: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 23, 24)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_46: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2459, clamp_min_115);  slice_2459 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_322: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_176, 0.95);  add_176 = None
        mul_323: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2462, 0.05);  slice_2462 = None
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
        clamp_min_116: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_186, 0.0);  add_186 = None
        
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
        mul_332: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_184, slice_2465);  slice_2465 = None
        mul_333: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_332, sub_92);  mul_332 = sub_92 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_334: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_333, 0.02);  mul_333 = None
        add_191: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_22, mul_334);  clamp_max_22 = mul_334 = None
        clamp_min_118: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_191, -8.0);  add_191 = None
        clamp_max_23: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_118, 8.0);  clamp_min_118 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_47: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_23)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_95: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_47)
        mul_335: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_95, add_189);  sub_95 = add_189 = None
        clamp_min_119: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_335, 1e-06);  mul_335 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2471: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_595, 1, 23, 24)
        copy_207: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2471, div_47);  slice_2471 = div_47 = None
        slice_2474: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_595, 1, 23, 24);  slice_2474 = None
        slice_scatter_622: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_595, copy_207, 1, 23, 24);  slice_scatter_595 = copy_207 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2482: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_598, 1, 23, 24)
        copy_208: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2482, div_46);  slice_2482 = div_46 = None
        slice_2485: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_598, 1, 23, 24);  slice_2485 = None
        slice_scatter_625: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_598, copy_208, 1, 23, 24);  slice_scatter_598 = copy_208 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2493: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_601, 1, 23, 24)
        copy_209: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2493, sigmoid_23);  slice_2493 = sigmoid_23 = None
        slice_2496: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_601, 1, 23, 24);  slice_2496 = None
        slice_scatter_628: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_601, copy_209, 1, 23, 24);  slice_scatter_601 = copy_209 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2504: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_604, 1, 23, 24)
        copy_210: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2504, clamp_min_115);  slice_2504 = clamp_min_115 = None
        slice_2507: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_604, 1, 23, 24);  slice_2507 = None
        slice_scatter_631: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_604, copy_210, 1, 23, 24);  slice_scatter_604 = copy_210 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_2515: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_607, 1, 23, 24)
        copy_211: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2515, exp_47);  slice_2515 = exp_47 = None
        slice_2518: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_607, 1, 23, 24);  slice_2518 = None
        slice_scatter_634: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_607, copy_211, 1, 23, 24);  slice_scatter_607 = copy_211 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_2526: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_610, 1, 23, 24)
        copy_212: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2526, clamp_min_119);  slice_2526 = None
        slice_2529: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_610, 1, 23, 24);  slice_2529 = None
        slice_scatter_637: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_610, copy_212, 1, 23, 24);  slice_scatter_610 = copy_212 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_2537: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_613, 1, 23, 24)
        copy_213: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2537, add_185);  slice_2537 = None
        slice_2540: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_613, 1, 23, 24);  slice_2540 = None
        slice_scatter_640: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_613, copy_213, 1, 23, 24);  slice_scatter_613 = copy_213 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2548: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_616, 1, 23, 24)
        copy_214: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2548, clamp_min_116);  slice_2548 = None
        slice_2551: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_616, 1, 23, 24);  slice_2551 = None
        slice_scatter_643: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_616, copy_214, 1, 23, 24);  slice_scatter_616 = copy_214 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2559: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_619, 1, 23, 24)
        copy_215: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2559, add_184);  slice_2559 = None
        slice_2562: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_619, 1, 23, 24);  slice_2562 = None
        slice_scatter_646: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_619, copy_215, 1, 23, 24);  slice_scatter_619 = copy_215 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_48: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_23)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_120: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_48, 1e-06);  exp_48 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2567: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 24, 25)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2570: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 24, 25)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2573: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 24, 25)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_48: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2567, clamp_min_120);  slice_2567 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_336: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_184, 0.95);  add_184 = None
        mul_337: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2570, 0.05);  slice_2570 = None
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
        clamp_min_121: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_194, 0.0);  add_194 = None
        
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
        mul_346: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_192, slice_2573);  slice_2573 = None
        mul_347: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_346, sub_96);  mul_346 = sub_96 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_348: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_347, 0.02);  mul_347 = None
        add_199: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_23, mul_348);  clamp_max_23 = mul_348 = None
        clamp_min_123: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_199, -8.0);  add_199 = None
        clamp_max_24: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_123, 8.0);  clamp_min_123 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_49: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_24)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_99: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_49)
        mul_349: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_99, add_197);  sub_99 = add_197 = None
        clamp_min_124: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_349, 1e-06);  mul_349 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2579: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_622, 1, 24, 25)
        copy_216: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2579, div_49);  slice_2579 = div_49 = None
        slice_2582: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_622, 1, 24, 25);  slice_2582 = None
        slice_scatter_649: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_622, copy_216, 1, 24, 25);  slice_scatter_622 = copy_216 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2590: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_625, 1, 24, 25)
        copy_217: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2590, div_48);  slice_2590 = div_48 = None
        slice_2593: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_625, 1, 24, 25);  slice_2593 = None
        slice_scatter_652: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_625, copy_217, 1, 24, 25);  slice_scatter_625 = copy_217 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2601: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_628, 1, 24, 25)
        copy_218: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2601, sigmoid_24);  slice_2601 = sigmoid_24 = None
        slice_2604: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_628, 1, 24, 25);  slice_2604 = None
        slice_scatter_655: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_628, copy_218, 1, 24, 25);  slice_scatter_628 = copy_218 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2612: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_631, 1, 24, 25)
        copy_219: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2612, clamp_min_120);  slice_2612 = clamp_min_120 = None
        slice_2615: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_631, 1, 24, 25);  slice_2615 = None
        slice_scatter_658: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_631, copy_219, 1, 24, 25);  slice_scatter_631 = copy_219 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_2623: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_634, 1, 24, 25)
        copy_220: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2623, exp_49);  slice_2623 = exp_49 = None
        slice_2626: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_634, 1, 24, 25);  slice_2626 = None
        slice_scatter_661: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_634, copy_220, 1, 24, 25);  slice_scatter_634 = copy_220 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_2634: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_637, 1, 24, 25)
        copy_221: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2634, clamp_min_124);  slice_2634 = None
        slice_2637: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_637, 1, 24, 25);  slice_2637 = None
        slice_scatter_664: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_637, copy_221, 1, 24, 25);  slice_scatter_637 = copy_221 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_2645: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_640, 1, 24, 25)
        copy_222: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2645, add_193);  slice_2645 = None
        slice_2648: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_640, 1, 24, 25);  slice_2648 = None
        slice_scatter_667: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_640, copy_222, 1, 24, 25);  slice_scatter_640 = copy_222 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2656: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_643, 1, 24, 25)
        copy_223: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2656, clamp_min_121);  slice_2656 = None
        slice_2659: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_643, 1, 24, 25);  slice_2659 = None
        slice_scatter_670: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_643, copy_223, 1, 24, 25);  slice_scatter_643 = copy_223 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2667: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_646, 1, 24, 25)
        copy_224: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2667, add_192);  slice_2667 = None
        slice_2670: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_646, 1, 24, 25);  slice_2670 = None
        slice_scatter_673: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_646, copy_224, 1, 24, 25);  slice_scatter_646 = copy_224 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_50: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_24)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_125: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_50, 1e-06);  exp_50 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2675: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 25, 26)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2678: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 25, 26)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2681: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 25, 26)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_50: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2675, clamp_min_125);  slice_2675 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_350: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_192, 0.95);  add_192 = None
        mul_351: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2678, 0.05);  slice_2678 = None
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
        clamp_min_126: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_202, 0.0);  add_202 = None
        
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
        mul_360: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_200, slice_2681);  slice_2681 = None
        mul_361: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_360, sub_100);  mul_360 = sub_100 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_362: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_361, 0.02);  mul_361 = None
        add_207: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_24, mul_362);  clamp_max_24 = mul_362 = None
        clamp_min_128: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_207, -8.0);  add_207 = None
        clamp_max_25: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_128, 8.0);  clamp_min_128 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_51: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_25)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_103: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_51)
        mul_363: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_103, add_205);  sub_103 = add_205 = None
        clamp_min_129: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_363, 1e-06);  mul_363 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2687: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_649, 1, 25, 26)
        copy_225: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2687, div_51);  slice_2687 = div_51 = None
        slice_2690: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_649, 1, 25, 26);  slice_2690 = None
        slice_scatter_676: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_649, copy_225, 1, 25, 26);  slice_scatter_649 = copy_225 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2698: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_652, 1, 25, 26)
        copy_226: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2698, div_50);  slice_2698 = div_50 = None
        slice_2701: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_652, 1, 25, 26);  slice_2701 = None
        slice_scatter_679: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_652, copy_226, 1, 25, 26);  slice_scatter_652 = copy_226 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2709: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_655, 1, 25, 26)
        copy_227: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2709, sigmoid_25);  slice_2709 = sigmoid_25 = None
        slice_2712: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_655, 1, 25, 26);  slice_2712 = None
        slice_scatter_682: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_655, copy_227, 1, 25, 26);  slice_scatter_655 = copy_227 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2720: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_658, 1, 25, 26)
        copy_228: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2720, clamp_min_125);  slice_2720 = clamp_min_125 = None
        slice_2723: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_658, 1, 25, 26);  slice_2723 = None
        slice_scatter_685: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_658, copy_228, 1, 25, 26);  slice_scatter_658 = copy_228 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_2731: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_661, 1, 25, 26)
        copy_229: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2731, exp_51);  slice_2731 = exp_51 = None
        slice_2734: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_661, 1, 25, 26);  slice_2734 = None
        slice_scatter_688: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_661, copy_229, 1, 25, 26);  slice_scatter_661 = copy_229 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_2742: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_664, 1, 25, 26)
        copy_230: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2742, clamp_min_129);  slice_2742 = None
        slice_2745: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_664, 1, 25, 26);  slice_2745 = None
        slice_scatter_691: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_664, copy_230, 1, 25, 26);  slice_scatter_664 = copy_230 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_2753: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_667, 1, 25, 26)
        copy_231: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2753, add_201);  slice_2753 = None
        slice_2756: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_667, 1, 25, 26);  slice_2756 = None
        slice_scatter_694: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_667, copy_231, 1, 25, 26);  slice_scatter_667 = copy_231 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2764: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_670, 1, 25, 26)
        copy_232: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2764, clamp_min_126);  slice_2764 = None
        slice_2767: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_670, 1, 25, 26);  slice_2767 = None
        slice_scatter_697: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_670, copy_232, 1, 25, 26);  slice_scatter_670 = copy_232 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2775: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_673, 1, 25, 26)
        copy_233: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2775, add_200);  slice_2775 = None
        slice_2778: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_673, 1, 25, 26);  slice_2778 = None
        slice_scatter_700: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_673, copy_233, 1, 25, 26);  slice_scatter_673 = copy_233 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_52: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_25)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_130: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_52, 1e-06);  exp_52 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2783: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 26, 27)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2786: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 26, 27)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2789: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 26, 27)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_52: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2783, clamp_min_130);  slice_2783 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_364: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_200, 0.95);  add_200 = None
        mul_365: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2786, 0.05);  slice_2786 = None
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
        clamp_min_131: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_210, 0.0);  add_210 = None
        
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
        mul_374: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_208, slice_2789);  slice_2789 = None
        mul_375: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_374, sub_104);  mul_374 = sub_104 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_376: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_375, 0.02);  mul_375 = None
        add_215: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_25, mul_376);  clamp_max_25 = mul_376 = None
        clamp_min_133: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_215, -8.0);  add_215 = None
        clamp_max_26: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_133, 8.0);  clamp_min_133 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_53: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_26)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_107: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_53)
        mul_377: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_107, add_213);  sub_107 = add_213 = None
        clamp_min_134: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_377, 1e-06);  mul_377 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2795: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_676, 1, 26, 27)
        copy_234: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2795, div_53);  slice_2795 = div_53 = None
        slice_2798: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_676, 1, 26, 27);  slice_2798 = None
        slice_scatter_703: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_676, copy_234, 1, 26, 27);  slice_scatter_676 = copy_234 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2806: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_679, 1, 26, 27)
        copy_235: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2806, div_52);  slice_2806 = div_52 = None
        slice_2809: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_679, 1, 26, 27);  slice_2809 = None
        slice_scatter_706: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_679, copy_235, 1, 26, 27);  slice_scatter_679 = copy_235 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2817: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_682, 1, 26, 27)
        copy_236: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2817, sigmoid_26);  slice_2817 = sigmoid_26 = None
        slice_2820: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_682, 1, 26, 27);  slice_2820 = None
        slice_scatter_709: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_682, copy_236, 1, 26, 27);  slice_scatter_682 = copy_236 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2828: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_685, 1, 26, 27)
        copy_237: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2828, clamp_min_130);  slice_2828 = clamp_min_130 = None
        slice_2831: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_685, 1, 26, 27);  slice_2831 = None
        slice_scatter_712: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_685, copy_237, 1, 26, 27);  slice_scatter_685 = copy_237 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_2839: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_688, 1, 26, 27)
        copy_238: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2839, exp_53);  slice_2839 = exp_53 = None
        slice_2842: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_688, 1, 26, 27);  slice_2842 = None
        slice_scatter_715: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_688, copy_238, 1, 26, 27);  slice_scatter_688 = copy_238 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_2850: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_691, 1, 26, 27)
        copy_239: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2850, clamp_min_134);  slice_2850 = None
        slice_2853: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_691, 1, 26, 27);  slice_2853 = None
        slice_scatter_718: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_691, copy_239, 1, 26, 27);  slice_scatter_691 = copy_239 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_2861: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_694, 1, 26, 27)
        copy_240: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2861, add_209);  slice_2861 = None
        slice_2864: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_694, 1, 26, 27);  slice_2864 = None
        slice_scatter_721: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_694, copy_240, 1, 26, 27);  slice_scatter_694 = copy_240 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2872: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_697, 1, 26, 27)
        copy_241: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2872, clamp_min_131);  slice_2872 = None
        slice_2875: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_697, 1, 26, 27);  slice_2875 = None
        slice_scatter_724: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_697, copy_241, 1, 26, 27);  slice_scatter_697 = copy_241 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2883: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_700, 1, 26, 27)
        copy_242: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2883, add_208);  slice_2883 = None
        slice_2886: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_700, 1, 26, 27);  slice_2886 = None
        slice_scatter_727: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_700, copy_242, 1, 26, 27);  slice_scatter_700 = copy_242 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_54: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_26)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_135: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_54, 1e-06);  exp_54 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2891: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 27, 28)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_2894: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 27, 28)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_2897: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 27, 28)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_54: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2891, clamp_min_135);  slice_2891 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_378: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_208, 0.95);  add_208 = None
        mul_379: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_2894, 0.05);  slice_2894 = None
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
        clamp_min_136: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_218, 0.0);  add_218 = None
        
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
        mul_388: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_216, slice_2897);  slice_2897 = None
        mul_389: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_388, sub_108);  mul_388 = sub_108 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_390: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_389, 0.02);  mul_389 = None
        add_223: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_26, mul_390);  clamp_max_26 = mul_390 = None
        clamp_min_138: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_223, -8.0);  add_223 = None
        clamp_max_27: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_138, 8.0);  clamp_min_138 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_55: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_27)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_111: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_55)
        mul_391: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_111, add_221);  sub_111 = add_221 = None
        clamp_min_139: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_391, 1e-06);  mul_391 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_2903: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_703, 1, 27, 28)
        copy_243: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2903, div_55);  slice_2903 = div_55 = None
        slice_2906: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_703, 1, 27, 28);  slice_2906 = None
        slice_scatter_730: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_703, copy_243, 1, 27, 28);  slice_scatter_703 = copy_243 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_2914: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_706, 1, 27, 28)
        copy_244: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2914, div_54);  slice_2914 = div_54 = None
        slice_2917: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_706, 1, 27, 28);  slice_2917 = None
        slice_scatter_733: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_706, copy_244, 1, 27, 28);  slice_scatter_706 = copy_244 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_2925: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_709, 1, 27, 28)
        copy_245: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2925, sigmoid_27);  slice_2925 = sigmoid_27 = None
        slice_2928: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_709, 1, 27, 28);  slice_2928 = None
        slice_scatter_736: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_709, copy_245, 1, 27, 28);  slice_scatter_709 = copy_245 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_2936: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_712, 1, 27, 28)
        copy_246: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2936, clamp_min_135);  slice_2936 = clamp_min_135 = None
        slice_2939: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_712, 1, 27, 28);  slice_2939 = None
        slice_scatter_739: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_712, copy_246, 1, 27, 28);  slice_scatter_712 = copy_246 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_2947: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_715, 1, 27, 28)
        copy_247: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2947, exp_55);  slice_2947 = exp_55 = None
        slice_2950: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_715, 1, 27, 28);  slice_2950 = None
        slice_scatter_742: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_715, copy_247, 1, 27, 28);  slice_scatter_715 = copy_247 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_2958: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_718, 1, 27, 28)
        copy_248: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2958, clamp_min_139);  slice_2958 = None
        slice_2961: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_718, 1, 27, 28);  slice_2961 = None
        slice_scatter_745: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_718, copy_248, 1, 27, 28);  slice_scatter_718 = copy_248 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_2969: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_721, 1, 27, 28)
        copy_249: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2969, add_217);  slice_2969 = None
        slice_2972: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_721, 1, 27, 28);  slice_2972 = None
        slice_scatter_748: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_721, copy_249, 1, 27, 28);  slice_scatter_721 = copy_249 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_2980: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_724, 1, 27, 28)
        copy_250: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2980, clamp_min_136);  slice_2980 = None
        slice_2983: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_724, 1, 27, 28);  slice_2983 = None
        slice_scatter_751: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_724, copy_250, 1, 27, 28);  slice_scatter_724 = copy_250 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_2991: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_727, 1, 27, 28)
        copy_251: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_2991, add_216);  slice_2991 = None
        slice_2994: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_727, 1, 27, 28);  slice_2994 = None
        slice_scatter_754: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_727, copy_251, 1, 27, 28);  slice_scatter_727 = copy_251 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_56: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_27)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_140: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_56, 1e-06);  exp_56 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_2999: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 28, 29)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3002: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 28, 29)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3005: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 28, 29)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_56: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_2999, clamp_min_140);  slice_2999 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_392: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_216, 0.95);  add_216 = None
        mul_393: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3002, 0.05);  slice_3002 = None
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
        clamp_min_141: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_226, 0.0);  add_226 = None
        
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
        mul_402: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_224, slice_3005);  slice_3005 = None
        mul_403: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_402, sub_112);  mul_402 = sub_112 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_404: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_403, 0.02);  mul_403 = None
        add_231: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_27, mul_404);  clamp_max_27 = mul_404 = None
        clamp_min_143: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_231, -8.0);  add_231 = None
        clamp_max_28: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_143, 8.0);  clamp_min_143 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_57: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_28)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_115: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_57)
        mul_405: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_115, add_229);  sub_115 = add_229 = None
        clamp_min_144: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_405, 1e-06);  mul_405 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3011: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_730, 1, 28, 29)
        copy_252: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3011, div_57);  slice_3011 = div_57 = None
        slice_3014: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_730, 1, 28, 29);  slice_3014 = None
        slice_scatter_757: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_730, copy_252, 1, 28, 29);  slice_scatter_730 = copy_252 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3022: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_733, 1, 28, 29)
        copy_253: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3022, div_56);  slice_3022 = div_56 = None
        slice_3025: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_733, 1, 28, 29);  slice_3025 = None
        slice_scatter_760: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_733, copy_253, 1, 28, 29);  slice_scatter_733 = copy_253 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_3033: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_736, 1, 28, 29)
        copy_254: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3033, sigmoid_28);  slice_3033 = sigmoid_28 = None
        slice_3036: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_736, 1, 28, 29);  slice_3036 = None
        slice_scatter_763: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_736, copy_254, 1, 28, 29);  slice_scatter_736 = copy_254 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_3044: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_739, 1, 28, 29)
        copy_255: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3044, clamp_min_140);  slice_3044 = clamp_min_140 = None
        slice_3047: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_739, 1, 28, 29);  slice_3047 = None
        slice_scatter_766: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_739, copy_255, 1, 28, 29);  slice_scatter_739 = copy_255 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3055: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_742, 1, 28, 29)
        copy_256: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3055, exp_57);  slice_3055 = exp_57 = None
        slice_3058: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_742, 1, 28, 29);  slice_3058 = None
        slice_scatter_769: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_742, copy_256, 1, 28, 29);  slice_scatter_742 = copy_256 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3066: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_745, 1, 28, 29)
        copy_257: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3066, clamp_min_144);  slice_3066 = None
        slice_3069: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_745, 1, 28, 29);  slice_3069 = None
        slice_scatter_772: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_745, copy_257, 1, 28, 29);  slice_scatter_745 = copy_257 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3077: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_748, 1, 28, 29)
        copy_258: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3077, add_225);  slice_3077 = None
        slice_3080: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_748, 1, 28, 29);  slice_3080 = None
        slice_scatter_775: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_748, copy_258, 1, 28, 29);  slice_scatter_748 = copy_258 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_3088: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_751, 1, 28, 29)
        copy_259: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3088, clamp_min_141);  slice_3088 = None
        slice_3091: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_751, 1, 28, 29);  slice_3091 = None
        slice_scatter_778: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_751, copy_259, 1, 28, 29);  slice_scatter_751 = copy_259 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_3099: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_754, 1, 28, 29)
        copy_260: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3099, add_224);  slice_3099 = None
        slice_3102: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_754, 1, 28, 29);  slice_3102 = None
        slice_scatter_781: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_754, copy_260, 1, 28, 29);  slice_scatter_754 = copy_260 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_58: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_28)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_145: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_58, 1e-06);  exp_58 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_3107: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 29, 30)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3110: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 29, 30)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3113: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 29, 30)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_58: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_3107, clamp_min_145);  slice_3107 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_406: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_224, 0.95);  add_224 = None
        mul_407: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3110, 0.05);  slice_3110 = None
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
        clamp_min_146: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_234, 0.0);  add_234 = None
        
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
        mul_416: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_232, slice_3113);  slice_3113 = None
        mul_417: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_416, sub_116);  mul_416 = sub_116 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_418: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_417, 0.02);  mul_417 = None
        add_239: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_28, mul_418);  clamp_max_28 = mul_418 = None
        clamp_min_148: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_239, -8.0);  add_239 = None
        clamp_max_29: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_148, 8.0);  clamp_min_148 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_59: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_29)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_119: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_59)
        mul_419: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_119, add_237);  sub_119 = add_237 = None
        clamp_min_149: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_419, 1e-06);  mul_419 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3119: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_757, 1, 29, 30)
        copy_261: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3119, div_59);  slice_3119 = div_59 = None
        slice_3122: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_757, 1, 29, 30);  slice_3122 = None
        slice_scatter_784: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_757, copy_261, 1, 29, 30);  slice_scatter_757 = copy_261 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3130: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_760, 1, 29, 30)
        copy_262: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3130, div_58);  slice_3130 = div_58 = None
        slice_3133: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_760, 1, 29, 30);  slice_3133 = None
        slice_scatter_787: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_760, copy_262, 1, 29, 30);  slice_scatter_760 = copy_262 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_3141: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_763, 1, 29, 30)
        copy_263: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3141, sigmoid_29);  slice_3141 = sigmoid_29 = None
        slice_3144: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_763, 1, 29, 30);  slice_3144 = None
        slice_scatter_790: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_763, copy_263, 1, 29, 30);  slice_scatter_763 = copy_263 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_3152: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_766, 1, 29, 30)
        copy_264: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3152, clamp_min_145);  slice_3152 = clamp_min_145 = None
        slice_3155: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_766, 1, 29, 30);  slice_3155 = None
        slice_scatter_793: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_766, copy_264, 1, 29, 30);  slice_scatter_766 = copy_264 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3163: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_769, 1, 29, 30)
        copy_265: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3163, exp_59);  slice_3163 = exp_59 = None
        slice_3166: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_769, 1, 29, 30);  slice_3166 = None
        slice_scatter_796: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_769, copy_265, 1, 29, 30);  slice_scatter_769 = copy_265 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3174: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_772, 1, 29, 30)
        copy_266: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3174, clamp_min_149);  slice_3174 = None
        slice_3177: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_772, 1, 29, 30);  slice_3177 = None
        slice_scatter_799: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_772, copy_266, 1, 29, 30);  slice_scatter_772 = copy_266 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3185: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_775, 1, 29, 30)
        copy_267: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3185, add_233);  slice_3185 = None
        slice_3188: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_775, 1, 29, 30);  slice_3188 = None
        slice_scatter_802: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_775, copy_267, 1, 29, 30);  slice_scatter_775 = copy_267 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_3196: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_778, 1, 29, 30)
        copy_268: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3196, clamp_min_146);  slice_3196 = None
        slice_3199: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_778, 1, 29, 30);  slice_3199 = None
        slice_scatter_805: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_778, copy_268, 1, 29, 30);  slice_scatter_778 = copy_268 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_3207: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_781, 1, 29, 30)
        copy_269: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3207, add_232);  slice_3207 = None
        slice_3210: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_781, 1, 29, 30);  slice_3210 = None
        slice_scatter_808: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_781, copy_269, 1, 29, 30);  slice_scatter_781 = copy_269 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_60: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_29)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_150: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_60, 1e-06);  exp_60 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_3215: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 30, 31)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3218: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 30, 31)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3221: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 30, 31)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_60: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_3215, clamp_min_150);  slice_3215 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_420: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_232, 0.95);  add_232 = None
        mul_421: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3218, 0.05);  slice_3218 = None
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
        clamp_min_151: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_242, 0.0);  add_242 = None
        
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
        mul_430: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_240, slice_3221);  slice_3221 = None
        mul_431: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_430, sub_120);  mul_430 = sub_120 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_432: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_431, 0.02);  mul_431 = None
        add_247: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_29, mul_432);  clamp_max_29 = mul_432 = None
        clamp_min_153: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_247, -8.0);  add_247 = None
        clamp_max_30: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_153, 8.0);  clamp_min_153 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_61: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_30)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_123: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_61)
        mul_433: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_123, add_245);  sub_123 = add_245 = None
        clamp_min_154: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_433, 1e-06);  mul_433 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3227: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_784, 1, 30, 31)
        copy_270: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3227, div_61);  slice_3227 = div_61 = None
        slice_3230: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_784, 1, 30, 31);  slice_3230 = None
        slice_scatter_811: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_784, copy_270, 1, 30, 31);  slice_scatter_784 = copy_270 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3238: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_787, 1, 30, 31)
        copy_271: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3238, div_60);  slice_3238 = div_60 = None
        slice_3241: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_787, 1, 30, 31);  slice_3241 = None
        slice_scatter_814: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_787, copy_271, 1, 30, 31);  slice_scatter_787 = copy_271 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_3249: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_790, 1, 30, 31)
        copy_272: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3249, sigmoid_30);  slice_3249 = sigmoid_30 = None
        slice_3252: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_790, 1, 30, 31);  slice_3252 = None
        slice_scatter_817: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_790, copy_272, 1, 30, 31);  slice_scatter_790 = copy_272 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_3260: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_793, 1, 30, 31)
        copy_273: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3260, clamp_min_150);  slice_3260 = clamp_min_150 = None
        slice_3263: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_793, 1, 30, 31);  slice_3263 = None
        slice_scatter_820: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_793, copy_273, 1, 30, 31);  slice_scatter_793 = copy_273 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3271: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_796, 1, 30, 31)
        copy_274: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3271, exp_61);  slice_3271 = exp_61 = None
        slice_3274: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_796, 1, 30, 31);  slice_3274 = None
        slice_scatter_823: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_796, copy_274, 1, 30, 31);  slice_scatter_796 = copy_274 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3282: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_799, 1, 30, 31)
        copy_275: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3282, clamp_min_154);  slice_3282 = None
        slice_3285: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_799, 1, 30, 31);  slice_3285 = None
        slice_scatter_826: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_799, copy_275, 1, 30, 31);  slice_scatter_799 = copy_275 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3293: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_802, 1, 30, 31)
        copy_276: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3293, add_241);  slice_3293 = None
        slice_3296: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_802, 1, 30, 31);  slice_3296 = None
        slice_scatter_829: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_802, copy_276, 1, 30, 31);  slice_scatter_802 = copy_276 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_3304: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_805, 1, 30, 31)
        copy_277: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3304, clamp_min_151);  slice_3304 = None
        slice_3307: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_805, 1, 30, 31);  slice_3307 = None
        slice_scatter_832: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_805, copy_277, 1, 30, 31);  slice_scatter_805 = copy_277 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_3315: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_808, 1, 30, 31)
        copy_278: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3315, add_240);  slice_3315 = None
        slice_3318: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_808, 1, 30, 31);  slice_3318 = None
        slice_scatter_835: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_808, copy_278, 1, 30, 31);  slice_scatter_808 = copy_278 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_62: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_30)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_155: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_62, 1e-06);  exp_62 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_3323: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 31, 32)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3326: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 31, 32)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3329: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 31, 32)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_62: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_3323, clamp_min_155);  slice_3323 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_434: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_240, 0.95);  add_240 = None
        mul_435: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3326, 0.05);  slice_3326 = None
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
        clamp_min_156: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_250, 0.0);  add_250 = None
        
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
        mul_444: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_248, slice_3329);  slice_3329 = None
        mul_445: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_444, sub_124);  mul_444 = sub_124 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_446: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_445, 0.02);  mul_445 = None
        add_255: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_30, mul_446);  clamp_max_30 = mul_446 = None
        clamp_min_158: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_255, -8.0);  add_255 = None
        clamp_max_31: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_158, 8.0);  clamp_min_158 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_63: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_31)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_127: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_63)
        mul_447: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_127, add_253);  sub_127 = add_253 = None
        clamp_min_159: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_447, 1e-06);  mul_447 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3335: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_811, 1, 31, 32)
        copy_279: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3335, div_63);  slice_3335 = div_63 = None
        slice_3338: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_811, 1, 31, 32);  slice_3338 = None
        slice_scatter_838: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_811, copy_279, 1, 31, 32);  slice_scatter_811 = copy_279 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3346: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_814, 1, 31, 32)
        copy_280: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3346, div_62);  slice_3346 = div_62 = None
        slice_3349: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_814, 1, 31, 32);  slice_3349 = None
        slice_scatter_841: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_814, copy_280, 1, 31, 32);  slice_scatter_814 = copy_280 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_3357: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_817, 1, 31, 32)
        copy_281: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3357, sigmoid_31);  slice_3357 = sigmoid_31 = None
        slice_3360: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_817, 1, 31, 32);  slice_3360 = None
        slice_scatter_844: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_817, copy_281, 1, 31, 32);  slice_scatter_817 = copy_281 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_3368: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_820, 1, 31, 32)
        copy_282: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3368, clamp_min_155);  slice_3368 = clamp_min_155 = None
        slice_3371: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_820, 1, 31, 32);  slice_3371 = None
        slice_scatter_847: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_820, copy_282, 1, 31, 32);  slice_scatter_820 = copy_282 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3379: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_823, 1, 31, 32)
        copy_283: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3379, exp_63);  slice_3379 = exp_63 = None
        slice_3382: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_823, 1, 31, 32);  slice_3382 = None
        slice_scatter_850: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_823, copy_283, 1, 31, 32);  slice_scatter_823 = copy_283 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3390: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_826, 1, 31, 32)
        copy_284: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3390, clamp_min_159);  slice_3390 = None
        slice_3393: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_826, 1, 31, 32);  slice_3393 = None
        slice_scatter_853: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_826, copy_284, 1, 31, 32);  slice_scatter_826 = copy_284 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3401: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_829, 1, 31, 32)
        copy_285: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3401, add_249);  slice_3401 = None
        slice_3404: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_829, 1, 31, 32);  slice_3404 = None
        slice_scatter_856: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_829, copy_285, 1, 31, 32);  slice_scatter_829 = copy_285 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_3412: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_832, 1, 31, 32)
        copy_286: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3412, clamp_min_156);  slice_3412 = None
        slice_3415: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_832, 1, 31, 32);  slice_3415 = None
        slice_scatter_859: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_832, copy_286, 1, 31, 32);  slice_scatter_832 = copy_286 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_3423: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_835, 1, 31, 32)
        copy_287: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3423, add_248);  slice_3423 = None
        slice_3426: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_835, 1, 31, 32);  slice_3426 = None
        slice_scatter_862: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_835, copy_287, 1, 31, 32);  slice_scatter_835 = copy_287 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_64: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_31)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_160: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_64, 1e-06);  exp_64 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_3431: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 32, 33)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3434: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 32, 33)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3437: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 32, 33)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_64: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_3431, clamp_min_160);  slice_3431 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_448: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_248, 0.95);  add_248 = None
        mul_449: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3434, 0.05);  slice_3434 = None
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
        clamp_min_161: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_258, 0.0);  add_258 = None
        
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
        mul_458: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_256, slice_3437);  slice_3437 = None
        mul_459: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_458, sub_128);  mul_458 = sub_128 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_460: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_459, 0.02);  mul_459 = None
        add_263: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_31, mul_460);  clamp_max_31 = mul_460 = None
        clamp_min_163: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_263, -8.0);  add_263 = None
        clamp_max_32: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_163, 8.0);  clamp_min_163 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_65: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_32)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_131: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_65)
        mul_461: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_131, add_261);  sub_131 = add_261 = None
        clamp_min_164: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_461, 1e-06);  mul_461 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3443: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_838, 1, 32, 33)
        copy_288: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3443, div_65);  slice_3443 = div_65 = None
        slice_3446: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_838, 1, 32, 33);  slice_3446 = None
        slice_scatter_865: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_838, copy_288, 1, 32, 33);  slice_scatter_838 = copy_288 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3454: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_841, 1, 32, 33)
        copy_289: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3454, div_64);  slice_3454 = div_64 = None
        slice_3457: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_841, 1, 32, 33);  slice_3457 = None
        slice_scatter_868: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_841, copy_289, 1, 32, 33);  slice_scatter_841 = copy_289 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_3465: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_844, 1, 32, 33)
        copy_290: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3465, sigmoid_32);  slice_3465 = sigmoid_32 = None
        slice_3468: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_844, 1, 32, 33);  slice_3468 = None
        slice_scatter_871: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_844, copy_290, 1, 32, 33);  slice_scatter_844 = copy_290 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_3476: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_847, 1, 32, 33)
        copy_291: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3476, clamp_min_160);  slice_3476 = clamp_min_160 = None
        slice_3479: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_847, 1, 32, 33);  slice_3479 = None
        slice_scatter_874: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_847, copy_291, 1, 32, 33);  slice_scatter_847 = copy_291 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3487: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_850, 1, 32, 33)
        copy_292: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3487, exp_65);  slice_3487 = exp_65 = None
        slice_3490: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_850, 1, 32, 33);  slice_3490 = None
        slice_scatter_877: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_850, copy_292, 1, 32, 33);  slice_scatter_850 = copy_292 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3498: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_853, 1, 32, 33)
        copy_293: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3498, clamp_min_164);  slice_3498 = None
        slice_3501: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_853, 1, 32, 33);  slice_3501 = None
        slice_scatter_880: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_853, copy_293, 1, 32, 33);  slice_scatter_853 = copy_293 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3509: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_856, 1, 32, 33)
        copy_294: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3509, add_257);  slice_3509 = None
        slice_3512: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_856, 1, 32, 33);  slice_3512 = None
        slice_scatter_883: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_856, copy_294, 1, 32, 33);  slice_scatter_856 = copy_294 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_3520: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_859, 1, 32, 33)
        copy_295: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3520, clamp_min_161);  slice_3520 = None
        slice_3523: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_859, 1, 32, 33);  slice_3523 = None
        slice_scatter_886: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_859, copy_295, 1, 32, 33);  slice_scatter_859 = copy_295 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_3531: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_862, 1, 32, 33)
        copy_296: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3531, add_256);  slice_3531 = None
        slice_3534: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_862, 1, 32, 33);  slice_3534 = None
        slice_scatter_889: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_862, copy_296, 1, 32, 33);  slice_scatter_862 = copy_296 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_66: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_32)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_165: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_66, 1e-06);  exp_66 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_3539: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 33, 34)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3542: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 33, 34)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3545: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 33, 34)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_66: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_3539, clamp_min_165);  slice_3539 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_462: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_256, 0.95);  add_256 = None
        mul_463: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3542, 0.05);  slice_3542 = None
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
        clamp_min_166: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_266, 0.0);  add_266 = None
        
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
        mul_472: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_264, slice_3545);  slice_3545 = None
        mul_473: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_472, sub_132);  mul_472 = sub_132 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_474: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_473, 0.02);  mul_473 = None
        add_271: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_32, mul_474);  clamp_max_32 = mul_474 = None
        clamp_min_168: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_271, -8.0);  add_271 = None
        clamp_max_33: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_168, 8.0);  clamp_min_168 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_67: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_33)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_135: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_67)
        mul_475: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_135, add_269);  sub_135 = add_269 = None
        clamp_min_169: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_475, 1e-06);  mul_475 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3551: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_865, 1, 33, 34)
        copy_297: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3551, div_67);  slice_3551 = div_67 = None
        slice_3554: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_865, 1, 33, 34);  slice_3554 = None
        slice_scatter_892: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_865, copy_297, 1, 33, 34);  slice_scatter_865 = copy_297 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3562: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_868, 1, 33, 34)
        copy_298: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3562, div_66);  slice_3562 = div_66 = None
        slice_3565: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_868, 1, 33, 34);  slice_3565 = None
        slice_scatter_895: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_868, copy_298, 1, 33, 34);  slice_scatter_868 = copy_298 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_3573: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_871, 1, 33, 34)
        copy_299: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3573, sigmoid_33);  slice_3573 = sigmoid_33 = None
        slice_3576: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_871, 1, 33, 34);  slice_3576 = None
        slice_scatter_898: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_871, copy_299, 1, 33, 34);  slice_scatter_871 = copy_299 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_3584: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_874, 1, 33, 34)
        copy_300: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3584, clamp_min_165);  slice_3584 = clamp_min_165 = None
        slice_3587: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_874, 1, 33, 34);  slice_3587 = None
        slice_scatter_901: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_874, copy_300, 1, 33, 34);  slice_scatter_874 = copy_300 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3595: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_877, 1, 33, 34)
        copy_301: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3595, exp_67);  slice_3595 = exp_67 = None
        slice_3598: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_877, 1, 33, 34);  slice_3598 = None
        slice_scatter_904: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_877, copy_301, 1, 33, 34);  slice_scatter_877 = copy_301 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3606: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_880, 1, 33, 34)
        copy_302: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3606, clamp_min_169);  slice_3606 = None
        slice_3609: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_880, 1, 33, 34);  slice_3609 = None
        slice_scatter_907: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_880, copy_302, 1, 33, 34);  slice_scatter_880 = copy_302 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3617: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_883, 1, 33, 34)
        copy_303: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3617, add_265);  slice_3617 = None
        slice_3620: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_883, 1, 33, 34);  slice_3620 = None
        slice_scatter_910: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_883, copy_303, 1, 33, 34);  slice_scatter_883 = copy_303 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_3628: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_886, 1, 33, 34)
        copy_304: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3628, clamp_min_166);  slice_3628 = None
        slice_3631: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_886, 1, 33, 34);  slice_3631 = None
        slice_scatter_913: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_886, copy_304, 1, 33, 34);  slice_scatter_886 = copy_304 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_3639: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_889, 1, 33, 34)
        copy_305: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3639, add_264);  slice_3639 = None
        slice_3642: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_889, 1, 33, 34);  slice_3642 = None
        slice_scatter_916: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_889, copy_305, 1, 33, 34);  slice_scatter_889 = copy_305 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_68: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_33)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_170: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_68, 1e-06);  exp_68 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_3647: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 34, 35)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3650: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 34, 35)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3653: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 34, 35)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_68: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_3647, clamp_min_170);  slice_3647 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_476: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_264, 0.95);  add_264 = None
        mul_477: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3650, 0.05);  slice_3650 = None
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
        clamp_min_171: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_274, 0.0);  add_274 = None
        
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
        mul_486: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_272, slice_3653);  slice_3653 = None
        mul_487: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_486, sub_136);  mul_486 = sub_136 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_488: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_487, 0.02);  mul_487 = None
        add_279: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_33, mul_488);  clamp_max_33 = mul_488 = None
        clamp_min_173: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_279, -8.0);  add_279 = None
        clamp_max_34: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_173, 8.0);  clamp_min_173 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_69: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_34)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_139: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_69)
        mul_489: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_139, add_277);  sub_139 = add_277 = None
        clamp_min_174: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_489, 1e-06);  mul_489 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3659: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_892, 1, 34, 35)
        copy_306: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3659, div_69);  slice_3659 = div_69 = None
        slice_3662: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_892, 1, 34, 35);  slice_3662 = None
        slice_scatter_919: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_892, copy_306, 1, 34, 35);  slice_scatter_892 = copy_306 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3670: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_895, 1, 34, 35)
        copy_307: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3670, div_68);  slice_3670 = div_68 = None
        slice_3673: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_895, 1, 34, 35);  slice_3673 = None
        slice_scatter_922: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_895, copy_307, 1, 34, 35);  slice_scatter_895 = copy_307 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_3681: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_898, 1, 34, 35)
        copy_308: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3681, sigmoid_34);  slice_3681 = sigmoid_34 = None
        slice_3684: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_898, 1, 34, 35);  slice_3684 = None
        slice_scatter_925: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_898, copy_308, 1, 34, 35);  slice_scatter_898 = copy_308 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_3692: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_901, 1, 34, 35)
        copy_309: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3692, clamp_min_170);  slice_3692 = clamp_min_170 = None
        slice_3695: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_901, 1, 34, 35);  slice_3695 = None
        slice_scatter_928: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_901, copy_309, 1, 34, 35);  slice_scatter_901 = copy_309 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3703: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_904, 1, 34, 35)
        copy_310: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3703, exp_69);  slice_3703 = exp_69 = None
        slice_3706: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_904, 1, 34, 35);  slice_3706 = None
        slice_scatter_931: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_904, copy_310, 1, 34, 35);  slice_scatter_904 = copy_310 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3714: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_907, 1, 34, 35)
        copy_311: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3714, clamp_min_174);  slice_3714 = None
        slice_3717: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_907, 1, 34, 35);  slice_3717 = None
        slice_scatter_934: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_907, copy_311, 1, 34, 35);  slice_scatter_907 = copy_311 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3725: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_910, 1, 34, 35)
        copy_312: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3725, add_273);  slice_3725 = None
        slice_3728: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_910, 1, 34, 35);  slice_3728 = None
        slice_scatter_937: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_910, copy_312, 1, 34, 35);  slice_scatter_910 = copy_312 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_3736: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_913, 1, 34, 35)
        copy_313: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3736, clamp_min_171);  slice_3736 = None
        slice_3739: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_913, 1, 34, 35);  slice_3739 = None
        slice_scatter_940: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_913, copy_313, 1, 34, 35);  slice_scatter_913 = copy_313 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_3747: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_916, 1, 34, 35)
        copy_314: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3747, add_272);  slice_3747 = None
        slice_3750: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_916, 1, 34, 35);  slice_3750 = None
        slice_scatter_943: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_916, copy_314, 1, 34, 35);  slice_scatter_916 = copy_314 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_70: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_34)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_175: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_70, 1e-06);  exp_70 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_3755: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 35, 36)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3758: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 35, 36)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3761: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 35, 36)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_70: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_3755, clamp_min_175);  slice_3755 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_490: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_272, 0.95);  add_272 = None
        mul_491: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3758, 0.05);  slice_3758 = None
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
        clamp_min_176: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_282, 0.0);  add_282 = None
        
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
        mul_500: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_280, slice_3761);  slice_3761 = None
        mul_501: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_500, sub_140);  mul_500 = sub_140 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_502: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_501, 0.02);  mul_501 = None
        add_287: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_34, mul_502);  clamp_max_34 = mul_502 = None
        clamp_min_178: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_287, -8.0);  add_287 = None
        clamp_max_35: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_178, 8.0);  clamp_min_178 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_71: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_35)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_143: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_71)
        mul_503: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_143, add_285);  sub_143 = add_285 = None
        clamp_min_179: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_503, 1e-06);  mul_503 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3767: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_919, 1, 35, 36)
        copy_315: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3767, div_71);  slice_3767 = div_71 = None
        slice_3770: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_919, 1, 35, 36);  slice_3770 = None
        slice_scatter_946: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_919, copy_315, 1, 35, 36);  slice_scatter_919 = copy_315 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3778: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_922, 1, 35, 36)
        copy_316: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3778, div_70);  slice_3778 = div_70 = None
        slice_3781: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_922, 1, 35, 36);  slice_3781 = None
        slice_scatter_949: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_922, copy_316, 1, 35, 36);  slice_scatter_922 = copy_316 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_3789: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_925, 1, 35, 36)
        copy_317: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3789, sigmoid_35);  slice_3789 = sigmoid_35 = None
        slice_3792: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_925, 1, 35, 36);  slice_3792 = None
        slice_scatter_952: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_925, copy_317, 1, 35, 36);  slice_scatter_925 = copy_317 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_3800: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_928, 1, 35, 36)
        copy_318: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3800, clamp_min_175);  slice_3800 = clamp_min_175 = None
        slice_3803: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_928, 1, 35, 36);  slice_3803 = None
        slice_scatter_955: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_928, copy_318, 1, 35, 36);  slice_scatter_928 = copy_318 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3811: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_931, 1, 35, 36)
        copy_319: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3811, exp_71);  slice_3811 = exp_71 = None
        slice_3814: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_931, 1, 35, 36);  slice_3814 = None
        slice_scatter_958: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_931, copy_319, 1, 35, 36);  slice_scatter_931 = copy_319 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3822: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_934, 1, 35, 36)
        copy_320: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3822, clamp_min_179);  slice_3822 = None
        slice_3825: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_934, 1, 35, 36);  slice_3825 = None
        slice_scatter_961: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_934, copy_320, 1, 35, 36);  slice_scatter_934 = copy_320 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3833: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_937, 1, 35, 36)
        copy_321: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3833, add_281);  slice_3833 = None
        slice_3836: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_937, 1, 35, 36);  slice_3836 = None
        slice_scatter_964: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_937, copy_321, 1, 35, 36);  slice_scatter_937 = copy_321 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_3844: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_940, 1, 35, 36)
        copy_322: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3844, clamp_min_176);  slice_3844 = None
        slice_3847: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_940, 1, 35, 36);  slice_3847 = None
        slice_scatter_967: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_940, copy_322, 1, 35, 36);  slice_scatter_940 = copy_322 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_3855: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_943, 1, 35, 36)
        copy_323: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3855, add_280);  slice_3855 = None
        slice_3858: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_943, 1, 35, 36);  slice_3858 = None
        slice_scatter_970: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_943, copy_323, 1, 35, 36);  slice_scatter_943 = copy_323 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_72: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_35)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_180: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_72, 1e-06);  exp_72 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_3863: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 36, 37)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3866: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 36, 37)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3869: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 36, 37)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_72: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_3863, clamp_min_180);  slice_3863 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_504: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_280, 0.95);  add_280 = None
        mul_505: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3866, 0.05);  slice_3866 = None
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
        clamp_min_181: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_290, 0.0);  add_290 = None
        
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
        mul_514: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_288, slice_3869);  slice_3869 = None
        mul_515: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_514, sub_144);  mul_514 = sub_144 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_516: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_515, 0.02);  mul_515 = None
        add_295: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_35, mul_516);  clamp_max_35 = mul_516 = None
        clamp_min_183: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_295, -8.0);  add_295 = None
        clamp_max_36: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_183, 8.0);  clamp_min_183 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_73: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_36)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_147: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_73)
        mul_517: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_147, add_293);  sub_147 = add_293 = None
        clamp_min_184: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_517, 1e-06);  mul_517 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3875: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_946, 1, 36, 37)
        copy_324: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3875, div_73);  slice_3875 = div_73 = None
        slice_3878: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_946, 1, 36, 37);  slice_3878 = None
        slice_scatter_973: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_946, copy_324, 1, 36, 37);  slice_scatter_946 = copy_324 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3886: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_949, 1, 36, 37)
        copy_325: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3886, div_72);  slice_3886 = div_72 = None
        slice_3889: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_949, 1, 36, 37);  slice_3889 = None
        slice_scatter_976: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_949, copy_325, 1, 36, 37);  slice_scatter_949 = copy_325 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_3897: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_952, 1, 36, 37)
        copy_326: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3897, sigmoid_36);  slice_3897 = sigmoid_36 = None
        slice_3900: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_952, 1, 36, 37);  slice_3900 = None
        slice_scatter_979: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_952, copy_326, 1, 36, 37);  slice_scatter_952 = copy_326 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_3908: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_955, 1, 36, 37)
        copy_327: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3908, clamp_min_180);  slice_3908 = clamp_min_180 = None
        slice_3911: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_955, 1, 36, 37);  slice_3911 = None
        slice_scatter_982: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_955, copy_327, 1, 36, 37);  slice_scatter_955 = copy_327 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_3919: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_958, 1, 36, 37)
        copy_328: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3919, exp_73);  slice_3919 = exp_73 = None
        slice_3922: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_958, 1, 36, 37);  slice_3922 = None
        slice_scatter_985: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_958, copy_328, 1, 36, 37);  slice_scatter_958 = copy_328 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_3930: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_961, 1, 36, 37)
        copy_329: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3930, clamp_min_184);  slice_3930 = None
        slice_3933: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_961, 1, 36, 37);  slice_3933 = None
        slice_scatter_988: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_961, copy_329, 1, 36, 37);  slice_scatter_961 = copy_329 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_3941: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_964, 1, 36, 37)
        copy_330: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3941, add_289);  slice_3941 = None
        slice_3944: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_964, 1, 36, 37);  slice_3944 = None
        slice_scatter_991: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_964, copy_330, 1, 36, 37);  slice_scatter_964 = copy_330 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_3952: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_967, 1, 36, 37)
        copy_331: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3952, clamp_min_181);  slice_3952 = None
        slice_3955: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_967, 1, 36, 37);  slice_3955 = None
        slice_scatter_994: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_967, copy_331, 1, 36, 37);  slice_scatter_967 = copy_331 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_3963: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_970, 1, 36, 37)
        copy_332: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3963, add_288);  slice_3963 = None
        slice_3966: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_970, 1, 36, 37);  slice_3966 = None
        slice_scatter_997: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_970, copy_332, 1, 36, 37);  slice_scatter_970 = copy_332 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_74: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_36)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_185: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_74, 1e-06);  exp_74 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_3971: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 37, 38)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_3974: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 37, 38)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_3977: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 37, 38)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_74: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_3971, clamp_min_185);  slice_3971 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_518: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_288, 0.95);  add_288 = None
        mul_519: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_3974, 0.05);  slice_3974 = None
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
        clamp_min_186: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_298, 0.0);  add_298 = None
        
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
        mul_528: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_296, slice_3977);  slice_3977 = None
        mul_529: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_528, sub_148);  mul_528 = sub_148 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_530: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_529, 0.02);  mul_529 = None
        add_303: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_36, mul_530);  clamp_max_36 = mul_530 = None
        clamp_min_188: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_303, -8.0);  add_303 = None
        clamp_max_37: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_188, 8.0);  clamp_min_188 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_75: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_37)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_151: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_75)
        mul_531: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_151, add_301);  sub_151 = add_301 = None
        clamp_min_189: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_531, 1e-06);  mul_531 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_3983: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_973, 1, 37, 38)
        copy_333: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3983, div_75);  slice_3983 = div_75 = None
        slice_3986: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_973, 1, 37, 38);  slice_3986 = None
        slice_scatter_1000: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_973, copy_333, 1, 37, 38);  slice_scatter_973 = copy_333 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_3994: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_976, 1, 37, 38)
        copy_334: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_3994, div_74);  slice_3994 = div_74 = None
        slice_3997: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_976, 1, 37, 38);  slice_3997 = None
        slice_scatter_1003: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_976, copy_334, 1, 37, 38);  slice_scatter_976 = copy_334 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4005: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_979, 1, 37, 38)
        copy_335: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4005, sigmoid_37);  slice_4005 = sigmoid_37 = None
        slice_4008: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_979, 1, 37, 38);  slice_4008 = None
        slice_scatter_1006: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_979, copy_335, 1, 37, 38);  slice_scatter_979 = copy_335 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4016: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_982, 1, 37, 38)
        copy_336: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4016, clamp_min_185);  slice_4016 = clamp_min_185 = None
        slice_4019: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_982, 1, 37, 38);  slice_4019 = None
        slice_scatter_1009: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_982, copy_336, 1, 37, 38);  slice_scatter_982 = copy_336 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4027: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_985, 1, 37, 38)
        copy_337: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4027, exp_75);  slice_4027 = exp_75 = None
        slice_4030: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_985, 1, 37, 38);  slice_4030 = None
        slice_scatter_1012: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_985, copy_337, 1, 37, 38);  slice_scatter_985 = copy_337 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_4038: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_988, 1, 37, 38)
        copy_338: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4038, clamp_min_189);  slice_4038 = None
        slice_4041: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_988, 1, 37, 38);  slice_4041 = None
        slice_scatter_1015: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_988, copy_338, 1, 37, 38);  slice_scatter_988 = copy_338 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_4049: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_991, 1, 37, 38)
        copy_339: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4049, add_297);  slice_4049 = None
        slice_4052: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_991, 1, 37, 38);  slice_4052 = None
        slice_scatter_1018: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_991, copy_339, 1, 37, 38);  slice_scatter_991 = copy_339 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4060: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_994, 1, 37, 38)
        copy_340: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4060, clamp_min_186);  slice_4060 = None
        slice_4063: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_994, 1, 37, 38);  slice_4063 = None
        slice_scatter_1021: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_994, copy_340, 1, 37, 38);  slice_scatter_994 = copy_340 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4071: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_997, 1, 37, 38)
        copy_341: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4071, add_296);  slice_4071 = None
        slice_4074: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_997, 1, 37, 38);  slice_4074 = None
        slice_scatter_1024: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_997, copy_341, 1, 37, 38);  slice_scatter_997 = copy_341 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_76: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_37)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_190: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_76, 1e-06);  exp_76 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4079: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 38, 39)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4082: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 38, 39)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4085: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 38, 39)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_76: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4079, clamp_min_190);  slice_4079 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_532: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_296, 0.95);  add_296 = None
        mul_533: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4082, 0.05);  slice_4082 = None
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
        clamp_min_191: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_306, 0.0);  add_306 = None
        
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
        mul_542: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_304, slice_4085);  slice_4085 = None
        mul_543: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_542, sub_152);  mul_542 = sub_152 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_544: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_543, 0.02);  mul_543 = None
        add_311: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_37, mul_544);  clamp_max_37 = mul_544 = None
        clamp_min_193: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_311, -8.0);  add_311 = None
        clamp_max_38: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_193, 8.0);  clamp_min_193 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_77: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_38)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_155: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_77)
        mul_545: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_155, add_309);  sub_155 = add_309 = None
        clamp_min_194: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_545, 1e-06);  mul_545 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4091: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1000, 1, 38, 39)
        copy_342: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4091, div_77);  slice_4091 = div_77 = None
        slice_4094: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1000, 1, 38, 39);  slice_4094 = None
        slice_scatter_1027: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1000, copy_342, 1, 38, 39);  slice_scatter_1000 = copy_342 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4102: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1003, 1, 38, 39)
        copy_343: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4102, div_76);  slice_4102 = div_76 = None
        slice_4105: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1003, 1, 38, 39);  slice_4105 = None
        slice_scatter_1030: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1003, copy_343, 1, 38, 39);  slice_scatter_1003 = copy_343 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4113: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1006, 1, 38, 39)
        copy_344: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4113, sigmoid_38);  slice_4113 = sigmoid_38 = None
        slice_4116: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1006, 1, 38, 39);  slice_4116 = None
        slice_scatter_1033: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1006, copy_344, 1, 38, 39);  slice_scatter_1006 = copy_344 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4124: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1009, 1, 38, 39)
        copy_345: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4124, clamp_min_190);  slice_4124 = clamp_min_190 = None
        slice_4127: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1009, 1, 38, 39);  slice_4127 = None
        slice_scatter_1036: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1009, copy_345, 1, 38, 39);  slice_scatter_1009 = copy_345 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4135: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1012, 1, 38, 39)
        copy_346: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4135, exp_77);  slice_4135 = exp_77 = None
        slice_4138: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1012, 1, 38, 39);  slice_4138 = None
        slice_scatter_1039: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1012, copy_346, 1, 38, 39);  slice_scatter_1012 = copy_346 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_4146: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1015, 1, 38, 39)
        copy_347: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4146, clamp_min_194);  slice_4146 = None
        slice_4149: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1015, 1, 38, 39);  slice_4149 = None
        slice_scatter_1042: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1015, copy_347, 1, 38, 39);  slice_scatter_1015 = copy_347 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_4157: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1018, 1, 38, 39)
        copy_348: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4157, add_305);  slice_4157 = None
        slice_4160: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1018, 1, 38, 39);  slice_4160 = None
        slice_scatter_1045: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1018, copy_348, 1, 38, 39);  slice_scatter_1018 = copy_348 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4168: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1021, 1, 38, 39)
        copy_349: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4168, clamp_min_191);  slice_4168 = None
        slice_4171: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1021, 1, 38, 39);  slice_4171 = None
        slice_scatter_1048: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1021, copy_349, 1, 38, 39);  slice_scatter_1021 = copy_349 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4179: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1024, 1, 38, 39)
        copy_350: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4179, add_304);  slice_4179 = None
        slice_4182: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1024, 1, 38, 39);  slice_4182 = None
        slice_scatter_1051: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1024, copy_350, 1, 38, 39);  slice_scatter_1024 = copy_350 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_78: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_38)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_195: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_78, 1e-06);  exp_78 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4187: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 39, 40)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4190: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 39, 40)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4193: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 39, 40)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_78: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4187, clamp_min_195);  slice_4187 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_546: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_304, 0.95);  add_304 = None
        mul_547: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4190, 0.05);  slice_4190 = None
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
        clamp_min_196: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_314, 0.0);  add_314 = None
        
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
        mul_556: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_312, slice_4193);  slice_4193 = None
        mul_557: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_556, sub_156);  mul_556 = sub_156 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_558: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_557, 0.02);  mul_557 = None
        add_319: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_38, mul_558);  clamp_max_38 = mul_558 = None
        clamp_min_198: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_319, -8.0);  add_319 = None
        clamp_max_39: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_198, 8.0);  clamp_min_198 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_79: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_39)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_159: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_79)
        mul_559: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_159, add_317);  sub_159 = add_317 = None
        clamp_min_199: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_559, 1e-06);  mul_559 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4199: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1027, 1, 39, 40)
        copy_351: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4199, div_79);  slice_4199 = div_79 = None
        slice_4202: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1027, 1, 39, 40);  slice_4202 = None
        slice_scatter_1054: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1027, copy_351, 1, 39, 40);  slice_scatter_1027 = copy_351 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4210: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1030, 1, 39, 40)
        copy_352: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4210, div_78);  slice_4210 = div_78 = None
        slice_4213: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1030, 1, 39, 40);  slice_4213 = None
        slice_scatter_1057: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1030, copy_352, 1, 39, 40);  slice_scatter_1030 = copy_352 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4221: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1033, 1, 39, 40)
        copy_353: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4221, sigmoid_39);  slice_4221 = sigmoid_39 = None
        slice_4224: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1033, 1, 39, 40);  slice_4224 = None
        slice_scatter_1060: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1033, copy_353, 1, 39, 40);  slice_scatter_1033 = copy_353 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4232: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1036, 1, 39, 40)
        copy_354: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4232, clamp_min_195);  slice_4232 = clamp_min_195 = None
        slice_4235: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1036, 1, 39, 40);  slice_4235 = None
        slice_scatter_1063: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1036, copy_354, 1, 39, 40);  slice_scatter_1036 = copy_354 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4243: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1039, 1, 39, 40)
        copy_355: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4243, exp_79);  slice_4243 = exp_79 = None
        slice_4246: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1039, 1, 39, 40);  slice_4246 = None
        slice_scatter_1066: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1039, copy_355, 1, 39, 40);  slice_scatter_1039 = copy_355 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_4254: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1042, 1, 39, 40)
        copy_356: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4254, clamp_min_199);  slice_4254 = None
        slice_4257: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1042, 1, 39, 40);  slice_4257 = None
        slice_scatter_1069: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1042, copy_356, 1, 39, 40);  slice_scatter_1042 = copy_356 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_4265: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1045, 1, 39, 40)
        copy_357: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4265, add_313);  slice_4265 = None
        slice_4268: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1045, 1, 39, 40);  slice_4268 = None
        slice_scatter_1072: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1045, copy_357, 1, 39, 40);  slice_scatter_1045 = copy_357 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4276: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1048, 1, 39, 40)
        copy_358: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4276, clamp_min_196);  slice_4276 = None
        slice_4279: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1048, 1, 39, 40);  slice_4279 = None
        slice_scatter_1075: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1048, copy_358, 1, 39, 40);  slice_scatter_1048 = copy_358 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4287: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1051, 1, 39, 40)
        copy_359: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4287, add_312);  slice_4287 = None
        slice_4290: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1051, 1, 39, 40);  slice_4290 = None
        slice_scatter_1078: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1051, copy_359, 1, 39, 40);  slice_scatter_1051 = copy_359 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_80: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_39)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_200: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_80, 1e-06);  exp_80 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4295: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 40, 41)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4298: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 40, 41)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4301: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 40, 41)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_80: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4295, clamp_min_200);  slice_4295 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_560: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_312, 0.95);  add_312 = None
        mul_561: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4298, 0.05);  slice_4298 = None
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
        clamp_min_201: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_322, 0.0);  add_322 = None
        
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
        mul_570: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_320, slice_4301);  slice_4301 = None
        mul_571: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_570, sub_160);  mul_570 = sub_160 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_572: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_571, 0.02);  mul_571 = None
        add_327: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_39, mul_572);  clamp_max_39 = mul_572 = None
        clamp_min_203: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_327, -8.0);  add_327 = None
        clamp_max_40: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_203, 8.0);  clamp_min_203 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_81: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_40)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_163: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_81)
        mul_573: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_163, add_325);  sub_163 = add_325 = None
        clamp_min_204: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_573, 1e-06);  mul_573 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4307: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1054, 1, 40, 41)
        copy_360: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4307, div_81);  slice_4307 = div_81 = None
        slice_4310: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1054, 1, 40, 41);  slice_4310 = None
        slice_scatter_1081: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1054, copy_360, 1, 40, 41);  slice_scatter_1054 = copy_360 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4318: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1057, 1, 40, 41)
        copy_361: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4318, div_80);  slice_4318 = div_80 = None
        slice_4321: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1057, 1, 40, 41);  slice_4321 = None
        slice_scatter_1084: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1057, copy_361, 1, 40, 41);  slice_scatter_1057 = copy_361 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4329: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1060, 1, 40, 41)
        copy_362: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4329, sigmoid_40);  slice_4329 = sigmoid_40 = None
        slice_4332: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1060, 1, 40, 41);  slice_4332 = None
        slice_scatter_1087: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1060, copy_362, 1, 40, 41);  slice_scatter_1060 = copy_362 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4340: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1063, 1, 40, 41)
        copy_363: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4340, clamp_min_200);  slice_4340 = clamp_min_200 = None
        slice_4343: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1063, 1, 40, 41);  slice_4343 = None
        slice_scatter_1090: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1063, copy_363, 1, 40, 41);  slice_scatter_1063 = copy_363 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4351: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1066, 1, 40, 41)
        copy_364: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4351, exp_81);  slice_4351 = exp_81 = None
        slice_4354: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1066, 1, 40, 41);  slice_4354 = None
        slice_scatter_1093: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1066, copy_364, 1, 40, 41);  slice_scatter_1066 = copy_364 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_4362: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1069, 1, 40, 41)
        copy_365: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4362, clamp_min_204);  slice_4362 = None
        slice_4365: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1069, 1, 40, 41);  slice_4365 = None
        slice_scatter_1096: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1069, copy_365, 1, 40, 41);  slice_scatter_1069 = copy_365 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_4373: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1072, 1, 40, 41)
        copy_366: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4373, add_321);  slice_4373 = None
        slice_4376: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1072, 1, 40, 41);  slice_4376 = None
        slice_scatter_1099: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1072, copy_366, 1, 40, 41);  slice_scatter_1072 = copy_366 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4384: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1075, 1, 40, 41)
        copy_367: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4384, clamp_min_201);  slice_4384 = None
        slice_4387: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1075, 1, 40, 41);  slice_4387 = None
        slice_scatter_1102: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1075, copy_367, 1, 40, 41);  slice_scatter_1075 = copy_367 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4395: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1078, 1, 40, 41)
        copy_368: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4395, add_320);  slice_4395 = None
        slice_4398: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1078, 1, 40, 41);  slice_4398 = None
        slice_scatter_1105: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1078, copy_368, 1, 40, 41);  slice_scatter_1078 = copy_368 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_82: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_40)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_205: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_82, 1e-06);  exp_82 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4403: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 41, 42)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4406: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 41, 42)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4409: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 41, 42)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_82: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4403, clamp_min_205);  slice_4403 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_574: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_320, 0.95);  add_320 = None
        mul_575: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4406, 0.05);  slice_4406 = None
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
        clamp_min_206: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_330, 0.0);  add_330 = None
        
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
        mul_584: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_328, slice_4409);  slice_4409 = None
        mul_585: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_584, sub_164);  mul_584 = sub_164 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_586: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_585, 0.02);  mul_585 = None
        add_335: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_40, mul_586);  clamp_max_40 = mul_586 = None
        clamp_min_208: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_335, -8.0);  add_335 = None
        clamp_max_41: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_208, 8.0);  clamp_min_208 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_83: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_41)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_167: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_83)
        mul_587: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_167, add_333);  sub_167 = add_333 = None
        clamp_min_209: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_587, 1e-06);  mul_587 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4415: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1081, 1, 41, 42)
        copy_369: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4415, div_83);  slice_4415 = div_83 = None
        slice_4418: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1081, 1, 41, 42);  slice_4418 = None
        slice_scatter_1108: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1081, copy_369, 1, 41, 42);  slice_scatter_1081 = copy_369 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4426: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1084, 1, 41, 42)
        copy_370: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4426, div_82);  slice_4426 = div_82 = None
        slice_4429: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1084, 1, 41, 42);  slice_4429 = None
        slice_scatter_1111: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1084, copy_370, 1, 41, 42);  slice_scatter_1084 = copy_370 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4437: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1087, 1, 41, 42)
        copy_371: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4437, sigmoid_41);  slice_4437 = sigmoid_41 = None
        slice_4440: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1087, 1, 41, 42);  slice_4440 = None
        slice_scatter_1114: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1087, copy_371, 1, 41, 42);  slice_scatter_1087 = copy_371 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4448: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1090, 1, 41, 42)
        copy_372: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4448, clamp_min_205);  slice_4448 = clamp_min_205 = None
        slice_4451: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1090, 1, 41, 42);  slice_4451 = None
        slice_scatter_1117: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1090, copy_372, 1, 41, 42);  slice_scatter_1090 = copy_372 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4459: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1093, 1, 41, 42)
        copy_373: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4459, exp_83);  slice_4459 = exp_83 = None
        slice_4462: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1093, 1, 41, 42);  slice_4462 = None
        slice_scatter_1120: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1093, copy_373, 1, 41, 42);  slice_scatter_1093 = copy_373 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_4470: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1096, 1, 41, 42)
        copy_374: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4470, clamp_min_209);  slice_4470 = None
        slice_4473: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1096, 1, 41, 42);  slice_4473 = None
        slice_scatter_1123: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1096, copy_374, 1, 41, 42);  slice_scatter_1096 = copy_374 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_4481: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1099, 1, 41, 42)
        copy_375: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4481, add_329);  slice_4481 = None
        slice_4484: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1099, 1, 41, 42);  slice_4484 = None
        slice_scatter_1126: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1099, copy_375, 1, 41, 42);  slice_scatter_1099 = copy_375 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4492: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1102, 1, 41, 42)
        copy_376: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4492, clamp_min_206);  slice_4492 = None
        slice_4495: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1102, 1, 41, 42);  slice_4495 = None
        slice_scatter_1129: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1102, copy_376, 1, 41, 42);  slice_scatter_1102 = copy_376 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4503: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1105, 1, 41, 42)
        copy_377: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4503, add_328);  slice_4503 = None
        slice_4506: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1105, 1, 41, 42);  slice_4506 = None
        slice_scatter_1132: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1105, copy_377, 1, 41, 42);  slice_scatter_1105 = copy_377 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_84: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_41)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_210: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_84, 1e-06);  exp_84 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4511: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 42, 43)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4514: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 42, 43)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4517: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 42, 43)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_84: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4511, clamp_min_210);  slice_4511 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_588: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_328, 0.95);  add_328 = None
        mul_589: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4514, 0.05);  slice_4514 = None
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
        clamp_min_211: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_338, 0.0);  add_338 = None
        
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
        mul_598: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_336, slice_4517);  slice_4517 = None
        mul_599: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_598, sub_168);  mul_598 = sub_168 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_600: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_599, 0.02);  mul_599 = None
        add_343: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_41, mul_600);  clamp_max_41 = mul_600 = None
        clamp_min_213: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_343, -8.0);  add_343 = None
        clamp_max_42: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_213, 8.0);  clamp_min_213 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_85: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_42)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_171: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_85)
        mul_601: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_171, add_341);  sub_171 = add_341 = None
        clamp_min_214: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_601, 1e-06);  mul_601 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4523: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1108, 1, 42, 43)
        copy_378: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4523, div_85);  slice_4523 = div_85 = None
        slice_4526: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1108, 1, 42, 43);  slice_4526 = None
        slice_scatter_1135: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1108, copy_378, 1, 42, 43);  slice_scatter_1108 = copy_378 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4534: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1111, 1, 42, 43)
        copy_379: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4534, div_84);  slice_4534 = div_84 = None
        slice_4537: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1111, 1, 42, 43);  slice_4537 = None
        slice_scatter_1138: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1111, copy_379, 1, 42, 43);  slice_scatter_1111 = copy_379 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4545: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1114, 1, 42, 43)
        copy_380: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4545, sigmoid_42);  slice_4545 = sigmoid_42 = None
        slice_4548: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1114, 1, 42, 43);  slice_4548 = None
        slice_scatter_1141: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1114, copy_380, 1, 42, 43);  slice_scatter_1114 = copy_380 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4556: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1117, 1, 42, 43)
        copy_381: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4556, clamp_min_210);  slice_4556 = clamp_min_210 = None
        slice_4559: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1117, 1, 42, 43);  slice_4559 = None
        slice_scatter_1144: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1117, copy_381, 1, 42, 43);  slice_scatter_1117 = copy_381 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4567: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1120, 1, 42, 43)
        copy_382: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4567, exp_85);  slice_4567 = exp_85 = None
        slice_4570: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1120, 1, 42, 43);  slice_4570 = None
        slice_scatter_1147: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1120, copy_382, 1, 42, 43);  slice_scatter_1120 = copy_382 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_4578: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1123, 1, 42, 43)
        copy_383: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4578, clamp_min_214);  slice_4578 = None
        slice_4581: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1123, 1, 42, 43);  slice_4581 = None
        slice_scatter_1150: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1123, copy_383, 1, 42, 43);  slice_scatter_1123 = copy_383 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_4589: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1126, 1, 42, 43)
        copy_384: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4589, add_337);  slice_4589 = None
        slice_4592: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1126, 1, 42, 43);  slice_4592 = None
        slice_scatter_1153: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1126, copy_384, 1, 42, 43);  slice_scatter_1126 = copy_384 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4600: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1129, 1, 42, 43)
        copy_385: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4600, clamp_min_211);  slice_4600 = None
        slice_4603: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1129, 1, 42, 43);  slice_4603 = None
        slice_scatter_1156: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1129, copy_385, 1, 42, 43);  slice_scatter_1129 = copy_385 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4611: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1132, 1, 42, 43)
        copy_386: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4611, add_336);  slice_4611 = None
        slice_4614: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1132, 1, 42, 43);  slice_4614 = None
        slice_scatter_1159: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1132, copy_386, 1, 42, 43);  slice_scatter_1132 = copy_386 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_86: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_42)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_215: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_86, 1e-06);  exp_86 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4619: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 43, 44)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4622: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 43, 44)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4625: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 43, 44)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_86: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4619, clamp_min_215);  slice_4619 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_602: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_336, 0.95);  add_336 = None
        mul_603: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4622, 0.05);  slice_4622 = None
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
        clamp_min_216: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_346, 0.0);  add_346 = None
        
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
        mul_612: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_344, slice_4625);  slice_4625 = None
        mul_613: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_612, sub_172);  mul_612 = sub_172 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_614: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_613, 0.02);  mul_613 = None
        add_351: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_42, mul_614);  clamp_max_42 = mul_614 = None
        clamp_min_218: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_351, -8.0);  add_351 = None
        clamp_max_43: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_218, 8.0);  clamp_min_218 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_87: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_43)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_175: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_87)
        mul_615: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_175, add_349);  sub_175 = add_349 = None
        clamp_min_219: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_615, 1e-06);  mul_615 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4631: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1135, 1, 43, 44)
        copy_387: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4631, div_87);  slice_4631 = div_87 = None
        slice_4634: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1135, 1, 43, 44);  slice_4634 = None
        slice_scatter_1162: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1135, copy_387, 1, 43, 44);  slice_scatter_1135 = copy_387 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4642: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1138, 1, 43, 44)
        copy_388: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4642, div_86);  slice_4642 = div_86 = None
        slice_4645: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1138, 1, 43, 44);  slice_4645 = None
        slice_scatter_1165: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1138, copy_388, 1, 43, 44);  slice_scatter_1138 = copy_388 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4653: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1141, 1, 43, 44)
        copy_389: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4653, sigmoid_43);  slice_4653 = sigmoid_43 = None
        slice_4656: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1141, 1, 43, 44);  slice_4656 = None
        slice_scatter_1168: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1141, copy_389, 1, 43, 44);  slice_scatter_1141 = copy_389 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4664: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1144, 1, 43, 44)
        copy_390: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4664, clamp_min_215);  slice_4664 = clamp_min_215 = None
        slice_4667: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1144, 1, 43, 44);  slice_4667 = None
        slice_scatter_1171: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1144, copy_390, 1, 43, 44);  slice_scatter_1144 = copy_390 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4675: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1147, 1, 43, 44)
        copy_391: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4675, exp_87);  slice_4675 = exp_87 = None
        slice_4678: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1147, 1, 43, 44);  slice_4678 = None
        slice_scatter_1174: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1147, copy_391, 1, 43, 44);  slice_scatter_1147 = copy_391 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_4686: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1150, 1, 43, 44)
        copy_392: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4686, clamp_min_219);  slice_4686 = None
        slice_4689: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1150, 1, 43, 44);  slice_4689 = None
        slice_scatter_1177: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1150, copy_392, 1, 43, 44);  slice_scatter_1150 = copy_392 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_4697: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1153, 1, 43, 44)
        copy_393: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4697, add_345);  slice_4697 = None
        slice_4700: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1153, 1, 43, 44);  slice_4700 = None
        slice_scatter_1180: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1153, copy_393, 1, 43, 44);  slice_scatter_1153 = copy_393 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4708: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1156, 1, 43, 44)
        copy_394: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4708, clamp_min_216);  slice_4708 = None
        slice_4711: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1156, 1, 43, 44);  slice_4711 = None
        slice_scatter_1183: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1156, copy_394, 1, 43, 44);  slice_scatter_1156 = copy_394 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4719: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1159, 1, 43, 44)
        copy_395: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4719, add_344);  slice_4719 = None
        slice_4722: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1159, 1, 43, 44);  slice_4722 = None
        slice_scatter_1186: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1159, copy_395, 1, 43, 44);  slice_scatter_1159 = copy_395 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_88: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_43)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_220: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_88, 1e-06);  exp_88 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4727: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 44, 45)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4730: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 44, 45)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4733: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 44, 45)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_88: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4727, clamp_min_220);  slice_4727 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_616: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_344, 0.95);  add_344 = None
        mul_617: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4730, 0.05);  slice_4730 = None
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
        clamp_min_221: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_354, 0.0);  add_354 = None
        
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
        mul_626: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_352, slice_4733);  slice_4733 = None
        mul_627: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_626, sub_176);  mul_626 = sub_176 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_628: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_627, 0.02);  mul_627 = None
        add_359: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_43, mul_628);  clamp_max_43 = mul_628 = None
        clamp_min_223: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_359, -8.0);  add_359 = None
        clamp_max_44: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_223, 8.0);  clamp_min_223 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_89: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_44)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_179: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_89)
        mul_629: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_179, add_357);  sub_179 = add_357 = None
        clamp_min_224: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_629, 1e-06);  mul_629 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4739: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1162, 1, 44, 45)
        copy_396: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4739, div_89);  slice_4739 = div_89 = None
        slice_4742: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1162, 1, 44, 45);  slice_4742 = None
        slice_scatter_1189: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1162, copy_396, 1, 44, 45);  slice_scatter_1162 = copy_396 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4750: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1165, 1, 44, 45)
        copy_397: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4750, div_88);  slice_4750 = div_88 = None
        slice_4753: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1165, 1, 44, 45);  slice_4753 = None
        slice_scatter_1192: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1165, copy_397, 1, 44, 45);  slice_scatter_1165 = copy_397 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4761: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1168, 1, 44, 45)
        copy_398: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4761, sigmoid_44);  slice_4761 = sigmoid_44 = None
        slice_4764: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1168, 1, 44, 45);  slice_4764 = None
        slice_scatter_1195: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1168, copy_398, 1, 44, 45);  slice_scatter_1168 = copy_398 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4772: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1171, 1, 44, 45)
        copy_399: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4772, clamp_min_220);  slice_4772 = clamp_min_220 = None
        slice_4775: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1171, 1, 44, 45);  slice_4775 = None
        slice_scatter_1198: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1171, copy_399, 1, 44, 45);  slice_scatter_1171 = copy_399 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4783: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1174, 1, 44, 45)
        copy_400: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4783, exp_89);  slice_4783 = exp_89 = None
        slice_4786: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1174, 1, 44, 45);  slice_4786 = None
        slice_scatter_1201: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1174, copy_400, 1, 44, 45);  slice_scatter_1174 = copy_400 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_4794: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1177, 1, 44, 45)
        copy_401: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4794, clamp_min_224);  slice_4794 = None
        slice_4797: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1177, 1, 44, 45);  slice_4797 = None
        slice_scatter_1204: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1177, copy_401, 1, 44, 45);  slice_scatter_1177 = copy_401 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_4805: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1180, 1, 44, 45)
        copy_402: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4805, add_353);  slice_4805 = None
        slice_4808: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1180, 1, 44, 45);  slice_4808 = None
        slice_scatter_1207: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1180, copy_402, 1, 44, 45);  slice_scatter_1180 = copy_402 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4816: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1183, 1, 44, 45)
        copy_403: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4816, clamp_min_221);  slice_4816 = None
        slice_4819: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1183, 1, 44, 45);  slice_4819 = None
        slice_scatter_1210: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1183, copy_403, 1, 44, 45);  slice_scatter_1183 = copy_403 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4827: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1186, 1, 44, 45)
        copy_404: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4827, add_352);  slice_4827 = None
        slice_4830: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1186, 1, 44, 45);  slice_4830 = None
        slice_scatter_1213: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1186, copy_404, 1, 44, 45);  slice_scatter_1186 = copy_404 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_90: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_44)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_225: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_90, 1e-06);  exp_90 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4835: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 45, 46)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4838: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 45, 46)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4841: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 45, 46)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_90: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4835, clamp_min_225);  slice_4835 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_630: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_352, 0.95);  add_352 = None
        mul_631: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4838, 0.05);  slice_4838 = None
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
        clamp_min_226: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_362, 0.0);  add_362 = None
        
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
        mul_640: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_360, slice_4841);  slice_4841 = None
        mul_641: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_640, sub_180);  mul_640 = sub_180 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_642: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_641, 0.02);  mul_641 = None
        add_367: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_44, mul_642);  clamp_max_44 = mul_642 = None
        clamp_min_228: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_367, -8.0);  add_367 = None
        clamp_max_45: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_228, 8.0);  clamp_min_228 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_91: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_45)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_183: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_91)
        mul_643: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_183, add_365);  sub_183 = add_365 = None
        clamp_min_229: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_643, 1e-06);  mul_643 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4847: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1189, 1, 45, 46)
        copy_405: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4847, div_91);  slice_4847 = div_91 = None
        slice_4850: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1189, 1, 45, 46);  slice_4850 = None
        slice_scatter_1216: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1189, copy_405, 1, 45, 46);  slice_scatter_1189 = copy_405 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4858: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1192, 1, 45, 46)
        copy_406: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4858, div_90);  slice_4858 = div_90 = None
        slice_4861: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1192, 1, 45, 46);  slice_4861 = None
        slice_scatter_1219: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1192, copy_406, 1, 45, 46);  slice_scatter_1192 = copy_406 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4869: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1195, 1, 45, 46)
        copy_407: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4869, sigmoid_45);  slice_4869 = sigmoid_45 = None
        slice_4872: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1195, 1, 45, 46);  slice_4872 = None
        slice_scatter_1222: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1195, copy_407, 1, 45, 46);  slice_scatter_1195 = copy_407 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4880: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1198, 1, 45, 46)
        copy_408: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4880, clamp_min_225);  slice_4880 = clamp_min_225 = None
        slice_4883: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1198, 1, 45, 46);  slice_4883 = None
        slice_scatter_1225: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1198, copy_408, 1, 45, 46);  slice_scatter_1198 = copy_408 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4891: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1201, 1, 45, 46)
        copy_409: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4891, exp_91);  slice_4891 = exp_91 = None
        slice_4894: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1201, 1, 45, 46);  slice_4894 = None
        slice_scatter_1228: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1201, copy_409, 1, 45, 46);  slice_scatter_1201 = copy_409 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_4902: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1204, 1, 45, 46)
        copy_410: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4902, clamp_min_229);  slice_4902 = None
        slice_4905: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1204, 1, 45, 46);  slice_4905 = None
        slice_scatter_1231: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1204, copy_410, 1, 45, 46);  slice_scatter_1204 = copy_410 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_4913: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1207, 1, 45, 46)
        copy_411: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4913, add_361);  slice_4913 = None
        slice_4916: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1207, 1, 45, 46);  slice_4916 = None
        slice_scatter_1234: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1207, copy_411, 1, 45, 46);  slice_scatter_1207 = copy_411 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_4924: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1210, 1, 45, 46)
        copy_412: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4924, clamp_min_226);  slice_4924 = None
        slice_4927: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1210, 1, 45, 46);  slice_4927 = None
        slice_scatter_1237: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1210, copy_412, 1, 45, 46);  slice_scatter_1210 = copy_412 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_4935: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1213, 1, 45, 46)
        copy_413: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4935, add_360);  slice_4935 = None
        slice_4938: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1213, 1, 45, 46);  slice_4938 = None
        slice_scatter_1240: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1213, copy_413, 1, 45, 46);  slice_scatter_1213 = copy_413 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_92: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_45)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_230: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_92, 1e-06);  exp_92 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_4943: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 46, 47)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_4946: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 46, 47)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_4949: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 46, 47)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_92: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_4943, clamp_min_230);  slice_4943 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_644: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_360, 0.95);  add_360 = None
        mul_645: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_4946, 0.05);  slice_4946 = None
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
        clamp_min_231: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_370, 0.0);  add_370 = None
        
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
        mul_654: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_368, slice_4949);  slice_4949 = None
        mul_655: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_654, sub_184);  mul_654 = sub_184 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_656: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_655, 0.02);  mul_655 = None
        add_375: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_45, mul_656);  clamp_max_45 = mul_656 = None
        clamp_min_233: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_375, -8.0);  add_375 = None
        clamp_max_46: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_233, 8.0);  clamp_min_233 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_93: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_46)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_187: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_93)
        mul_657: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_187, add_373);  sub_187 = add_373 = None
        clamp_min_234: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_657, 1e-06);  mul_657 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_4955: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1216, 1, 46, 47)
        copy_414: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4955, div_93);  slice_4955 = div_93 = None
        slice_4958: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1216, 1, 46, 47);  slice_4958 = None
        slice_scatter_1243: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1216, copy_414, 1, 46, 47);  slice_scatter_1216 = copy_414 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_4966: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1219, 1, 46, 47)
        copy_415: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4966, div_92);  slice_4966 = div_92 = None
        slice_4969: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1219, 1, 46, 47);  slice_4969 = None
        slice_scatter_1246: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1219, copy_415, 1, 46, 47);  slice_scatter_1219 = copy_415 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_4977: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1222, 1, 46, 47)
        copy_416: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4977, sigmoid_46);  slice_4977 = sigmoid_46 = None
        slice_4980: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1222, 1, 46, 47);  slice_4980 = None
        slice_scatter_1249: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1222, copy_416, 1, 46, 47);  slice_scatter_1222 = copy_416 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_4988: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1225, 1, 46, 47)
        copy_417: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4988, clamp_min_230);  slice_4988 = clamp_min_230 = None
        slice_4991: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1225, 1, 46, 47);  slice_4991 = None
        slice_scatter_1252: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1225, copy_417, 1, 46, 47);  slice_scatter_1225 = copy_417 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_4999: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1228, 1, 46, 47)
        copy_418: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_4999, exp_93);  slice_4999 = exp_93 = None
        slice_5002: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1228, 1, 46, 47);  slice_5002 = None
        slice_scatter_1255: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1228, copy_418, 1, 46, 47);  slice_scatter_1228 = copy_418 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5010: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1231, 1, 46, 47)
        copy_419: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5010, clamp_min_234);  slice_5010 = None
        slice_5013: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1231, 1, 46, 47);  slice_5013 = None
        slice_scatter_1258: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1231, copy_419, 1, 46, 47);  slice_scatter_1231 = copy_419 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5021: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1234, 1, 46, 47)
        copy_420: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5021, add_369);  slice_5021 = None
        slice_5024: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1234, 1, 46, 47);  slice_5024 = None
        slice_scatter_1261: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1234, copy_420, 1, 46, 47);  slice_scatter_1234 = copy_420 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_5032: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1237, 1, 46, 47)
        copy_421: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5032, clamp_min_231);  slice_5032 = None
        slice_5035: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1237, 1, 46, 47);  slice_5035 = None
        slice_scatter_1264: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1237, copy_421, 1, 46, 47);  slice_scatter_1237 = copy_421 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_5043: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1240, 1, 46, 47)
        copy_422: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5043, add_368);  slice_5043 = None
        slice_5046: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1240, 1, 46, 47);  slice_5046 = None
        slice_scatter_1267: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1240, copy_422, 1, 46, 47);  slice_scatter_1240 = copy_422 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_94: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_46)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_235: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_94, 1e-06);  exp_94 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_5051: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 47, 48)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5054: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 47, 48)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_5057: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 47, 48)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_94: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_5051, clamp_min_235);  slice_5051 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_658: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_368, 0.95);  add_368 = None
        mul_659: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5054, 0.05);  slice_5054 = None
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
        clamp_min_236: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_378, 0.0);  add_378 = None
        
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
        mul_668: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_376, slice_5057);  slice_5057 = None
        mul_669: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_668, sub_188);  mul_668 = sub_188 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_670: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_669, 0.02);  mul_669 = None
        add_383: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_46, mul_670);  clamp_max_46 = mul_670 = None
        clamp_min_238: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_383, -8.0);  add_383 = None
        clamp_max_47: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_238, 8.0);  clamp_min_238 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_95: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_47)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_191: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_95)
        mul_671: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_191, add_381);  sub_191 = add_381 = None
        clamp_min_239: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_671, 1e-06);  mul_671 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_5063: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1243, 1, 47, 48)
        copy_423: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5063, div_95);  slice_5063 = div_95 = None
        slice_5066: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1243, 1, 47, 48);  slice_5066 = None
        slice_scatter_1270: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1243, copy_423, 1, 47, 48);  slice_scatter_1243 = copy_423 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_5074: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1246, 1, 47, 48)
        copy_424: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5074, div_94);  slice_5074 = div_94 = None
        slice_5077: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1246, 1, 47, 48);  slice_5077 = None
        slice_scatter_1273: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1246, copy_424, 1, 47, 48);  slice_scatter_1246 = copy_424 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5085: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1249, 1, 47, 48)
        copy_425: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5085, sigmoid_47);  slice_5085 = sigmoid_47 = None
        slice_5088: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1249, 1, 47, 48);  slice_5088 = None
        slice_scatter_1276: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1249, copy_425, 1, 47, 48);  slice_scatter_1249 = copy_425 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5096: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1252, 1, 47, 48)
        copy_426: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5096, clamp_min_235);  slice_5096 = clamp_min_235 = None
        slice_5099: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1252, 1, 47, 48);  slice_5099 = None
        slice_scatter_1279: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1252, copy_426, 1, 47, 48);  slice_scatter_1252 = copy_426 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5107: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1255, 1, 47, 48)
        copy_427: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5107, exp_95);  slice_5107 = exp_95 = None
        slice_5110: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1255, 1, 47, 48);  slice_5110 = None
        slice_scatter_1282: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1255, copy_427, 1, 47, 48);  slice_scatter_1255 = copy_427 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5118: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1258, 1, 47, 48)
        copy_428: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5118, clamp_min_239);  slice_5118 = None
        slice_5121: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1258, 1, 47, 48);  slice_5121 = None
        slice_scatter_1285: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1258, copy_428, 1, 47, 48);  slice_scatter_1258 = copy_428 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5129: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1261, 1, 47, 48)
        copy_429: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5129, add_377);  slice_5129 = None
        slice_5132: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1261, 1, 47, 48);  slice_5132 = None
        slice_scatter_1288: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1261, copy_429, 1, 47, 48);  slice_scatter_1261 = copy_429 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_5140: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1264, 1, 47, 48)
        copy_430: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5140, clamp_min_236);  slice_5140 = None
        slice_5143: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1264, 1, 47, 48);  slice_5143 = None
        slice_scatter_1291: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1264, copy_430, 1, 47, 48);  slice_scatter_1264 = copy_430 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_5151: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1267, 1, 47, 48)
        copy_431: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5151, add_376);  slice_5151 = None
        slice_5154: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1267, 1, 47, 48);  slice_5154 = None
        slice_scatter_1294: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1267, copy_431, 1, 47, 48);  slice_scatter_1267 = copy_431 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_96: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_47)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_240: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_96, 1e-06);  exp_96 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_5159: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 48, 49)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5162: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 48, 49)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_5165: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 48, 49)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_96: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_5159, clamp_min_240);  slice_5159 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_672: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_376, 0.95);  add_376 = None
        mul_673: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5162, 0.05);  slice_5162 = None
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
        clamp_min_241: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_386, 0.0);  add_386 = None
        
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
        mul_682: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_384, slice_5165);  slice_5165 = None
        mul_683: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_682, sub_192);  mul_682 = sub_192 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_684: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_683, 0.02);  mul_683 = None
        add_391: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_47, mul_684);  clamp_max_47 = mul_684 = None
        clamp_min_243: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_391, -8.0);  add_391 = None
        clamp_max_48: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_243, 8.0);  clamp_min_243 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_97: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_48)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_195: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_97)
        mul_685: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_195, add_389);  sub_195 = add_389 = None
        clamp_min_244: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_685, 1e-06);  mul_685 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_5171: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1270, 1, 48, 49)
        copy_432: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5171, div_97);  slice_5171 = div_97 = None
        slice_5174: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1270, 1, 48, 49);  slice_5174 = None
        slice_scatter_1297: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1270, copy_432, 1, 48, 49);  slice_scatter_1270 = copy_432 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_5182: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1273, 1, 48, 49)
        copy_433: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5182, div_96);  slice_5182 = div_96 = None
        slice_5185: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1273, 1, 48, 49);  slice_5185 = None
        slice_scatter_1300: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1273, copy_433, 1, 48, 49);  slice_scatter_1273 = copy_433 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5193: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1276, 1, 48, 49)
        copy_434: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5193, sigmoid_48);  slice_5193 = sigmoid_48 = None
        slice_5196: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1276, 1, 48, 49);  slice_5196 = None
        slice_scatter_1303: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1276, copy_434, 1, 48, 49);  slice_scatter_1276 = copy_434 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5204: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1279, 1, 48, 49)
        copy_435: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5204, clamp_min_240);  slice_5204 = clamp_min_240 = None
        slice_5207: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1279, 1, 48, 49);  slice_5207 = None
        slice_scatter_1306: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1279, copy_435, 1, 48, 49);  slice_scatter_1279 = copy_435 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5215: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1282, 1, 48, 49)
        copy_436: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5215, exp_97);  slice_5215 = exp_97 = None
        slice_5218: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1282, 1, 48, 49);  slice_5218 = None
        slice_scatter_1309: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1282, copy_436, 1, 48, 49);  slice_scatter_1282 = copy_436 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5226: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1285, 1, 48, 49)
        copy_437: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5226, clamp_min_244);  slice_5226 = None
        slice_5229: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1285, 1, 48, 49);  slice_5229 = None
        slice_scatter_1312: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1285, copy_437, 1, 48, 49);  slice_scatter_1285 = copy_437 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5237: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1288, 1, 48, 49)
        copy_438: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5237, add_385);  slice_5237 = None
        slice_5240: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1288, 1, 48, 49);  slice_5240 = None
        slice_scatter_1315: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1288, copy_438, 1, 48, 49);  slice_scatter_1288 = copy_438 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_5248: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1291, 1, 48, 49)
        copy_439: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5248, clamp_min_241);  slice_5248 = None
        slice_5251: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1291, 1, 48, 49);  slice_5251 = None
        slice_scatter_1318: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1291, copy_439, 1, 48, 49);  slice_scatter_1291 = copy_439 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_5259: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1294, 1, 48, 49)
        copy_440: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5259, add_384);  slice_5259 = None
        slice_5262: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1294, 1, 48, 49);  slice_5262 = None
        slice_scatter_1321: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1294, copy_440, 1, 48, 49);  slice_scatter_1294 = copy_440 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_98: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_48)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_245: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_98, 1e-06);  exp_98 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_5267: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 49, 50)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5270: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 49, 50)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_5273: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 49, 50)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_98: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_5267, clamp_min_245);  slice_5267 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_686: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_384, 0.95);  add_384 = None
        mul_687: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5270, 0.05);  slice_5270 = None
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
        clamp_min_246: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_394, 0.0);  add_394 = None
        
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
        mul_696: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_392, slice_5273);  slice_5273 = None
        mul_697: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_696, sub_196);  mul_696 = sub_196 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_698: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_697, 0.02);  mul_697 = None
        add_399: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_48, mul_698);  clamp_max_48 = mul_698 = None
        clamp_min_248: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_399, -8.0);  add_399 = None
        clamp_max_49: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_248, 8.0);  clamp_min_248 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_99: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_49)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_199: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_99)
        mul_699: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_199, add_397);  sub_199 = add_397 = None
        clamp_min_249: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_699, 1e-06);  mul_699 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_5279: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1297, 1, 49, 50)
        copy_441: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5279, div_99);  slice_5279 = div_99 = None
        slice_5282: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1297, 1, 49, 50);  slice_5282 = None
        slice_scatter_1324: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1297, copy_441, 1, 49, 50);  slice_scatter_1297 = copy_441 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_5290: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1300, 1, 49, 50)
        copy_442: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5290, div_98);  slice_5290 = div_98 = None
        slice_5293: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1300, 1, 49, 50);  slice_5293 = None
        slice_scatter_1327: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1300, copy_442, 1, 49, 50);  slice_scatter_1300 = copy_442 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5301: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1303, 1, 49, 50)
        copy_443: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5301, sigmoid_49);  slice_5301 = sigmoid_49 = None
        slice_5304: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1303, 1, 49, 50);  slice_5304 = None
        slice_scatter_1330: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1303, copy_443, 1, 49, 50);  slice_scatter_1303 = copy_443 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5312: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1306, 1, 49, 50)
        copy_444: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5312, clamp_min_245);  slice_5312 = clamp_min_245 = None
        slice_5315: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1306, 1, 49, 50);  slice_5315 = None
        slice_scatter_1333: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1306, copy_444, 1, 49, 50);  slice_scatter_1306 = copy_444 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5323: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1309, 1, 49, 50)
        copy_445: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5323, exp_99);  slice_5323 = exp_99 = None
        slice_5326: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1309, 1, 49, 50);  slice_5326 = None
        slice_scatter_1336: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1309, copy_445, 1, 49, 50);  slice_scatter_1309 = copy_445 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5334: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1312, 1, 49, 50)
        copy_446: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5334, clamp_min_249);  slice_5334 = None
        slice_5337: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1312, 1, 49, 50);  slice_5337 = None
        slice_scatter_1339: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1312, copy_446, 1, 49, 50);  slice_scatter_1312 = copy_446 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5345: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1315, 1, 49, 50)
        copy_447: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5345, add_393);  slice_5345 = None
        slice_5348: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1315, 1, 49, 50);  slice_5348 = None
        slice_scatter_1342: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1315, copy_447, 1, 49, 50);  slice_scatter_1315 = copy_447 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_5356: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1318, 1, 49, 50)
        copy_448: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5356, clamp_min_246);  slice_5356 = None
        slice_5359: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1318, 1, 49, 50);  slice_5359 = None
        slice_scatter_1345: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1318, copy_448, 1, 49, 50);  slice_scatter_1318 = copy_448 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_5367: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1321, 1, 49, 50)
        copy_449: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5367, add_392);  slice_5367 = None
        slice_5370: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1321, 1, 49, 50);  slice_5370 = None
        slice_scatter_1348: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1321, copy_449, 1, 49, 50);  slice_scatter_1321 = copy_449 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_100: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_49)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_250: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_100, 1e-06);  exp_100 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_5375: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 50, 51)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5378: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 50, 51)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_5381: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 50, 51)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_100: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_5375, clamp_min_250);  slice_5375 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_700: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_392, 0.95);  add_392 = None
        mul_701: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5378, 0.05);  slice_5378 = None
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
        clamp_min_251: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_402, 0.0);  add_402 = None
        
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
        mul_710: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_400, slice_5381);  slice_5381 = None
        mul_711: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_710, sub_200);  mul_710 = sub_200 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_712: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_711, 0.02);  mul_711 = None
        add_407: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_49, mul_712);  clamp_max_49 = mul_712 = None
        clamp_min_253: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_407, -8.0);  add_407 = None
        clamp_max_50: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_253, 8.0);  clamp_min_253 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_101: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_50)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_203: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_101)
        mul_713: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_203, add_405);  sub_203 = add_405 = None
        clamp_min_254: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_713, 1e-06);  mul_713 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_5387: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1324, 1, 50, 51)
        copy_450: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5387, div_101);  slice_5387 = div_101 = None
        slice_5390: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1324, 1, 50, 51);  slice_5390 = None
        slice_scatter_1351: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1324, copy_450, 1, 50, 51);  slice_scatter_1324 = copy_450 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_5398: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1327, 1, 50, 51)
        copy_451: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5398, div_100);  slice_5398 = div_100 = None
        slice_5401: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1327, 1, 50, 51);  slice_5401 = None
        slice_scatter_1354: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1327, copy_451, 1, 50, 51);  slice_scatter_1327 = copy_451 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5409: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1330, 1, 50, 51)
        copy_452: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5409, sigmoid_50);  slice_5409 = sigmoid_50 = None
        slice_5412: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1330, 1, 50, 51);  slice_5412 = None
        slice_scatter_1357: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1330, copy_452, 1, 50, 51);  slice_scatter_1330 = copy_452 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5420: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1333, 1, 50, 51)
        copy_453: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5420, clamp_min_250);  slice_5420 = clamp_min_250 = None
        slice_5423: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1333, 1, 50, 51);  slice_5423 = None
        slice_scatter_1360: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1333, copy_453, 1, 50, 51);  slice_scatter_1333 = copy_453 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5431: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1336, 1, 50, 51)
        copy_454: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5431, exp_101);  slice_5431 = exp_101 = None
        slice_5434: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1336, 1, 50, 51);  slice_5434 = None
        slice_scatter_1363: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1336, copy_454, 1, 50, 51);  slice_scatter_1336 = copy_454 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5442: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1339, 1, 50, 51)
        copy_455: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5442, clamp_min_254);  slice_5442 = None
        slice_5445: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1339, 1, 50, 51);  slice_5445 = None
        slice_scatter_1366: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1339, copy_455, 1, 50, 51);  slice_scatter_1339 = copy_455 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5453: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1342, 1, 50, 51)
        copy_456: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5453, add_401);  slice_5453 = None
        slice_5456: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1342, 1, 50, 51);  slice_5456 = None
        slice_scatter_1369: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1342, copy_456, 1, 50, 51);  slice_scatter_1342 = copy_456 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_5464: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1345, 1, 50, 51)
        copy_457: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5464, clamp_min_251);  slice_5464 = None
        slice_5467: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1345, 1, 50, 51);  slice_5467 = None
        slice_scatter_1372: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1345, copy_457, 1, 50, 51);  slice_scatter_1345 = copy_457 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_5475: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1348, 1, 50, 51)
        copy_458: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5475, add_400);  slice_5475 = None
        slice_5478: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1348, 1, 50, 51);  slice_5478 = None
        slice_scatter_1375: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1348, copy_458, 1, 50, 51);  slice_scatter_1348 = copy_458 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_102: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_50)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_255: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_102, 1e-06);  exp_102 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_5483: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 51, 52)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5486: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 51, 52)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_5489: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 51, 52)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_102: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_5483, clamp_min_255);  slice_5483 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_714: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_400, 0.95);  add_400 = None
        mul_715: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5486, 0.05);  slice_5486 = None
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
        clamp_min_256: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_410, 0.0);  add_410 = None
        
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
        mul_724: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_408, slice_5489);  slice_5489 = None
        mul_725: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_724, sub_204);  mul_724 = sub_204 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_726: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_725, 0.02);  mul_725 = None
        add_415: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_50, mul_726);  clamp_max_50 = mul_726 = None
        clamp_min_258: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_415, -8.0);  add_415 = None
        clamp_max_51: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_258, 8.0);  clamp_min_258 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_103: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_51)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_207: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_103)
        mul_727: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_207, add_413);  sub_207 = add_413 = None
        clamp_min_259: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_727, 1e-06);  mul_727 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_5495: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1351, 1, 51, 52)
        copy_459: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5495, div_103);  slice_5495 = div_103 = None
        slice_5498: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1351, 1, 51, 52);  slice_5498 = None
        slice_scatter_1378: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1351, copy_459, 1, 51, 52);  slice_scatter_1351 = copy_459 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_5506: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1354, 1, 51, 52)
        copy_460: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5506, div_102);  slice_5506 = div_102 = None
        slice_5509: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1354, 1, 51, 52);  slice_5509 = None
        slice_scatter_1381: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1354, copy_460, 1, 51, 52);  slice_scatter_1354 = copy_460 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5517: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1357, 1, 51, 52)
        copy_461: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5517, sigmoid_51);  slice_5517 = sigmoid_51 = None
        slice_5520: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1357, 1, 51, 52);  slice_5520 = None
        slice_scatter_1384: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1357, copy_461, 1, 51, 52);  slice_scatter_1357 = copy_461 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5528: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1360, 1, 51, 52)
        copy_462: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5528, clamp_min_255);  slice_5528 = clamp_min_255 = None
        slice_5531: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1360, 1, 51, 52);  slice_5531 = None
        slice_scatter_1387: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1360, copy_462, 1, 51, 52);  slice_scatter_1360 = copy_462 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5539: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1363, 1, 51, 52)
        copy_463: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5539, exp_103);  slice_5539 = exp_103 = None
        slice_5542: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1363, 1, 51, 52);  slice_5542 = None
        slice_scatter_1390: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1363, copy_463, 1, 51, 52);  slice_scatter_1363 = copy_463 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5550: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1366, 1, 51, 52)
        copy_464: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5550, clamp_min_259);  slice_5550 = None
        slice_5553: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1366, 1, 51, 52);  slice_5553 = None
        slice_scatter_1393: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1366, copy_464, 1, 51, 52);  slice_scatter_1366 = copy_464 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5561: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1369, 1, 51, 52)
        copy_465: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5561, add_409);  slice_5561 = None
        slice_5564: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1369, 1, 51, 52);  slice_5564 = None
        slice_scatter_1396: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1369, copy_465, 1, 51, 52);  slice_scatter_1369 = copy_465 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_5572: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1372, 1, 51, 52)
        copy_466: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5572, clamp_min_256);  slice_5572 = None
        slice_5575: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1372, 1, 51, 52);  slice_5575 = None
        slice_scatter_1399: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1372, copy_466, 1, 51, 52);  slice_scatter_1372 = copy_466 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_5583: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1375, 1, 51, 52)
        copy_467: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5583, add_408);  slice_5583 = None
        slice_5586: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1375, 1, 51, 52);  slice_5586 = None
        slice_scatter_1402: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1375, copy_467, 1, 51, 52);  slice_scatter_1375 = copy_467 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_104: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_51)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_260: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_104, 1e-06);  exp_104 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_5591: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 52, 53)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5594: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 52, 53)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_5597: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 52, 53)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_104: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_5591, clamp_min_260);  slice_5591 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_728: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_408, 0.95);  add_408 = None
        mul_729: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5594, 0.05);  slice_5594 = None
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
        clamp_min_261: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_418, 0.0);  add_418 = None
        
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
        mul_738: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_416, slice_5597);  slice_5597 = None
        mul_739: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_738, sub_208);  mul_738 = sub_208 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_740: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_739, 0.02);  mul_739 = None
        add_423: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_51, mul_740);  clamp_max_51 = mul_740 = None
        clamp_min_263: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_423, -8.0);  add_423 = None
        clamp_max_52: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_263, 8.0);  clamp_min_263 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_105: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_52)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_211: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_105)
        mul_741: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_211, add_421);  sub_211 = add_421 = None
        clamp_min_264: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_741, 1e-06);  mul_741 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_5603: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1378, 1, 52, 53)
        copy_468: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5603, div_105);  slice_5603 = div_105 = None
        slice_5606: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1378, 1, 52, 53);  slice_5606 = None
        slice_scatter_1405: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1378, copy_468, 1, 52, 53);  slice_scatter_1378 = copy_468 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_5614: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1381, 1, 52, 53)
        copy_469: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5614, div_104);  slice_5614 = div_104 = None
        slice_5617: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1381, 1, 52, 53);  slice_5617 = None
        slice_scatter_1408: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1381, copy_469, 1, 52, 53);  slice_scatter_1381 = copy_469 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5625: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1384, 1, 52, 53)
        copy_470: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5625, sigmoid_52);  slice_5625 = sigmoid_52 = None
        slice_5628: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1384, 1, 52, 53);  slice_5628 = None
        slice_scatter_1411: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1384, copy_470, 1, 52, 53);  slice_scatter_1384 = copy_470 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5636: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1387, 1, 52, 53)
        copy_471: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5636, clamp_min_260);  slice_5636 = clamp_min_260 = None
        slice_5639: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1387, 1, 52, 53);  slice_5639 = None
        slice_scatter_1414: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1387, copy_471, 1, 52, 53);  slice_scatter_1387 = copy_471 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5647: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1390, 1, 52, 53)
        copy_472: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5647, exp_105);  slice_5647 = exp_105 = None
        slice_5650: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1390, 1, 52, 53);  slice_5650 = None
        slice_scatter_1417: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1390, copy_472, 1, 52, 53);  slice_scatter_1390 = copy_472 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5658: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1393, 1, 52, 53)
        copy_473: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5658, clamp_min_264);  slice_5658 = None
        slice_5661: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1393, 1, 52, 53);  slice_5661 = None
        slice_scatter_1420: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1393, copy_473, 1, 52, 53);  slice_scatter_1393 = copy_473 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5669: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1396, 1, 52, 53)
        copy_474: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5669, add_417);  slice_5669 = None
        slice_5672: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1396, 1, 52, 53);  slice_5672 = None
        slice_scatter_1423: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1396, copy_474, 1, 52, 53);  slice_scatter_1396 = copy_474 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_5680: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1399, 1, 52, 53)
        copy_475: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5680, clamp_min_261);  slice_5680 = None
        slice_5683: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1399, 1, 52, 53);  slice_5683 = None
        slice_scatter_1426: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1399, copy_475, 1, 52, 53);  slice_scatter_1399 = copy_475 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_5691: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1402, 1, 52, 53)
        copy_476: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5691, add_416);  slice_5691 = None
        slice_5694: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1402, 1, 52, 53);  slice_5694 = None
        slice_scatter_1429: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1402, copy_476, 1, 52, 53);  slice_scatter_1402 = copy_476 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_106: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_52)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_265: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_106, 1e-06);  exp_106 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_5699: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 53, 54)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5702: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 53, 54)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_5705: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 53, 54)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_106: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_5699, clamp_min_265);  slice_5699 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_742: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_416, 0.95);  add_416 = None
        mul_743: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5702, 0.05);  slice_5702 = None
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
        clamp_min_266: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_426, 0.0);  add_426 = None
        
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
        mul_752: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_424, slice_5705);  slice_5705 = None
        mul_753: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_752, sub_212);  mul_752 = sub_212 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_754: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_753, 0.02);  mul_753 = None
        add_431: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_52, mul_754);  clamp_max_52 = mul_754 = None
        clamp_min_268: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_431, -8.0);  add_431 = None
        clamp_max_53: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_268, 8.0);  clamp_min_268 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_107: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_53)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_215: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_107)
        mul_755: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_215, add_429);  sub_215 = add_429 = None
        clamp_min_269: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_755, 1e-06);  mul_755 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_5711: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1405, 1, 53, 54)
        copy_477: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5711, div_107);  slice_5711 = div_107 = None
        slice_5714: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1405, 1, 53, 54);  slice_5714 = None
        slice_scatter_1432: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1405, copy_477, 1, 53, 54);  slice_scatter_1405 = copy_477 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_5722: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1408, 1, 53, 54)
        copy_478: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5722, div_106);  slice_5722 = div_106 = None
        slice_5725: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1408, 1, 53, 54);  slice_5725 = None
        slice_scatter_1435: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1408, copy_478, 1, 53, 54);  slice_scatter_1408 = copy_478 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5733: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1411, 1, 53, 54)
        copy_479: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5733, sigmoid_53);  slice_5733 = sigmoid_53 = None
        slice_5736: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1411, 1, 53, 54);  slice_5736 = None
        slice_scatter_1438: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1411, copy_479, 1, 53, 54);  slice_scatter_1411 = copy_479 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5744: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1414, 1, 53, 54)
        copy_480: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5744, clamp_min_265);  slice_5744 = clamp_min_265 = None
        slice_5747: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1414, 1, 53, 54);  slice_5747 = None
        slice_scatter_1441: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1414, copy_480, 1, 53, 54);  slice_scatter_1414 = copy_480 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5755: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1417, 1, 53, 54)
        copy_481: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5755, exp_107);  slice_5755 = exp_107 = None
        slice_5758: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1417, 1, 53, 54);  slice_5758 = None
        slice_scatter_1444: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1417, copy_481, 1, 53, 54);  slice_scatter_1417 = copy_481 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5766: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1420, 1, 53, 54)
        copy_482: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5766, clamp_min_269);  slice_5766 = None
        slice_5769: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1420, 1, 53, 54);  slice_5769 = None
        slice_scatter_1447: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1420, copy_482, 1, 53, 54);  slice_scatter_1420 = copy_482 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5777: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1423, 1, 53, 54)
        copy_483: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5777, add_425);  slice_5777 = None
        slice_5780: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1423, 1, 53, 54);  slice_5780 = None
        slice_scatter_1450: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1423, copy_483, 1, 53, 54);  slice_scatter_1423 = copy_483 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_5788: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1426, 1, 53, 54)
        copy_484: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5788, clamp_min_266);  slice_5788 = None
        slice_5791: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1426, 1, 53, 54);  slice_5791 = None
        slice_scatter_1453: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1426, copy_484, 1, 53, 54);  slice_scatter_1426 = copy_484 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_5799: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1429, 1, 53, 54)
        copy_485: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5799, add_424);  slice_5799 = None
        slice_5802: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1429, 1, 53, 54);  slice_5802 = None
        slice_scatter_1456: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1429, copy_485, 1, 53, 54);  slice_scatter_1429 = copy_485 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_108: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_53)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_270: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_108, 1e-06);  exp_108 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_5807: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 54, 55)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5810: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 54, 55)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_5813: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 54, 55)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_108: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_5807, clamp_min_270);  slice_5807 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_756: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_424, 0.95);  add_424 = None
        mul_757: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5810, 0.05);  slice_5810 = None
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
        clamp_min_271: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_434, 0.0);  add_434 = None
        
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
        mul_766: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_432, slice_5813);  slice_5813 = None
        mul_767: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_766, sub_216);  mul_766 = sub_216 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_768: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_767, 0.02);  mul_767 = None
        add_439: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_53, mul_768);  clamp_max_53 = mul_768 = None
        clamp_min_273: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_439, -8.0);  add_439 = None
        clamp_max_54: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_273, 8.0);  clamp_min_273 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_109: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_54)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_219: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_109)
        mul_769: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_219, add_437);  sub_219 = add_437 = None
        clamp_min_274: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_769, 1e-06);  mul_769 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_5819: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1432, 1, 54, 55)
        copy_486: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5819, div_109);  slice_5819 = div_109 = None
        slice_5822: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1432, 1, 54, 55);  slice_5822 = None
        slice_scatter_1459: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1432, copy_486, 1, 54, 55);  slice_scatter_1432 = copy_486 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_5830: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1435, 1, 54, 55)
        copy_487: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5830, div_108);  slice_5830 = div_108 = None
        slice_5833: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1435, 1, 54, 55);  slice_5833 = None
        slice_scatter_1462: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1435, copy_487, 1, 54, 55);  slice_scatter_1435 = copy_487 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5841: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1438, 1, 54, 55)
        copy_488: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5841, sigmoid_54);  slice_5841 = sigmoid_54 = None
        slice_5844: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1438, 1, 54, 55);  slice_5844 = None
        slice_scatter_1465: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1438, copy_488, 1, 54, 55);  slice_scatter_1438 = copy_488 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5852: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1441, 1, 54, 55)
        copy_489: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5852, clamp_min_270);  slice_5852 = clamp_min_270 = None
        slice_5855: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1441, 1, 54, 55);  slice_5855 = None
        slice_scatter_1468: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1441, copy_489, 1, 54, 55);  slice_scatter_1441 = copy_489 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5863: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1444, 1, 54, 55)
        copy_490: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5863, exp_109);  slice_5863 = exp_109 = None
        slice_5866: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1444, 1, 54, 55);  slice_5866 = None
        slice_scatter_1471: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1444, copy_490, 1, 54, 55);  slice_scatter_1444 = copy_490 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5874: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1447, 1, 54, 55)
        copy_491: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5874, clamp_min_274);  slice_5874 = None
        slice_5877: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1447, 1, 54, 55);  slice_5877 = None
        slice_scatter_1474: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1447, copy_491, 1, 54, 55);  slice_scatter_1447 = copy_491 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5885: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1450, 1, 54, 55)
        copy_492: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5885, add_433);  slice_5885 = None
        slice_5888: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1450, 1, 54, 55);  slice_5888 = None
        slice_scatter_1477: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1450, copy_492, 1, 54, 55);  slice_scatter_1450 = copy_492 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_5896: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1453, 1, 54, 55)
        copy_493: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5896, clamp_min_271);  slice_5896 = None
        slice_5899: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1453, 1, 54, 55);  slice_5899 = None
        slice_scatter_1480: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1453, copy_493, 1, 54, 55);  slice_scatter_1453 = copy_493 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_5907: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1456, 1, 54, 55)
        copy_494: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5907, add_432);  slice_5907 = None
        slice_5910: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1456, 1, 54, 55);  slice_5910 = None
        slice_scatter_1483: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1456, copy_494, 1, 54, 55);  slice_scatter_1456 = copy_494 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_110: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_54)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_275: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_110, 1e-06);  exp_110 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_5915: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 55, 56)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_5918: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 55, 56)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_5921: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 55, 56)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_110: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_5915, clamp_min_275);  slice_5915 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_770: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_432, 0.95);  add_432 = None
        mul_771: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_5918, 0.05);  slice_5918 = None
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
        clamp_min_276: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_442, 0.0);  add_442 = None
        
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
        mul_780: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_440, slice_5921);  slice_5921 = None
        mul_781: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_780, sub_220);  mul_780 = sub_220 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_782: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_781, 0.02);  mul_781 = None
        add_447: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_54, mul_782);  clamp_max_54 = mul_782 = None
        clamp_min_278: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_447, -8.0);  add_447 = None
        clamp_max_55: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_278, 8.0);  clamp_min_278 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_111: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_55)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_223: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_111)
        mul_783: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_223, add_445);  sub_223 = add_445 = None
        clamp_min_279: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_783, 1e-06);  mul_783 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_5927: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1459, 1, 55, 56)
        copy_495: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5927, div_111);  slice_5927 = div_111 = None
        slice_5930: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1459, 1, 55, 56);  slice_5930 = None
        slice_scatter_1486: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1459, copy_495, 1, 55, 56);  slice_scatter_1459 = copy_495 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_5938: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1462, 1, 55, 56)
        copy_496: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5938, div_110);  slice_5938 = div_110 = None
        slice_5941: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1462, 1, 55, 56);  slice_5941 = None
        slice_scatter_1489: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1462, copy_496, 1, 55, 56);  slice_scatter_1462 = copy_496 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_5949: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1465, 1, 55, 56)
        copy_497: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5949, sigmoid_55);  slice_5949 = sigmoid_55 = None
        slice_5952: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1465, 1, 55, 56);  slice_5952 = None
        slice_scatter_1492: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1465, copy_497, 1, 55, 56);  slice_scatter_1465 = copy_497 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_5960: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1468, 1, 55, 56)
        copy_498: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5960, clamp_min_275);  slice_5960 = clamp_min_275 = None
        slice_5963: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1468, 1, 55, 56);  slice_5963 = None
        slice_scatter_1495: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1468, copy_498, 1, 55, 56);  slice_scatter_1468 = copy_498 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_5971: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1471, 1, 55, 56)
        copy_499: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5971, exp_111);  slice_5971 = exp_111 = None
        slice_5974: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1471, 1, 55, 56);  slice_5974 = None
        slice_scatter_1498: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1471, copy_499, 1, 55, 56);  slice_scatter_1471 = copy_499 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_5982: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1474, 1, 55, 56)
        copy_500: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5982, clamp_min_279);  slice_5982 = None
        slice_5985: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1474, 1, 55, 56);  slice_5985 = None
        slice_scatter_1501: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1474, copy_500, 1, 55, 56);  slice_scatter_1474 = copy_500 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_5993: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1477, 1, 55, 56)
        copy_501: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_5993, add_441);  slice_5993 = None
        slice_5996: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1477, 1, 55, 56);  slice_5996 = None
        slice_scatter_1504: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1477, copy_501, 1, 55, 56);  slice_scatter_1477 = copy_501 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6004: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1480, 1, 55, 56)
        copy_502: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6004, clamp_min_276);  slice_6004 = None
        slice_6007: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1480, 1, 55, 56);  slice_6007 = None
        slice_scatter_1507: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1480, copy_502, 1, 55, 56);  slice_scatter_1480 = copy_502 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6015: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1483, 1, 55, 56)
        copy_503: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6015, add_440);  slice_6015 = None
        slice_6018: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1483, 1, 55, 56);  slice_6018 = None
        slice_scatter_1510: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1483, copy_503, 1, 55, 56);  slice_scatter_1483 = copy_503 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_112: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_55)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_280: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_112, 1e-06);  exp_112 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_6023: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 56, 57)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_6026: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 56, 57)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_6029: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 56, 57)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_112: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_6023, clamp_min_280);  slice_6023 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_784: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_440, 0.95);  add_440 = None
        mul_785: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_6026, 0.05);  slice_6026 = None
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
        clamp_min_281: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_450, 0.0);  add_450 = None
        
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
        mul_794: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_448, slice_6029);  slice_6029 = None
        mul_795: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_794, sub_224);  mul_794 = sub_224 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_796: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_795, 0.02);  mul_795 = None
        add_455: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_55, mul_796);  clamp_max_55 = mul_796 = None
        clamp_min_283: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_455, -8.0);  add_455 = None
        clamp_max_56: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_283, 8.0);  clamp_min_283 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_113: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_56)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_227: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_113)
        mul_797: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_227, add_453);  sub_227 = add_453 = None
        clamp_min_284: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_797, 1e-06);  mul_797 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_6035: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1486, 1, 56, 57)
        copy_504: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6035, div_113);  slice_6035 = div_113 = None
        slice_6038: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1486, 1, 56, 57);  slice_6038 = None
        slice_scatter_1513: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1486, copy_504, 1, 56, 57);  slice_scatter_1486 = copy_504 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_6046: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1489, 1, 56, 57)
        copy_505: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6046, div_112);  slice_6046 = div_112 = None
        slice_6049: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1489, 1, 56, 57);  slice_6049 = None
        slice_scatter_1516: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1489, copy_505, 1, 56, 57);  slice_scatter_1489 = copy_505 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_6057: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1492, 1, 56, 57)
        copy_506: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6057, sigmoid_56);  slice_6057 = sigmoid_56 = None
        slice_6060: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1492, 1, 56, 57);  slice_6060 = None
        slice_scatter_1519: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1492, copy_506, 1, 56, 57);  slice_scatter_1492 = copy_506 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_6068: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1495, 1, 56, 57)
        copy_507: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6068, clamp_min_280);  slice_6068 = clamp_min_280 = None
        slice_6071: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1495, 1, 56, 57);  slice_6071 = None
        slice_scatter_1522: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1495, copy_507, 1, 56, 57);  slice_scatter_1495 = copy_507 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_6079: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1498, 1, 56, 57)
        copy_508: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6079, exp_113);  slice_6079 = exp_113 = None
        slice_6082: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1498, 1, 56, 57);  slice_6082 = None
        slice_scatter_1525: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1498, copy_508, 1, 56, 57);  slice_scatter_1498 = copy_508 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_6090: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1501, 1, 56, 57)
        copy_509: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6090, clamp_min_284);  slice_6090 = None
        slice_6093: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1501, 1, 56, 57);  slice_6093 = None
        slice_scatter_1528: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1501, copy_509, 1, 56, 57);  slice_scatter_1501 = copy_509 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_6101: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1504, 1, 56, 57)
        copy_510: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6101, add_449);  slice_6101 = None
        slice_6104: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1504, 1, 56, 57);  slice_6104 = None
        slice_scatter_1531: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1504, copy_510, 1, 56, 57);  slice_scatter_1504 = copy_510 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6112: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1507, 1, 56, 57)
        copy_511: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6112, clamp_min_281);  slice_6112 = None
        slice_6115: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1507, 1, 56, 57);  slice_6115 = None
        slice_scatter_1534: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1507, copy_511, 1, 56, 57);  slice_scatter_1507 = copy_511 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6123: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1510, 1, 56, 57)
        copy_512: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6123, add_448);  slice_6123 = None
        slice_6126: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1510, 1, 56, 57);  slice_6126 = None
        slice_scatter_1537: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1510, copy_512, 1, 56, 57);  slice_scatter_1510 = copy_512 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_114: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_56)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_285: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_114, 1e-06);  exp_114 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_6131: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 57, 58)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_6134: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 57, 58)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_6137: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 57, 58)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_114: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_6131, clamp_min_285);  slice_6131 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_798: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_448, 0.95);  add_448 = None
        mul_799: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_6134, 0.05);  slice_6134 = None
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
        clamp_min_286: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_458, 0.0);  add_458 = None
        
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
        mul_808: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_456, slice_6137);  slice_6137 = None
        mul_809: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_808, sub_228);  mul_808 = sub_228 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_810: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_809, 0.02);  mul_809 = None
        add_463: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_56, mul_810);  clamp_max_56 = mul_810 = None
        clamp_min_288: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_463, -8.0);  add_463 = None
        clamp_max_57: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_288, 8.0);  clamp_min_288 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_115: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_57)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_231: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_115)
        mul_811: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_231, add_461);  sub_231 = add_461 = None
        clamp_min_289: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_811, 1e-06);  mul_811 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_6143: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1513, 1, 57, 58)
        copy_513: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6143, div_115);  slice_6143 = div_115 = None
        slice_6146: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1513, 1, 57, 58);  slice_6146 = None
        slice_scatter_1540: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1513, copy_513, 1, 57, 58);  slice_scatter_1513 = copy_513 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_6154: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1516, 1, 57, 58)
        copy_514: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6154, div_114);  slice_6154 = div_114 = None
        slice_6157: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1516, 1, 57, 58);  slice_6157 = None
        slice_scatter_1543: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1516, copy_514, 1, 57, 58);  slice_scatter_1516 = copy_514 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_6165: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1519, 1, 57, 58)
        copy_515: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6165, sigmoid_57);  slice_6165 = sigmoid_57 = None
        slice_6168: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1519, 1, 57, 58);  slice_6168 = None
        slice_scatter_1546: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1519, copy_515, 1, 57, 58);  slice_scatter_1519 = copy_515 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_6176: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1522, 1, 57, 58)
        copy_516: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6176, clamp_min_285);  slice_6176 = clamp_min_285 = None
        slice_6179: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1522, 1, 57, 58);  slice_6179 = None
        slice_scatter_1549: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1522, copy_516, 1, 57, 58);  slice_scatter_1522 = copy_516 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_6187: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1525, 1, 57, 58)
        copy_517: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6187, exp_115);  slice_6187 = exp_115 = None
        slice_6190: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1525, 1, 57, 58);  slice_6190 = None
        slice_scatter_1552: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1525, copy_517, 1, 57, 58);  slice_scatter_1525 = copy_517 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_6198: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1528, 1, 57, 58)
        copy_518: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6198, clamp_min_289);  slice_6198 = None
        slice_6201: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1528, 1, 57, 58);  slice_6201 = None
        slice_scatter_1555: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1528, copy_518, 1, 57, 58);  slice_scatter_1528 = copy_518 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_6209: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1531, 1, 57, 58)
        copy_519: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6209, add_457);  slice_6209 = None
        slice_6212: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1531, 1, 57, 58);  slice_6212 = None
        slice_scatter_1558: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1531, copy_519, 1, 57, 58);  slice_scatter_1531 = copy_519 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6220: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1534, 1, 57, 58)
        copy_520: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6220, clamp_min_286);  slice_6220 = None
        slice_6223: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1534, 1, 57, 58);  slice_6223 = None
        slice_scatter_1561: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1534, copy_520, 1, 57, 58);  slice_scatter_1534 = copy_520 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6231: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1537, 1, 57, 58)
        copy_521: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6231, add_456);  slice_6231 = None
        slice_6234: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1537, 1, 57, 58);  slice_6234 = None
        slice_scatter_1564: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1537, copy_521, 1, 57, 58);  slice_scatter_1537 = copy_521 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_116: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_57)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_290: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_116, 1e-06);  exp_116 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_6239: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 58, 59)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_6242: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 58, 59)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_6245: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 58, 59)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_116: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_6239, clamp_min_290);  slice_6239 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_812: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_456, 0.95);  add_456 = None
        mul_813: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_6242, 0.05);  slice_6242 = None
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
        clamp_min_291: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_466, 0.0);  add_466 = None
        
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
        mul_822: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_464, slice_6245);  slice_6245 = None
        mul_823: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_822, sub_232);  mul_822 = sub_232 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_824: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_823, 0.02);  mul_823 = None
        add_471: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_57, mul_824);  clamp_max_57 = mul_824 = None
        clamp_min_293: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_471, -8.0);  add_471 = None
        clamp_max_58: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_293, 8.0);  clamp_min_293 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_117: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_58)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_235: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_117)
        mul_825: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_235, add_469);  sub_235 = add_469 = None
        clamp_min_294: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_825, 1e-06);  mul_825 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_6251: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1540, 1, 58, 59)
        copy_522: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6251, div_117);  slice_6251 = div_117 = None
        slice_6254: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1540, 1, 58, 59);  slice_6254 = None
        slice_scatter_1567: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1540, copy_522, 1, 58, 59);  slice_scatter_1540 = copy_522 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_6262: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1543, 1, 58, 59)
        copy_523: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6262, div_116);  slice_6262 = div_116 = None
        slice_6265: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1543, 1, 58, 59);  slice_6265 = None
        slice_scatter_1570: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1543, copy_523, 1, 58, 59);  slice_scatter_1543 = copy_523 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_6273: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1546, 1, 58, 59)
        copy_524: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6273, sigmoid_58);  slice_6273 = sigmoid_58 = None
        slice_6276: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1546, 1, 58, 59);  slice_6276 = None
        slice_scatter_1573: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1546, copy_524, 1, 58, 59);  slice_scatter_1546 = copy_524 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_6284: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1549, 1, 58, 59)
        copy_525: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6284, clamp_min_290);  slice_6284 = clamp_min_290 = None
        slice_6287: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1549, 1, 58, 59);  slice_6287 = None
        slice_scatter_1576: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1549, copy_525, 1, 58, 59);  slice_scatter_1549 = copy_525 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_6295: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1552, 1, 58, 59)
        copy_526: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6295, exp_117);  slice_6295 = exp_117 = None
        slice_6298: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1552, 1, 58, 59);  slice_6298 = None
        slice_scatter_1579: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1552, copy_526, 1, 58, 59);  slice_scatter_1552 = copy_526 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_6306: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1555, 1, 58, 59)
        copy_527: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6306, clamp_min_294);  slice_6306 = None
        slice_6309: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1555, 1, 58, 59);  slice_6309 = None
        slice_scatter_1582: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1555, copy_527, 1, 58, 59);  slice_scatter_1555 = copy_527 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_6317: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1558, 1, 58, 59)
        copy_528: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6317, add_465);  slice_6317 = None
        slice_6320: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1558, 1, 58, 59);  slice_6320 = None
        slice_scatter_1585: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1558, copy_528, 1, 58, 59);  slice_scatter_1558 = copy_528 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6328: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1561, 1, 58, 59)
        copy_529: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6328, clamp_min_291);  slice_6328 = None
        slice_6331: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1561, 1, 58, 59);  slice_6331 = None
        slice_scatter_1588: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1561, copy_529, 1, 58, 59);  slice_scatter_1561 = copy_529 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6339: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1564, 1, 58, 59)
        copy_530: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6339, add_464);  slice_6339 = None
        slice_6342: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1564, 1, 58, 59);  slice_6342 = None
        slice_scatter_1591: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1564, copy_530, 1, 58, 59);  slice_scatter_1564 = copy_530 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_118: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_58)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_295: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_118, 1e-06);  exp_118 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_6347: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 59, 60)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_6350: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 59, 60)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_6353: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 59, 60)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_118: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_6347, clamp_min_295);  slice_6347 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_826: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_464, 0.95);  add_464 = None
        mul_827: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_6350, 0.05);  slice_6350 = None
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
        clamp_min_296: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_474, 0.0);  add_474 = None
        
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
        mul_836: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_472, slice_6353);  slice_6353 = None
        mul_837: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_836, sub_236);  mul_836 = sub_236 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_838: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_837, 0.02);  mul_837 = None
        add_479: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_58, mul_838);  clamp_max_58 = mul_838 = None
        clamp_min_298: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_479, -8.0);  add_479 = None
        clamp_max_59: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_298, 8.0);  clamp_min_298 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_119: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_59)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_239: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_119)
        mul_839: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_239, add_477);  sub_239 = add_477 = None
        clamp_min_299: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_839, 1e-06);  mul_839 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_6359: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1567, 1, 59, 60)
        copy_531: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6359, div_119);  slice_6359 = div_119 = None
        slice_6362: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1567, 1, 59, 60);  slice_6362 = None
        slice_scatter_1594: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1567, copy_531, 1, 59, 60);  slice_scatter_1567 = copy_531 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_6370: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1570, 1, 59, 60)
        copy_532: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6370, div_118);  slice_6370 = div_118 = None
        slice_6373: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1570, 1, 59, 60);  slice_6373 = None
        slice_scatter_1597: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1570, copy_532, 1, 59, 60);  slice_scatter_1570 = copy_532 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_6381: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1573, 1, 59, 60)
        copy_533: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6381, sigmoid_59);  slice_6381 = sigmoid_59 = None
        slice_6384: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1573, 1, 59, 60);  slice_6384 = None
        slice_scatter_1600: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1573, copy_533, 1, 59, 60);  slice_scatter_1573 = copy_533 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_6392: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1576, 1, 59, 60)
        copy_534: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6392, clamp_min_295);  slice_6392 = clamp_min_295 = None
        slice_6395: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1576, 1, 59, 60);  slice_6395 = None
        slice_scatter_1603: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1576, copy_534, 1, 59, 60);  slice_scatter_1576 = copy_534 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_6403: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1579, 1, 59, 60)
        copy_535: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6403, exp_119);  slice_6403 = exp_119 = None
        slice_6406: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1579, 1, 59, 60);  slice_6406 = None
        slice_scatter_1606: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1579, copy_535, 1, 59, 60);  slice_scatter_1579 = copy_535 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_6414: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1582, 1, 59, 60)
        copy_536: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6414, clamp_min_299);  slice_6414 = None
        slice_6417: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1582, 1, 59, 60);  slice_6417 = None
        slice_scatter_1609: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1582, copy_536, 1, 59, 60);  slice_scatter_1582 = copy_536 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_6425: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1585, 1, 59, 60)
        copy_537: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6425, add_473);  slice_6425 = None
        slice_6428: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1585, 1, 59, 60);  slice_6428 = None
        slice_scatter_1612: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1585, copy_537, 1, 59, 60);  slice_scatter_1585 = copy_537 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6436: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1588, 1, 59, 60)
        copy_538: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6436, clamp_min_296);  slice_6436 = None
        slice_6439: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1588, 1, 59, 60);  slice_6439 = None
        slice_scatter_1615: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1588, copy_538, 1, 59, 60);  slice_scatter_1588 = copy_538 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6447: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1591, 1, 59, 60)
        copy_539: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6447, add_472);  slice_6447 = None
        slice_6450: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1591, 1, 59, 60);  slice_6450 = None
        slice_scatter_1618: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1591, copy_539, 1, 59, 60);  slice_scatter_1591 = copy_539 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_120: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_59)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_300: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_120, 1e-06);  exp_120 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_6455: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 60, 61)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_6458: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 60, 61)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_6461: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 60, 61)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_120: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_6455, clamp_min_300);  slice_6455 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_840: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_472, 0.95);  add_472 = None
        mul_841: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_6458, 0.05);  slice_6458 = None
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
        clamp_min_301: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_482, 0.0);  add_482 = None
        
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
        mul_850: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_480, slice_6461);  slice_6461 = None
        mul_851: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_850, sub_240);  mul_850 = sub_240 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_852: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_851, 0.02);  mul_851 = None
        add_487: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_59, mul_852);  clamp_max_59 = mul_852 = None
        clamp_min_303: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_487, -8.0);  add_487 = None
        clamp_max_60: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_303, 8.0);  clamp_min_303 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_121: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_60)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_243: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_121)
        mul_853: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_243, add_485);  sub_243 = add_485 = None
        clamp_min_304: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_853, 1e-06);  mul_853 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_6467: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1594, 1, 60, 61)
        copy_540: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6467, div_121);  slice_6467 = div_121 = None
        slice_6470: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1594, 1, 60, 61);  slice_6470 = None
        slice_scatter_1621: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1594, copy_540, 1, 60, 61);  slice_scatter_1594 = copy_540 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_6478: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1597, 1, 60, 61)
        copy_541: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6478, div_120);  slice_6478 = div_120 = None
        slice_6481: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1597, 1, 60, 61);  slice_6481 = None
        slice_scatter_1624: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1597, copy_541, 1, 60, 61);  slice_scatter_1597 = copy_541 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_6489: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1600, 1, 60, 61)
        copy_542: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6489, sigmoid_60);  slice_6489 = sigmoid_60 = None
        slice_6492: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1600, 1, 60, 61);  slice_6492 = None
        slice_scatter_1627: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1600, copy_542, 1, 60, 61);  slice_scatter_1600 = copy_542 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_6500: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1603, 1, 60, 61)
        copy_543: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6500, clamp_min_300);  slice_6500 = clamp_min_300 = None
        slice_6503: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1603, 1, 60, 61);  slice_6503 = None
        slice_scatter_1630: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1603, copy_543, 1, 60, 61);  slice_scatter_1603 = copy_543 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_6511: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1606, 1, 60, 61)
        copy_544: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6511, exp_121);  slice_6511 = exp_121 = None
        slice_6514: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1606, 1, 60, 61);  slice_6514 = None
        slice_scatter_1633: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1606, copy_544, 1, 60, 61);  slice_scatter_1606 = copy_544 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_6522: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1609, 1, 60, 61)
        copy_545: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6522, clamp_min_304);  slice_6522 = None
        slice_6525: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1609, 1, 60, 61);  slice_6525 = None
        slice_scatter_1636: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1609, copy_545, 1, 60, 61);  slice_scatter_1609 = copy_545 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_6533: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1612, 1, 60, 61)
        copy_546: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6533, add_481);  slice_6533 = None
        slice_6536: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1612, 1, 60, 61);  slice_6536 = None
        slice_scatter_1639: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1612, copy_546, 1, 60, 61);  slice_scatter_1612 = copy_546 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6544: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1615, 1, 60, 61)
        copy_547: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6544, clamp_min_301);  slice_6544 = None
        slice_6547: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1615, 1, 60, 61);  slice_6547 = None
        slice_scatter_1642: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1615, copy_547, 1, 60, 61);  slice_scatter_1615 = copy_547 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6555: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1618, 1, 60, 61)
        copy_548: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6555, add_480);  slice_6555 = None
        slice_6558: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1618, 1, 60, 61);  slice_6558 = None
        slice_scatter_1645: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1618, copy_548, 1, 60, 61);  slice_scatter_1618 = copy_548 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_122: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_60)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_305: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_122, 1e-06);  exp_122 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_6563: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 61, 62)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_6566: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 61, 62)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_6569: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 61, 62)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_122: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_6563, clamp_min_305);  slice_6563 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_854: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_480, 0.95);  add_480 = None
        mul_855: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_6566, 0.05);  slice_6566 = None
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
        clamp_min_306: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_490, 0.0);  add_490 = None
        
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
        mul_864: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_488, slice_6569);  slice_6569 = None
        mul_865: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_864, sub_244);  mul_864 = sub_244 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_866: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_865, 0.02);  mul_865 = None
        add_495: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_60, mul_866);  clamp_max_60 = mul_866 = None
        clamp_min_308: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_495, -8.0);  add_495 = None
        clamp_max_61: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_308, 8.0);  clamp_min_308 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_123: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_61)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_247: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_123)
        mul_867: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_247, add_493);  sub_247 = add_493 = None
        clamp_min_309: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_867, 1e-06);  mul_867 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_6575: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1621, 1, 61, 62)
        copy_549: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6575, div_123);  slice_6575 = div_123 = None
        slice_6578: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1621, 1, 61, 62);  slice_6578 = None
        slice_scatter_1648: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1621, copy_549, 1, 61, 62);  slice_scatter_1621 = copy_549 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_6586: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1624, 1, 61, 62)
        copy_550: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6586, div_122);  slice_6586 = div_122 = None
        slice_6589: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1624, 1, 61, 62);  slice_6589 = None
        slice_scatter_1651: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1624, copy_550, 1, 61, 62);  slice_scatter_1624 = copy_550 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_6597: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1627, 1, 61, 62)
        copy_551: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6597, sigmoid_61);  slice_6597 = sigmoid_61 = None
        slice_6600: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1627, 1, 61, 62);  slice_6600 = None
        slice_scatter_1654: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1627, copy_551, 1, 61, 62);  slice_scatter_1627 = copy_551 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_6608: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1630, 1, 61, 62)
        copy_552: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6608, clamp_min_305);  slice_6608 = clamp_min_305 = None
        slice_6611: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1630, 1, 61, 62);  slice_6611 = None
        slice_scatter_1657: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1630, copy_552, 1, 61, 62);  slice_scatter_1630 = copy_552 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_6619: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1633, 1, 61, 62)
        copy_553: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6619, exp_123);  slice_6619 = exp_123 = None
        slice_6622: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1633, 1, 61, 62);  slice_6622 = None
        slice_scatter_1660: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1633, copy_553, 1, 61, 62);  slice_scatter_1633 = copy_553 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_6630: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1636, 1, 61, 62)
        copy_554: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6630, clamp_min_309);  slice_6630 = None
        slice_6633: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1636, 1, 61, 62);  slice_6633 = None
        slice_scatter_1663: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1636, copy_554, 1, 61, 62);  slice_scatter_1636 = copy_554 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_6641: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1639, 1, 61, 62)
        copy_555: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6641, add_489);  slice_6641 = None
        slice_6644: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1639, 1, 61, 62);  slice_6644 = None
        slice_scatter_1666: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1639, copy_555, 1, 61, 62);  slice_scatter_1639 = copy_555 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6652: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1642, 1, 61, 62)
        copy_556: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6652, clamp_min_306);  slice_6652 = None
        slice_6655: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1642, 1, 61, 62);  slice_6655 = None
        slice_scatter_1669: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1642, copy_556, 1, 61, 62);  slice_scatter_1642 = copy_556 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6663: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1645, 1, 61, 62)
        copy_557: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6663, add_488);  slice_6663 = None
        slice_6666: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1645, 1, 61, 62);  slice_6666 = None
        slice_scatter_1672: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1645, copy_557, 1, 61, 62);  slice_scatter_1645 = copy_557 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_124: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_61)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_310: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_124, 1e-06);  exp_124 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_6671: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 62, 63)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_6674: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 62, 63)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_6677: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 62, 63)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_124: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_6671, clamp_min_310);  slice_6671 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_868: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_488, 0.95);  add_488 = None
        mul_869: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_6674, 0.05);  slice_6674 = None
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
        clamp_min_311: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_498, 0.0);  add_498 = None
        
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
        mul_878: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_496, slice_6677);  slice_6677 = None
        mul_879: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_878, sub_248);  mul_878 = sub_248 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_880: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_879, 0.02);  mul_879 = None
        add_503: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_61, mul_880);  clamp_max_61 = mul_880 = None
        clamp_min_313: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_503, -8.0);  add_503 = None
        clamp_max_62: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_313, 8.0);  clamp_min_313 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_125: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_62)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_251: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_125)
        mul_881: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_251, add_501);  sub_251 = add_501 = None
        clamp_min_314: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_881, 1e-06);  mul_881 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_6683: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1648, 1, 62, 63)
        copy_558: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6683, div_125);  slice_6683 = div_125 = None
        slice_6686: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1648, 1, 62, 63);  slice_6686 = None
        slice_scatter_1675: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1648, copy_558, 1, 62, 63);  slice_scatter_1648 = copy_558 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_6694: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1651, 1, 62, 63)
        copy_559: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6694, div_124);  slice_6694 = div_124 = None
        slice_6697: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1651, 1, 62, 63);  slice_6697 = None
        slice_scatter_1678: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1651, copy_559, 1, 62, 63);  slice_scatter_1651 = copy_559 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_6705: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1654, 1, 62, 63)
        copy_560: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6705, sigmoid_62);  slice_6705 = sigmoid_62 = None
        slice_6708: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1654, 1, 62, 63);  slice_6708 = None
        slice_scatter_1681: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1654, copy_560, 1, 62, 63);  slice_scatter_1654 = copy_560 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_6716: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1657, 1, 62, 63)
        copy_561: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6716, clamp_min_310);  slice_6716 = clamp_min_310 = None
        slice_6719: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1657, 1, 62, 63);  slice_6719 = None
        slice_scatter_1684: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1657, copy_561, 1, 62, 63);  slice_scatter_1657 = copy_561 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_6727: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1660, 1, 62, 63)
        copy_562: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6727, exp_125);  slice_6727 = exp_125 = None
        slice_6730: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1660, 1, 62, 63);  slice_6730 = None
        slice_scatter_1687: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1660, copy_562, 1, 62, 63);  slice_scatter_1660 = copy_562 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_6738: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1663, 1, 62, 63)
        copy_563: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6738, clamp_min_314);  slice_6738 = None
        slice_6741: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1663, 1, 62, 63);  slice_6741 = None
        slice_scatter_1690: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1663, copy_563, 1, 62, 63);  slice_scatter_1663 = copy_563 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_6749: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1666, 1, 62, 63)
        copy_564: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6749, add_497);  slice_6749 = None
        slice_6752: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1666, 1, 62, 63);  slice_6752 = None
        slice_scatter_1693: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1666, copy_564, 1, 62, 63);  slice_scatter_1666 = copy_564 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6760: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1669, 1, 62, 63)
        copy_565: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6760, clamp_min_311);  slice_6760 = None
        slice_6763: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1669, 1, 62, 63);  slice_6763 = None
        slice_scatter_1696: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1669, copy_565, 1, 62, 63);  slice_scatter_1669 = copy_565 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6771: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1672, 1, 62, 63)
        copy_566: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6771, add_496);  slice_6771 = None
        slice_6774: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1672, 1, 62, 63);  slice_6774 = None
        slice_scatter_1699: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1672, copy_566, 1, 62, 63);  slice_scatter_1672 = copy_566 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:216 in _control_scan_block, code: R_minus = torch.exp(logR)
        exp_126: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_62)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:217 in _control_scan_block, code: R_minus = torch.clamp(R_minus, min=min_var)
        clamp_min_315: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(exp_126, 1e-06);  exp_126 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:219 in _control_scan_block, code: e_t = e_blk[:, t:t+1, :]
        slice_6779: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg0_1, 1, 63, 64);  arg0_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:220 in _control_scan_block, code: phi_t = phi_blk[:, t:t+1, :]
        slice_6782: "bf16[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 63, 64);  arg2_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:221 in _control_scan_block, code: G_t = G_blk[:, t:t+1, :]
        slice_6785: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(arg3_1, 1, 63, 64);  arg3_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:223 in _control_scan_block, code: z2 = e_t / R_minus
        div_126: "f32[2, 1, 1]" = torch.ops.aten.div.Tensor(slice_6779, clamp_min_315);  slice_6779 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:225 in _control_scan_block, code: E = (1.0 - lam_E) * E + lam_E * phi_t
        mul_882: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_496, 0.95);  add_496 = None
        mul_883: "bf16[2, 1, 1]" = torch.ops.aten.mul.Tensor(slice_6782, 0.05);  slice_6782 = None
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
        clamp_min_316: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_506, 0.0);  add_506 = None
        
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
        mul_892: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(add_504, slice_6785);  slice_6785 = None
        mul_893: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_892, sub_252);  mul_892 = sub_252 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:239 in _control_scan_block, code: logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        mul_894: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(mul_893, 0.02);  mul_893 = None
        add_511: "f32[2, 1, 1]" = torch.ops.aten.add.Tensor(clamp_max_62, mul_894);  clamp_max_62 = mul_894 = None
        clamp_min_318: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(add_511, -8.0);  add_511 = None
        clamp_max_63: "f32[2, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_318, 8.0);  clamp_min_318 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:240 in _control_scan_block, code: R_plus = torch.exp(logR)
        exp_127: "f32[2, 1, 1]" = torch.ops.aten.exp.default(clamp_max_63)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:242 in _control_scan_block, code: P = torch.clamp((1.0 - K) * P_prior, min=min_var)
        sub_255: "f32[2, 1, 1]" = torch.ops.aten.sub.Tensor(1.0, div_127)
        mul_895: "f32[2, 1, 1]" = torch.ops.aten.mul.Tensor(sub_255, add_509);  sub_255 = add_509 = None
        clamp_min_319: "f32[2, 1, 1]" = torch.ops.aten.clamp_min.default(mul_895, 1e-06);  mul_895 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:244 in _control_scan_block, code: K_blk[:, t:t+1, :] = K
        slice_6791: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1675, 1, 63, 64)
        copy_567: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6791, div_127);  slice_6791 = div_127 = None
        slice_6794: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1675, 1, 63, 64);  slice_6794 = None
        slice_scatter_1702: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1675, copy_567, 1, 63, 64);  slice_scatter_1675 = copy_567 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:245 in _control_scan_block, code: z2_blk[:, t:t+1, :] = z2
        slice_6802: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1678, 1, 63, 64)
        copy_568: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6802, div_126);  slice_6802 = div_126 = None
        slice_6805: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1678, 1, 63, 64);  slice_6805 = None
        slice_scatter_1705: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1678, copy_568, 1, 63, 64);  slice_scatter_1678 = copy_568 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:246 in _control_scan_block, code: c_blk[:, t:t+1, :] = c
        slice_6813: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1681, 1, 63, 64)
        copy_569: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6813, sigmoid_63);  slice_6813 = sigmoid_63 = None
        slice_6816: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1681, 1, 63, 64);  slice_6816 = None
        slice_scatter_1708: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1681, copy_569, 1, 63, 64);  slice_scatter_1681 = copy_569 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:247 in _control_scan_block, code: Rm_blk[:, t:t+1, :] = R_minus
        slice_6824: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1684, 1, 63, 64)
        copy_570: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6824, clamp_min_315);  slice_6824 = clamp_min_315 = None
        slice_6827: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1684, 1, 63, 64);  slice_6827 = None
        slice_scatter_1711: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1684, copy_570, 1, 63, 64);  slice_scatter_1684 = copy_570 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:248 in _control_scan_block, code: Rp_blk[:, t:t+1, :] = R_plus
        slice_6835: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1687, 1, 63, 64)
        copy_571: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6835, exp_127);  slice_6835 = exp_127 = None
        slice_6838: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1687, 1, 63, 64);  slice_6838 = None
        slice_scatter_1714: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1687, copy_571, 1, 63, 64);  slice_scatter_1687 = copy_571 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:249 in _control_scan_block, code: P_blk[:, t:t+1, :] = P
        slice_6846: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1690, 1, 63, 64)
        copy_572: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6846, clamp_min_319);  slice_6846 = None
        slice_6849: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1690, 1, 63, 64);  slice_6849 = None
        slice_scatter_1717: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1690, copy_572, 1, 63, 64);  slice_scatter_1690 = copy_572 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:250 in _control_scan_block, code: M_blk[:, t:t+1, :] = M
        slice_6857: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1693, 1, 63, 64)
        copy_573: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6857, add_505);  slice_6857 = None
        slice_6860: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1693, 1, 63, 64);  slice_6860 = None
        slice_scatter_1720: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1693, copy_573, 1, 63, 64);  slice_scatter_1693 = copy_573 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:251 in _control_scan_block, code: V_blk[:, t:t+1, :] = V
        slice_6868: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1696, 1, 63, 64)
        copy_574: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6868, clamp_min_316);  slice_6868 = None
        slice_6871: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1696, 1, 63, 64);  slice_6871 = None
        slice_scatter_1723: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1696, copy_574, 1, 63, 64);  slice_scatter_1696 = copy_574 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:252 in _control_scan_block, code: E_blk[:, t:t+1, :] = E
        slice_6879: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1699, 1, 63, 64)
        copy_575: "f32[2, 1, 1]" = torch.ops.aten.copy.default(slice_6879, add_504);  slice_6879 = None
        slice_6882: "f32[2, 1, 1]" = torch.ops.aten.slice.Tensor(slice_scatter_1699, 1, 63, 64);  slice_6882 = None
        slice_scatter_1726: "f32[2, 64, 1]" = torch.ops.aten.slice_scatter.default(slice_scatter_1699, copy_575, 1, 63, 64);  slice_scatter_1699 = copy_575 = None
        return (slice_scatter_1702, slice_scatter_1705, slice_scatter_1708, slice_scatter_1711, slice_scatter_1714, slice_scatter_1717, slice_scatter_1720, slice_scatter_1723, slice_scatter_1726, clamp_max_63, clamp_min_319, add_505, clamp_min_316, add_504)
        