class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[2, 132, 1]", primals_2: "f32[2, 132, 1]", primals_3: "f32[2, 132, 1]", primals_4: "f32[2, 132, 1]", primals_5: "f32[2, 132, 1]", primals_6: "f32[2, 132, 1]", primals_7: "f32[2, 132, 1]", primals_8: "f32[2, 132, 1]", primals_9: "f32[2, 132, 1]", primals_10: "bf16[2, 132, 256]", primals_11: "bf16[2, 132, 256]", primals_12: "f32[2, 132, 256]", primals_13: "f32[2, 132, 1]", primals_14: "bf16[2, 132, 1]", primals_15: "bf16[2, 132, 1]"):
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:654 in torch_dynamo_resume_in__gated_fuse_at_607, code: u_fused = u_hat + K_apply * (u - u_hat)
        sub: "bf16[2, 132, 256]" = torch.ops.aten.sub.Tensor(primals_10, primals_11);  primals_10 = None
        mul: "f32[2, 132, 256]" = torch.ops.aten.mul.Tensor(primals_1, sub)
        add: "f32[2, 132, 256]" = torch.ops.aten.add.Tensor(primals_11, mul);  primals_11 = mul = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:655 in torch_dynamo_resume_in__gated_fuse_at_607, code: s_new = s + u_fused
        add_1: "f32[2, 132, 256]" = torch.ops.aten.add.Tensor(primals_12, add);  primals_12 = add = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:658 in torch_dynamo_resume_in__gated_fuse_at_607, code: "e_mean": e.mean().detach(),
        mean: "f32[]" = torch.ops.aten.mean.default(primals_13);  primals_13 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:659 in torch_dynamo_resume_in__gated_fuse_at_607, code: "e_int_mean": e_int.mean().detach(),
        mean_1: "bf16[]" = torch.ops.aten.mean.default(primals_14);  primals_14 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:660 in torch_dynamo_resume_in__gated_fuse_at_607, code: "phi_mean": phi.mean().detach(),
        mean_2: "bf16[]" = torch.ops.aten.mean.default(primals_15);  primals_15 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:661 in torch_dynamo_resume_in__gated_fuse_at_607, code: "z2_mean": z2_seq.mean().detach(),
        mean_3: "f32[]" = torch.ops.aten.mean.default(primals_2);  primals_2 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:662 in torch_dynamo_resume_in__gated_fuse_at_607, code: "K_mean": K_seq.mean().detach(),
        mean_4: "f32[]" = torch.ops.aten.mean.default(primals_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:663 in torch_dynamo_resume_in__gated_fuse_at_607, code: "c_mean": c_seq.mean().detach(),
        mean_5: "f32[]" = torch.ops.aten.mean.default(primals_3);  primals_3 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:664 in torch_dynamo_resume_in__gated_fuse_at_607, code: "R_minus_mean": Rm_seq.mean().detach(),
        mean_6: "f32[]" = torch.ops.aten.mean.default(primals_4);  primals_4 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:665 in torch_dynamo_resume_in__gated_fuse_at_607, code: "R_plus_mean": Rp_seq.mean().detach(),
        mean_7: "f32[]" = torch.ops.aten.mean.default(primals_5);  primals_5 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:666 in torch_dynamo_resume_in__gated_fuse_at_607, code: "P_mean": P_seq.mean().detach(),
        mean_8: "f32[]" = torch.ops.aten.mean.default(primals_6);  primals_6 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:667 in torch_dynamo_resume_in__gated_fuse_at_607, code: "M_mean": M_seq.mean().detach(),
        mean_9: "f32[]" = torch.ops.aten.mean.default(primals_7);  primals_7 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:668 in torch_dynamo_resume_in__gated_fuse_at_607, code: "V_mean": V_seq.mean().detach(),
        mean_10: "f32[]" = torch.ops.aten.mean.default(primals_8);  primals_8 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:669 in torch_dynamo_resume_in__gated_fuse_at_607, code: "E_mean": E_seq.mean().detach(),
        mean_11: "f32[]" = torch.ops.aten.mean.default(primals_9);  primals_9 = None
        return (add_1, mean, mean_1, mean_2, mean_3, mean_4, mean_5, mean_6, mean_7, mean_8, mean_9, mean_10, mean_11, primals_1, sub)
        