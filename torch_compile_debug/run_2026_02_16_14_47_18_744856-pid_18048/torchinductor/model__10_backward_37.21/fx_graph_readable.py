class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[2, 132, 256]", primals_2: "bf16[2, 132, 256]", tangents_1: "bf16[2, 132, 1]", tangents_2: "bf16[2, 132, 1]"):
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:597 in _gated_fuse, code: phi = (u * u).mean(dim=-1, keepdim=True)              # [B,T,1]
        expand: "bf16[2, 132, 256]" = torch.ops.aten.expand.default(tangents_1, [2, 132, 256]);  tangents_1 = None
        div: "bf16[2, 132, 256]" = torch.ops.aten.div.Scalar(expand, 256);  expand = None
        mul_2: "bf16[2, 132, 256]" = torch.ops.aten.mul.Tensor(div, primals_1);  div = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:597 in _gated_fuse, code: phi = (u * u).mean(dim=-1, keepdim=True)              # [B,T,1]
        add: "bf16[2, 132, 256]" = torch.ops.aten.add.Tensor(mul_2, mul_2);  mul_2 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:522 in _gated_fuse, code: e_int = (eps * eps).mean(dim=-1, keepdim=True)            # [B,T,1]
        expand_1: "bf16[2, 132, 256]" = torch.ops.aten.expand.default(tangents_2, [2, 132, 256]);  tangents_2 = None
        div_1: "bf16[2, 132, 256]" = torch.ops.aten.div.Scalar(expand_1, 256);  expand_1 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:521 in _gated_fuse, code: eps = u - u_hat
        sub: "bf16[2, 132, 256]" = torch.ops.aten.sub.Tensor(primals_1, primals_2);  primals_1 = primals_2 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:522 in _gated_fuse, code: e_int = (eps * eps).mean(dim=-1, keepdim=True)            # [B,T,1]
        mul_4: "bf16[2, 132, 256]" = torch.ops.aten.mul.Tensor(div_1, sub);  div_1 = sub = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:522 in _gated_fuse, code: e_int = (eps * eps).mean(dim=-1, keepdim=True)            # [B,T,1]
        add_1: "bf16[2, 132, 256]" = torch.ops.aten.add.Tensor(mul_4, mul_4);  mul_4 = None
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:521 in _gated_fuse, code: eps = u - u_hat
        neg: "bf16[2, 132, 256]" = torch.ops.aten.neg.default(add_1)
        
         # File: C:\Users\antma\OneDrive\Desktop\research\src\models\precision_transformer_internal.py:521 in _gated_fuse, code: eps = u - u_hat
        add_2: "bf16[2, 132, 256]" = torch.ops.aten.add.Tensor(add, add_1);  add = add_1 = None
        return (add_2, neg)
        