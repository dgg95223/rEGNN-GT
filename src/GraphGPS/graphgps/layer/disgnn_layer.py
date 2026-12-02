import torch
import torch.nn as nn
import math
from torch_geometric.utils import to_dense_batch
import torch_geometric.graphgym.register as register

# ---------------------------------------------------------
# 1. 官方原版工具与基础层 (严格照搬)
# ---------------------------------------------------------
def he_orthogonal_init(tensor):
    """官方源码使用的初始化"""
    nn.init.orthogonal_(tensor, gain=nn.init.calculate_gain('relu'))

class GaussianSmearing(nn.Module):
    def __init__(self, num_rbf, rbound_upper, rbound_lower=0.0, rbf_trainable=False, **kwargs):
        super(GaussianSmearing, self).__init__()
        self.rbound_lower = rbound_lower
        self.rbound_upper = rbound_upper
        self.num_rbf = num_rbf
        self.rbf_trainable = rbf_trainable

        offset, coeff = self._initial_params()
        if rbf_trainable:
            self.register_parameter("coeff", nn.parameter.Parameter(coeff))
            self.register_parameter("offset", nn.parameter.Parameter(offset))
        else:
            self.register_buffer("coeff", coeff)
            self.register_buffer("offset", offset)

    def _initial_params(self):
        offset = torch.linspace(self.rbound_lower, self.rbound_upper, self.num_rbf)
        coeff = -0.5 / (offset[1] - offset[0])**2
        return offset, coeff

    def forward(self, dist):
        return torch.exp(self.coeff * torch.square(dist - self.offset))

class Dense(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, 
                 activation_fn: torch.nn.Module = None, use_layer_norm = False):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features, bias=bias)
        self.in_features = in_features
        self.reset_parameters()
        if activation_fn is None:
            self._activation = torch.nn.Identity()
        else:
            self._activation = activation_fn
        self.layer_norm = nn.LayerNorm(out_features) if use_layer_norm else nn.Identity()

    def reset_parameters(self):
        if not self.in_features == 1:
            he_orthogonal_init(self.linear.weight)
        if self.linear.bias is not None:
            self.linear.bias.data.fill_(0)

    def forward(self, x: torch.Tensor):
        x = self.linear(x)
        x = self.layer_norm(x)
        x = self._activation(x)
        return x

class Residual(nn.Module):
    def __init__(self, mlp_num: int, hidden_dim: int, activation_fn: torch.nn.Module = None,
                 bias: bool = True, add_end_activation: bool = True, use_layer_norm = False):
        super().__init__()
        end_activation_fn = activation_fn if add_end_activation else None
        self.mlps = nn.Sequential(
            *[Dense(hidden_dim, hidden_dim, bias=bias, activation_fn=activation_fn, use_layer_norm=use_layer_norm)
              for _ in range(mlp_num - 1)],
            Dense(hidden_dim, hidden_dim, bias=bias, activation_fn=end_activation_fn, use_layer_norm=use_layer_norm)
        )
    def forward(self, x: torch.Tensor):
        return self.mlps(x) + x


class TwoEDisInit(nn.Module):
    def __init__(self, z_hidden_dim: int, ef_dim: int, k_tuple_dim: int, activation_fn: nn.Module = nn.SiLU(), **kwargs):
        super().__init__()
        self.z_lins = nn.ModuleList([nn.Sequential(Dense(in_features=z_hidden_dim, out_features=k_tuple_dim, activation_fn=activation_fn)) for _ in range(2)])
        self.ef_lin = Dense(in_features=ef_dim, out_features=k_tuple_dim, bias=False, activation_fn=None)
        self.pattern_embedding = nn.Embedding(num_embeddings=3, embedding_dim=k_tuple_dim, padding_idx=0)
        self.mix_lin = Residual(hidden_dim=k_tuple_dim, activation_fn=activation_fn, mlp_num=2)

    def forward(self, emb1: torch.Tensor, ef: torch.Tensor, **kwargs):
        z0, z1 =  [self.z_lins[i](emb1) for i in range(2)]
        ef0 = self.ef_lin(ef)
        z_mixed = z0[:, None, :, :] * z1[:, :, None, :]
        ef_mixed = ef0
        B = z_mixed.shape[0]
        N = z_mixed.shape[1]
        idx = torch.arange(N)
        tuple_pattern = torch.ones(size=(B, N, N), dtype=torch.int, device=z_mixed.device)
        tuple_pattern[:, idx, idx] = 2
        tuple_pattern = self.pattern_embedding(tuple_pattern)
        
        emb2 = z_mixed * ef_mixed * tuple_pattern
        emb2 = self.mix_lin(emb2)
        return emb2

class TwoEDisLayer(nn.Module):
    def __init__(self, hidden_dim, ef_dim, activation_fn=nn.SiLU(), e_mode='E', use_concat=False, **kwargs):
        super().__init__()
        self.emb_lins = nn.ModuleList([nn.Sequential(Dense(hidden_dim, hidden_dim, activation_fn=activation_fn), Dense(hidden_dim, hidden_dim, activation_fn=activation_fn)) for _ in range(3)])
        self.output_lin = Residual(mlp_num=2, hidden_dim=hidden_dim, activation_fn=activation_fn)
        self.e_mode = e_mode
        self.use_concat = use_concat
        
        if e_mode == 'E':
            if use_concat:
                self.e_lin = nn.Sequential(Dense(ef_dim + hidden_dim, ef_dim + hidden_dim, activation_fn=activation_fn), Dense(ef_dim + hidden_dim, hidden_dim, activation_fn=activation_fn))
            else:
                self.e_tuple_lin = Residual(hidden_dim=hidden_dim, mlp_num=2, activation_fn=activation_fn)
                self.e_lin = Dense(ef_dim, hidden_dim, activation_fn=activation_fn)
        elif e_mode == 'e':
            self.e_lin = Dense(ef_dim, hidden_dim, activation_fn=None, bias=False)
            
        self.merge_lin = nn.Sequential(Dense(2 * hidden_dim, hidden_dim, activation_fn=activation_fn), Residual(mlp_num=2, hidden_dim=hidden_dim, activation_fn=activation_fn))

    def forward(self, kemb: torch.Tensor, ef: torch.Tensor, **kwargs):
        self_message, kemb_0, kemb_1 = [self.emb_lins[i](kemb) for i in range(3)]
        
        if self.e_mode == 'E':
            if self.use_concat:
                e = self.e_lin(torch.cat([ef, kemb], dim=-1))
            else:
                e = self.e_lin(ef) * self.e_tuple_lin(kemb)
        elif self.e_mode == 'e':
            e = self.e_lin(ef)
        
        if self.e_mode == 'E' or self.e_mode == 'e':
            kemb_0 = torch.einsum('baid,bajd->bijd', e, kemb_0)
            kemb_1 = torch.einsum('bajd,biad->bijd', e, kemb_1)
        else: # 对应普通的 2-DisGNN
            kemb_0 = torch.sum(kemb_0, dim=1, keepdim=True).repeat(1, kemb_0.shape[1], 1, 1)
            kemb_1 = torch.sum(kemb_1, dim=2, keepdim=True).repeat(1, 1, kemb_1.shape[2], 1)
        
        kemb = self_message * self.merge_lin(torch.cat([kemb_0, kemb_1], dim=-1))
        kemb_out = self.output_lin(kemb)
        return kemb_out

def twoOrderSumpool(kemb: torch.Tensor):
    N = kemb.shape[1]
    idx = torch.arange(N)
    kemb_diag = kemb[:, idx, idx, :]
    sum_kemb_diag = torch.sum(kemb_diag, 1)
    sum_kemb_offdiag = torch.sum(kemb, (1, 2)) - sum_kemb_diag
    output = torch.cat((sum_kemb_diag, sum_kemb_offdiag), dim=-1)
    return output

def nodeOrderSumpool(kemb: torch.Tensor):
    """
    Node-level Pooling
    将 [B, N, N, D] 的边特征，聚合为 [B, N, 2D] 的节点特征。
    """
    B, N, _, D = kemb.shape
    idx = torch.arange(N, device=kemb.device)
    
    # 1. 提取对角线特征 (节点自身的自环特征)
    # kemb_diag 形状: [B, N, D]
    kemb_diag = kemb[:, idx, idx, :] 
    
    # 2. 提取非对角线特征 (来自邻居边的消息)
    # 对第 2 个维度 (j 维度) 求和，表示节点 i 接收所有 (i, j) 边的信息
    # sum_kemb_row 形状: [B, N, D]
    sum_kemb_row = torch.sum(kemb, dim=2) 
    
    # 减去对角线部分，得到纯粹的非对角线邻居聚合
    kemb_offdiag = sum_kemb_row - kemb_diag 
    
    # 3. 拼接
    # output 形状: [B, N, 2D]
    output = torch.cat((kemb_diag, kemb_offdiag), dim=-1)
    
    return output

class TwoDisGNNConvLayer(nn.Module):
    """
    完全适配 GPS 框架的原版 DisGNN 封装类。
    支持三种变体：
    - e_mode = 'None': 对应基础版 2-DisGNN
    - e_mode = 'e': 对应 2-e-DisGNN
    - e_mode = 'E': 对应满血版 2-E-DisGNN
    """
    def __init__(self, input_dim, output_dim, e_mode='E', act='silu', n_rbf=32, r_cuf=6.0, **kwargs):
        super().__init__()
        
        # 1. 激活函数映射
        activation_fn      = register.act_dict[act]() if isinstance(act, str) else act()
        self.residual      = kwargs.get('residual', True)
        pooling            = kwargs.get('pooling', 'one')
        self.update_tuple  = kwargs.get('update_tuple', False)

        if pooling == 'one':
            self.pooling_fn = nodeOrderSumpool
        elif pooling == 'two':
            self.pooling_fn = twoOrderSumpool

        # 2. Initialize Gaussian RBF
        self.num_rbf = n_rbf
        self.rbf_fn = GaussianSmearing(num_rbf=n_rbf, rbound_upper=r_cuf, rbf_trainable=False)

        # 3. TwoDis_Init: Node -> Tuple
        self.init_layer = TwoEDisInit(
            z_hidden_dim=input_dim,
            ef_dim=n_rbf,
            k_tuple_dim=output_dim,
            activation_fn=activation_fn
        )

        # 4. TwoDis_interaction: Tuple -> Tuple
        self.interaction_layer = TwoEDisLayer(
            hidden_dim=output_dim,
            ef_dim=n_rbf,
            activation_fn=activation_fn,
            e_mode=e_mode,
            use_concat=False
        )

        # 5. TwoOrderOutputBlock: Tuple -> Node
        # 我们借用官方的 Residual 设计将其降维回 node_features 维度。
        self.node_readout = nn.Sequential(
            Residual(mlp_num=2, hidden_dim=2 * output_dim, activation_fn=activation_fn, bias=True),
            Dense(in_features=2 * output_dim, out_features=output_dim, bias=True)
        )

    def forward(self, batch):
        h_sparse, pos_sparse = batch.x, batch.pos

        # 1. sparse -> dense
        h_dense, node_mask = to_dense_batch(h_sparse, batch.batch) # h_dense: [B, N, D]
        pos, _ = to_dense_batch(pos_sparse, batch.batch)        # pos: [B, N, 3]
        B, N, D = h_dense.shape

        # 2. distance projection with RBF
        ev = pos.unsqueeze(2) - pos.unsqueeze(1)         # [B, N, N, 3]
        el = torch.norm(ev, dim=-1, keepdim=True)        # [B, N, N, 1]
        ef = self.rbf_fn(el.reshape(-1, 1)).reshape(B, N, N, -1) # [B, N, N, num_rbf]

        # 3. evolve tuple tensor
        # get tuple tensor
        kemb = self.init_layer(h_dense, ef)

        kemb_ = getattr(batch, 'tuple_feat_dense', None)
        if kemb_ is not None:
            # use residual connection
            kemb = kemb + kemb_ if self.update_tuple else kemb_
        else: # first layer
            kemb = kemb

        # interaction
        kemb = self.interaction_layer(kemb, ef)
        batch.tuple_feat_dense = kemb

        # pooling: node-level or tuple-level
        pool_out = self.pooling_fn(kemb)

        # project feat to node -> [B, N, output_dim]
        h_out_dense = self.node_readout(pool_out)

        # 4. Dense to sparse
        # get sparse h using mask
        h_out = h_out_dense[node_mask]

        if self.residual:
            batch.x = h_sparse + h_out
        else:
            batch.x = h_out

        return batch
    

def mc_stochastic_contraction(e, kemb_0, kemb_1, node_mask, mc_samples=12):
    """
    针对 2-E-DisGNN 的动态无偏蒙特卡洛张量收缩 (MC Stochastic Tensor Contraction)
    
    参数:
        e: [B, N, N, D] 距离/门控特征矩阵
        kemb_0: [B, N, N, D] 出边特征矩阵
        kemb_1:[B, N, N, D] 入边特征矩阵
        node_mask: [B, N] 布尔掩码，True 表示真实原子，False 表示 Padding
        mc_samples: int, 采样的桥梁原子数量 S
        
    返回:
        k0_out, k1_out:[B, N, N, D] 缩并后的二阶交互特征
    """
    B, N, _, D = kemb_0.shape
    
    # 防御机制：如果分子特别小，原子数甚至不到采样数，直接退化为全量精确计算
    if N <= mc_samples:
        k0_out = torch.einsum('baid,bajd->bijd', e, kemb_0)
        k1_out = torch.einsum('bajd,biad->bijd', e, kemb_1)
        return k0_out, k1_out

    # 1. 均匀采样：随机抽取 S 个中间原子作为桥梁
    rand_a_idx = torch.randperm(N, device=kemb_0.device)[:mc_samples]
    
    # 2. 内存友好型切片：[B, N, N, D] -> [B, S, N, D]
    e_sub = e[:, rand_a_idx, :, :]
    kemb_0_sub = kemb_0[:, rand_a_idx, :, :]
    kemb_1_sub = kemb_1[:, rand_a_idx, :, :]
    
    # 3. 极速缩并 (O(N^3) 降维打击为 O(S * N^2))
    k0_out = torch.einsum('bsid,bsjd->bijd', e_sub, kemb_0_sub)
    k1_out = torch.einsum('bsjd,bsid->bijd', e_sub, kemb_1_sub)
    
    # 4. 动态无偏估计 (Unbiased Estimator)
    # 计算分子真实的原子总数 [B]
    valid_total = node_mask.sum(dim=1).float() 
    # 计算抽到的样本中，属于真实原子的数量 [B]
    valid_sampled = node_mask[:, rand_a_idx].sum(dim=1).float()
    
    # 防 NaN 保护：哪怕极小概率下全抽中 Padding，分母也保底为 1
    valid_sampled = torch.clamp(valid_sampled, min=1.0)
    
    # 缩放因子放回期望值[B, 1, 1, 1]
    scale_factor = (valid_total / valid_sampled).view(B, 1, 1, 1)
    
    k0_out = k0_out * scale_factor
    k1_out = k1_out * scale_factor
    
    return k0_out, k1_out