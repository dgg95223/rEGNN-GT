import torch
import torch.nn as nn
from torch_geometric.utils import to_dense_batch
from torch_geometric.nn import global_add_pool, global_mean_pool

import torch_geometric.graphgym.register as register
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.models.gnn import FeatureEncoder
from torch_geometric.graphgym.register import register_network, register_head

# ==============================================================================
# 关键：从你已有的 disgnn_layer.py 中导入所有可复用的模块
# ==============================================================================
from graphgps.layer.disgnn_layer import (
    GaussianSmearing,
    TwoEDisInit,
    TwoEDisLayer,
    nodeOrderSumpool,
    twoOrderSumpool,
    Residual,
    Dense
)

# ==============================================================================
# 1. 注册原版 DisGNN 输出头 (GPS 风格)
# ==============================================================================
@register_head('pure_disgnn_head')
class TwoDisGNNOut(nn.Module):
    """
    严格复刻原版 kDisGNN 的输出头。
    范式：Node Features -> 2-layer Node MLP -> Global Pooling
    """
    def __init__(self, dim_in, dim_out):
        super().__init__()
        act_fn = register.act_dict[cfg.gnn.act]()
        
        # 原版在池化之前，会对每个节点特征做一次 MLP 变换
        self.node_mlp_readout = nn.Sequential(
            Dense(in_features=dim_in, out_features=dim_in, activation_fn=act_fn, bias=True),
            Dense(in_features=dim_in, out_features=dim_out, activation_fn=None, bias=True)
        )
        self.pooling = cfg.model.graph_pooling.lower()

    def forward(self, batch):
        # 1. 对每个节点的最终特征进行变换
        node_predictions = self.node_mlp_readout(batch.x)
        
        # 2. 对变换后的节点特征进行全局池化
        if self.pooling == 'add':
            graph_pred = global_add_pool(node_predictions, batch.batch)
        else: # 默认或指定为 mean
            graph_pred = global_mean_pool(node_predictions, batch.batch)
            
        batch.pred_score = graph_pred
        return batch

# ==============================================================================
# 2. 注册纯 DisGNN 全局网络 (GPS 风格)
# ==============================================================================
@register_network('disgnn')
class PureDisGNNNetwork(torch.nn.Module):
    """
    完全复现原版 DisGNN 数据流的 GPS 网络。
    数据流: Node -> Tuple -> L * (Tuple -> Tuple) -> Tuple -> Node -> Head
    """
    def __init__(self, dim_in, dim_out):
        super().__init__()
        # 1. GPS 官方 Node Feature Encoder
        self.encoder = FeatureEncoder(dim_in)
        dim_in = self.encoder.dim_in
        dim_h = cfg.gnn.dim_inner
        act_fn = register.act_dict[cfg.gnn.act]()
        
        # 从 YAML 配置中读取 DisGNN 特定参数
        e_mode = getattr(cfg.gnn, 'disgnn_e_mode', 'E')
        n_rbf = getattr(cfg.gnn, 'disgnn_n_rbf', 32)
        r_cut = getattr(cfg.gnn, 'disgnn_r_cut', 6.0)
        pooling_mode = getattr(cfg.gnn, 'disgnn_pooling', 'one')

        # 2. 复用 disgnn_layer.py 中的模块实例
        self.rbf_fn = GaussianSmearing(num_rbf=n_rbf, rbound_upper=r_cut)
        self.init_layer = TwoEDisInit(dim_h, n_rbf, dim_h, act_fn)
        
        # 3. 堆叠 Tuple 交互层
        self.interaction_layers = nn.ModuleList()
        for _ in range(cfg.gnn.layers_mp):
            # 直接复用你已经写好的 TwoEDisLayer
            self.interaction_layers.append(
                TwoEDisLayer(dim_h, n_rbf, act_fn, e_mode=e_mode, use_concat=False)
            )

        # 4. 复用 Tuple 到 Node 的池化模块
        self.pooling_fn = nodeOrderSumpool if pooling_mode == 'one' else twoOrderSumpool
        
        # 5. 复用 Tuple 池化后的 Node Readout MLP
        self.node_readout = nn.Sequential(
            Residual(mlp_num=2, hidden_dim=2 * dim_h, activation_fn=act_fn, bias=True),
            Dense(in_features=2 * dim_h, out_features=dim_h, bias=True)
        )

        # 6. 动态加载在 YAML 中指定的 Head
        GNNHead = register.head_dict[cfg.gnn.head]
        self.post_mp = GNNHead(dim_in=dim_h, dim_out=dim_out)

    def forward(self, batch):
        # --- 步骤 A: 编码与稀疏转稠密 ---
        batch = self.encoder(batch)
        h_sparse, pos_sparse = batch.x, batch.pos
        h_dense, node_mask = to_dense_batch(h_sparse, batch.batch)
        pos, _ = to_dense_batch(pos_sparse, batch.batch)
        B, N, D = h_dense.shape

        # --- 步骤 B: 距离计算 (内置防爆装甲，不改变数学逻辑) ---
        ev = pos.unsqueeze(2) - pos.unsqueeze(1)
        sq_dist = torch.sum(ev**2, dim=-1, keepdim=True)
        el = torch.sqrt(torch.clamp(sq_dist, min=1e-6)) # 防梯度爆炸
        ef = self.rbf_fn(el.reshape(-1, 1)).reshape(B, N, N, -1)
        
        # 创建 Padding 掩码，保证 batched 计算与单图计算数学等价
        valid_mask = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1)).unsqueeze(-1)

        # --- 步骤 C: 原版数据流: 初始化 Tuple 张量 ---
        kemb = self.init_layer(h_dense, ef)
        kemb = kemb.masked_fill(~valid_mask, 0.0)

        # --- 步骤 D: 原版数据流: 在 Tuple 空间连续交互 ---
        for layer in self.interaction_layers:
            kemb_out = layer(kemb, ef)
            kemb = kemb + kemb_out # 原版残差连接
            kemb = kemb.masked_fill(~valid_mask, 0.0) # 每次交互后重置 Padding

        # --- 步骤 E: 原版数据流: 从 Tuple 降维回 Node ---
        pool_out = self.pooling_fn(kemb)
        h_out_dense = self.node_readout(pool_out)

        # --- 步骤 F: 恢复为 GPS 框架的稀疏格式 ---
        batch.x = h_out_dense[node_mask]

        # --- 步骤 G: 送入 Head 进行最终预测 ---
        batch = self.post_mp(batch)
        
        return batch