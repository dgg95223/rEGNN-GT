import numpy as np
import torch
import torch.nn as nn
import torch_geometric.graphgym.register as register
import torch_geometric.nn as pygnn
from performer_pytorch import SelfAttention
from torch_geometric.data import Batch
from torch_geometric.nn import Linear as Linear_pyg
from torch_geometric.utils import to_dense_batch, to_dense_adj

from graphgps.layer.bigbird_layer import SingleBigBirdLayer
from graphgps.layer.egnn_layer import EGNNConvLayer, SEGNNConvLayer,\
                                    GatedEGNNConvLayer, crEGNNConvLayer,\
                                    rEGNNConvLayer, SCEGNNConvLayer
from graphgps.layer.gatedgcn_layer import GatedGCNLayer
from graphgps.layer.gine_conv_layer import GINEConvESLapPE
from graphgps.layer.disgnn_layer import TwoDisGNNConvLayer
import torch.nn.functional as F

from addon.utility.gnn_utility import to_line_graph


class GPSLayer(nn.Module):
    """Local MPNN + full graph attention x-former layer.
    """

    def __init__(self, dim_h,
                 local_gnn_type, global_model_type, num_heads, act='relu',
                 pna_degrees=None, equivstable_pe=False, dropout=0.0,
                 attn_dropout=0.0, layer_norm=False, batch_norm=True,
                 bigbird_cfg=None, log_attn_weights=False, **kwargs):
        super().__init__()

        self.dim_h = dim_h
        self.num_heads = num_heads
        self.attn_dropout = attn_dropout
        self.layer_norm = layer_norm
        self.batch_norm = batch_norm
        self.equivstable_pe = equivstable_pe
        self.activation = register.act_dict[act]

        self.log_attn_weights = log_attn_weights
        if log_attn_weights and global_model_type not in ['Transformer',
                                                          'BiasedTransformer',
                                                          'PCTransformer',
                                                          'PCBiasedTransformer',
                                                          'PairBiasedTransformer']:
            raise NotImplementedError(
                f"Logging of attention weights is not supported "
                f"for '{global_model_type}' global attention model."
            )
        
        for k, v in kwargs.items(): setattr(self, k, v)

        # Local message-passing model.
        self.local_gnn_with_edge_attr = True
        if local_gnn_type == 'None':
            self.local_model = None

        # MPNNs without edge attributes support.
        elif local_gnn_type == "GCN":
            self.local_gnn_with_edge_attr = False
            self.local_model = pygnn.GCNConv(dim_h, dim_h)
        elif local_gnn_type == 'GIN':
            self.local_gnn_with_edge_attr = False
            gin_nn = nn.Sequential(Linear_pyg(dim_h, dim_h),
                                   self.activation(),
                                   Linear_pyg(dim_h, dim_h))
            self.local_model = pygnn.GINConv(gin_nn)

        # MPNNs supporting also edge attributes.
        elif local_gnn_type == 'GENConv':
            self.local_model = pygnn.GENConv(dim_h, dim_h)
        elif local_gnn_type == 'GINE':
            gin_nn = nn.Sequential(Linear_pyg(dim_h, dim_h),
                                   self.activation(),
                                   Linear_pyg(dim_h, dim_h))
            if self.equivstable_pe:  # Use specialised GINE layer for EquivStableLapPE.
                self.local_model = GINEConvESLapPE(gin_nn)
            else:
                self.local_model = pygnn.GINEConv(gin_nn)
        elif local_gnn_type == 'GAT':
            self.local_model = pygnn.GATConv(in_channels=dim_h,
                                             out_channels=dim_h // num_heads,
                                             heads=num_heads,
                                             edge_dim=dim_h)
        elif local_gnn_type == 'PNA':
            # Defaults from the paper.
            # aggregators = ['mean', 'min', 'max', 'std']
            # scalers = ['identity', 'amplification', 'attenuation']
            aggregators = ['mean', 'max', 'sum']
            scalers = ['identity']
            deg = torch.from_numpy(np.array(pna_degrees))
            self.local_model = pygnn.PNAConv(dim_h, dim_h,
                                             aggregators=aggregators,
                                             scalers=scalers,
                                             deg=deg,
                                             edge_dim=min(128, dim_h),
                                             towers=1,
                                             pre_layers=1,
                                             post_layers=1,
                                             divide_input=False)
        elif local_gnn_type == 'CustomGatedGCN':
            self.local_model = GatedGCNLayer(dim_h, dim_h,
                                             dropout=dropout,
                                             residual=True,
                                             act=act,
                                             equivstable_pe=equivstable_pe)
        elif local_gnn_type in ['EGNN','SEGNN','GatedEGNN','rEGNN','crEGNN','SCEGNN']:
            # Add support for EGNN
            egnn_cfg           = self.egnn_cfg
            egnn_act           = egnn_cfg.act
            egnn_edge_attr_dim = egnn_cfg.edge_attr_dim
            egnn_attention     = egnn_cfg.attention
            egnn_coords_aggr   = egnn_cfg.coords_aggr
            egnn_tanh          = egnn_cfg.tanh
            egnn_coords_update = egnn_cfg.coords_update
            egnn_se_type       = egnn_cfg.se_type
            egnn_edge_update   = egnn_cfg.edge_update

            if local_gnn_type == 'SEGNN': # Use SE to build evolve message function, SEGNN
                dim_se = egnn_cfg.dim_se
                self.local_model = SEGNNConvLayer(dim_h, dim_h, dim_se,
                                        dropout=dropout,
                                        residual=True,
                                        act=egnn_act,
                                        attention=egnn_attention,
                                        edge_attr_dim=egnn_edge_attr_dim,
                                        normalize=False,
                                        coords_agg=egnn_coords_aggr,
                                        tanh=egnn_tanh,
                                        coords_update=egnn_coords_update,
                                        se_type=egnn_se_type)
            elif ('rEGNN' in local_gnn_type) or ('SCEGNN' in local_gnn_type):
                n_rbf = 128
                r_cut = 10
                if 'rEGNN' in local_gnn_type:
                    if local_gnn_type == 'rEGNN':
                        rEGNNLayer = rEGNNConvLayer
                    else:
                        rEGNNLayer = crEGNNConvLayer
                    self.local_model = rEGNNLayer(dim_h, dim_h, n_rbf=n_rbf, r_cut=r_cut,
                                        dropout=dropout,
                                        residual=True,
                                        act=egnn_act,
                                        attention=egnn_attention,
                                        edge_attr_dim=egnn_edge_attr_dim,
                                        normalize=False,
                                        coords_agg=egnn_coords_aggr,
                                        tanh=egnn_tanh,
                                        coords_update=egnn_coords_update,
                                        edge_update=egnn_edge_update)
                else:
                    engine = egnn_cfg.scegnn_engine
                    self.local_model = SCEGNNConvLayer(dim_h, dim_h, egnn_engine=engine, n_rbf=n_rbf, r_cut=r_cut,
                                        dropout=dropout,
                                        residual=True,
                                        act=egnn_act,
                                        attention=egnn_attention,
                                        edge_attr_dim=egnn_edge_attr_dim,
                                        normalize=False,
                                        coords_agg=egnn_coords_aggr,
                                        tanh=egnn_tanh,
                                        coords_update=egnn_coords_update,
                                        edge_update=egnn_edge_update)
            elif local_gnn_type == 'GatedEGNN':
                                self.local_model = GatedEGNNConvLayer(dim_h, dim_h,
                                        dropout=dropout,
                                        residual=True,
                                        act=egnn_act,
                                        attention=egnn_attention,
                                        edge_attr_dim=egnn_edge_attr_dim,
                                        normalize=False,
                                        coords_agg=egnn_coords_aggr,
                                        tanh=egnn_tanh,
                                        coords_update=egnn_coords_update)
            else: # Original version of EGNN
                self.local_model = EGNNConvLayer(dim_h, dim_h,
                                        dropout=dropout,
                                        residual=True,
                                        act=egnn_act,
                                        attention=egnn_attention,
                                        edge_attr_dim=egnn_edge_attr_dim,
                                        normalize=False,
                                        coords_agg=egnn_coords_aggr,
                                        tanh=egnn_tanh,
                                        coords_update=egnn_coords_update,
                                        edge_update=egnn_edge_update)
                
        elif 'DisGNN' in local_gnn_type:
            tag = local_gnn_type.split('-')[1]
            mode = 'None' if tag == 'DisGNN' else tag
            disgnn_cfg      = self.disgnn_cfg
            disgnn_act      = disgnn_cfg.act
            disgnn_n_rbf    = disgnn_cfg.n_rbf
            disgnn_r_cuf    = disgnn_cfg.r_cuf
            disgnn_update_k = disgnn_cfg.update_tuple
            self.local_model = TwoDisGNNConvLayer(dim_h, dim_h, e_mode=mode,
                                                   act=disgnn_act, 
                                                   n_rbf=disgnn_n_rbf,
                                                   r_cuf=disgnn_r_cuf,
                                                   residue=True,
                                                   pooling='one',
                                                   update_tuple=disgnn_update_k)
        else:
            raise ValueError(f"Unsupported local GNN model: {local_gnn_type}")
        self.local_gnn_type = local_gnn_type

        # Global attention transformer-style model.
        if global_model_type == 'None':
            self.self_attn = None
        elif global_model_type in ['Transformer', 'BiasedTransformer',
                                   'PCTransformer', 'PCBiasedTransformer',
                                   'PairBiasedTransformer', 'EdgeBiasedTransformer']:
            self.self_attn = torch.nn.MultiheadAttention(
                dim_h, num_heads, dropout=self.attn_dropout, batch_first=True)
            if 'PC' in global_model_type:
                if self.dim_pe is None:
                    raise ValueError('dim_pe must be specified when using PCTransformer.')
                else:
                    dim_pe_in = self.dim_pe # Must equal to cfg.posenc_MDSPE.dim_pe 
                self.proj_x_hybrid = nn.Sequential(
                                                nn.Linear(dim_h + dim_pe_in, dim_h),
                                                self.activation(),
                                                nn.Linear(dim_h, dim_h)
                                                )
            elif ('Pair' in global_model_type) or ('Edge' in global_model_type):
                self.pair_bias_proj = nn.Linear(dim_h, num_heads, bias=False)
                nn.init.xavier_uniform_(self.pair_bias_proj.weight, gain=0.01)
            
            # self.global_model = torch.nn.TransformerEncoderLayer(
            #     d_model=dim_h, nhead=num_heads,
            #     dim_feedforward=2048, dropout=0.1, activation=F.relu,
            #     layer_norm_eps=1e-5, batch_first=True)
        elif global_model_type == 'Performer':
            self.self_attn = SelfAttention(
                dim=dim_h, heads=num_heads,
                dropout=self.attn_dropout, causal=False)
        elif global_model_type == "BigBird":
            bigbird_cfg.dim_hidden = dim_h
            bigbird_cfg.n_heads = num_heads
            bigbird_cfg.dropout = dropout
            self.self_attn = SingleBigBirdLayer(bigbird_cfg)
        else:
            raise ValueError(f"Unsupported global x-former model: "
                             f"{global_model_type}")
        self.global_model_type = global_model_type

        if self.layer_norm and self.batch_norm:
            raise ValueError("Cannot apply two types of normalization together")

        # Normalization for MPNN and Self-Attention representations.
        if self.layer_norm:
            self.norm1_local = pygnn.norm.LayerNorm(dim_h)
            self.norm1_attn = pygnn.norm.LayerNorm(dim_h)
            # self.norm1_laocal = pygnn.norm.GraphNorm(dim_h)
            # self.norm1_attn = pygnn.norm.GraphNorm(dim_h)
            # self.norm1_local = pygnn.norm.InstanceNorm(dim_h)
            # self.norm1_attn = pygnn.norm.InstanceNorm(dim_h)
        if self.batch_norm:
            self.norm1_local = nn.BatchNorm1d(dim_h)
            self.norm1_attn = nn.BatchNorm1d(dim_h)
        self.dropout_local = nn.Dropout(dropout)
        self.dropout_attn = nn.Dropout(dropout)

        # Feed Forward block.
        self.ff_linear1 = nn.Linear(dim_h, dim_h * 2)
        self.ff_linear2 = nn.Linear(dim_h * 2, dim_h)
        self.act_fn_ff = self.activation()
        if self.layer_norm:
            self.norm2 = pygnn.norm.LayerNorm(dim_h)
            # self.norm2 = pygnn.norm.GraphNorm(dim_h)
            # self.norm2 = pygnn.norm.InstanceNorm(dim_h)
        if self.batch_norm:
            self.norm2 = nn.BatchNorm1d(dim_h)
        self.ff_dropout1 = nn.Dropout(dropout)
        self.ff_dropout2 = nn.Dropout(dropout)

    def forward(self, batch):
        h = batch.x
        h_in1 = h  # for first residual connection

        h_out_list = []
        # Local MPNN with edge attributes.
        if self.local_model is not None:
            self.local_model: pygnn.conv.MessagePassing  # Typing hint.
            if self.local_gnn_type == 'CustomGatedGCN':
                es_data = None
                if self.equivstable_pe:
                    es_data = batch.pe_EquivStableLapPE
                local_out = self.local_model(Batch(batch=batch,
                                                   x=h,
                                                   edge_index=batch.edge_index,
                                                   edge_attr=batch.edge_attr,
                                                   pe_EquivStableLapPE=es_data))
                # GatedGCN does residual connection and dropout internally.
                h_local = local_out.x
                batch.edge_attr = local_out.edge_attr
            elif ('EGNN' in self.local_gnn_type) or ('DisGNN' in self.local_gnn_type):
                if self.local_gnn_type == 'SCEGNN':
                    # SCEGENN requires line graph input
                    batch = to_line_graph(batch)
                local_out = self.local_model(batch)
                # EGNN does residual connection and dropout internally.
                h_local = local_out.x
            else:
                if self.local_gnn_with_edge_attr:
                    if self.equivstable_pe:
                        h_local = self.local_model(h,
                                                   batch.edge_index,
                                                   batch.edge_attr,
                                                   batch.pe_EquivStableLapPE)
                    else:
                        h_local = self.local_model(h,
                                                   batch.edge_index,
                                                   batch.edge_attr)
                else:
                    h_local = self.local_model(h, batch.edge_index)
                h_local = self.dropout_local(h_local)
                h_local = h_in1 + h_local  # Residual connection.

            if self.layer_norm:
                h_local = self.norm1_local(h_local, batch.batch)
            if self.batch_norm:
                h_local = self.norm1_local(h_local)
            h_out_list.append(h_local)

        # Multi-head attention.
        if self.self_attn is not None:
            h_dense, mask = to_dense_batch(h, batch.batch)
            x_pe_dense = None
            if 'PC' in self.global_model_type:
                x_pe_dense, _ = to_dense_batch(batch.x_pe, batch.batch)
            if self.global_model_type == 'Transformer':
                h_attn = self._sa_block(h_dense, None, ~mask)[mask]
            elif self.global_model_type == 'BiasedTransformer':
                # Use Graphormer-like conditioning, requires `batch.attn_bias`.
                h_attn = self._sa_block(h_dense, batch.attn_bias, ~mask)[mask]
            elif self.global_model_type == 'PCTransformer':
                h_attn = self._pc_sa_block(h_dense, x_pe_dense, None, ~mask)[mask]
            elif self.global_model_type == 'PCBiasedTransformer':
                # Use Graphormer-like conditioning, requires `batch.attn_bias`.
                h_attn = self._pc_sa_block(h_dense, x_pe_dense, batch.attn_bias, ~mask)[mask]
            elif self.global_model_type == 'PairBiasedTransformer':
                pair_feat = batch.tuple_feat_dense
                h_attn = self._pair_sa_block(h_dense, pair_feat, ~mask)[mask]
            elif self.global_model_type == 'EdgeBiasedTransformer':
                edge_attr = batch.edge_attr
                # print(edge_attr.shape, edge_attr[0])
                edge_bias_sparse = self.pair_bias_proj(edge_attr)
                edge_bias_dense = to_dense_adj(batch.edge_index,
                                               batch.batch,
                                               edge_attr=edge_bias_sparse,
                                               max_num_nodes=mask.size(1))
                B, N_max, _, H = edge_bias_dense.shape
                # Clamp for numerical stability.
                attn_bias = torch.clamp(edge_bias_dense.permute(0, 3, 1, 2),
                                        min=-15, max=15)
                padding_mask = ~mask
                attn_bias = attn_bias.masked_fill(padding_mask.unsqueeze(1).unsqueeze(2), -1e9)
                attn_bias = attn_bias.reshape(B * H, N_max, N_max)
                h_attn = self._sa_block(h_dense, attn_bias, None)[mask]   
            elif self.global_model_type == 'Performer':
                h_attn = self.self_attn(h_dense, mask=mask)[mask]
            elif self.global_model_type == 'BigBird':
                h_attn = self.self_attn(h_dense, attention_mask=mask)
            else:
                raise RuntimeError(f"Unexpected {self.global_model_type}")

            h_attn = self.dropout_attn(h_attn)
            h_attn = h_in1 + h_attn  # Residual connection.
            if self.layer_norm:
                h_attn = self.norm1_attn(h_attn, batch.batch)
            if self.batch_norm:
                h_attn = self.norm1_attn(h_attn)
            h_out_list.append(h_attn)

        # Combine local and global outputs.
        # h = torch.cat(h_out_list, dim=-1)
        h = sum(h_out_list)

        # Feed Forward block.
        h = h + self._ff_block(h)
        if self.layer_norm:
            h = self.norm2(h, batch.batch)
        if self.batch_norm:
            h = self.norm2(h)

        batch.x = h
        return batch

    def _sa_block(self, x, attn_mask, key_padding_mask):
        """Self-attention block.
        """
        if not self.log_attn_weights:
            x = self.self_attn(x, x, x,
                               attn_mask=attn_mask,
                               key_padding_mask=key_padding_mask,
                               need_weights=False)[0]
        else:
            # Requires PyTorch v1.11+ to support `average_attn_weights=False`
            # option to return attention weights of individual heads.
            x, A = self.self_attn(x, x, x,
                                  attn_mask=attn_mask,
                                  key_padding_mask=key_padding_mask,
                                  need_weights=True,
                                  average_attn_weights=False)
            self.attn_weights = A.detach().cpu()
        return x
    
    def _pc_sa_block(self, x, x_pe, attn_mask, key_padding_mask):
        """Position-conditioned self-attention block.
        x: semantic node features
        x_pe: positional encoding of node
        """
        # 1. Position-Semantic Fusion for Routing
        # Concatenate semantic x and positional x_pe
        x_hybrid = self.proj_x_hybrid(torch.cat([x, x_pe], dim=-1))

        # 2. Attention Calculation
        # Query/Key: x_hybrid
        # Value: x
        if not self.log_attn_weights:
            x = self.self_attn(x_hybrid, x_hybrid, x,
                               attn_mask=attn_mask,
                               key_padding_mask=key_padding_mask,
                               need_weights=False)[0]
        else:
            # Requires PyTorch v1.11+ to support `average_attn_weights=False`
            # option to return attention weights of individual heads.
            x, A = self.self_attn(x_hybrid, x_hybrid, x,
                                  attn_mask=attn_mask,
                                  key_padding_mask=key_padding_mask,
                                  need_weights=True,
                                  average_attn_weights=False)
            self.attn_weights = A.detach().cpu()
        return x
    
    def _pair_sa_block(self, x, pair_feat_dense, key_padding_mask):
        """
        Pair-Conditioned Self-Attention Block.
        x: semantic node features[B, L, D]
        pair_feat_dense: tuple tensor for edges from 2-E/e-DisGNN [B, L, L, D]
        """
        B, L, D = x.shape
        H = self.num_heads

        # 1. Initialize Q, K, V tensor
        qkv = F.linear(x, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Reshape to[B, H, L, Head_Dim]
        q = q.view(B, L, H, -1).transpose(1, 2)
        k = k.view(B, L, H, -1).transpose(1, 2)
        v = v.view(B, L, H, -1).transpose(1, 2)

        # 2. Get tuple bias, [B, H, L, L]
        if pair_feat_dense is not None:
            pair_bias = self.pair_bias_proj(pair_feat_dense).permute(0, 3, 1, 2)
        else:
            pair_bias = None

        # 3. Process Padding Mask [B, 1, 1, L]
        if key_padding_mask is not None:
            # ~key_padding_mask: True 表示有效节点, False 表示 Padding 节点
            bool_mask = ~key_padding_mask.view(B, 1, 1, L)
            if pair_bias is not None:
                # 将 Padding 位置的偏置设为 -1e9 (防止 FP16/BF16 下 NaN)
                pair_bias = pair_bias.masked_fill(~bool_mask, -1e9)
                attn_mask = pair_bias # 此时 mask 是一个包含偏置和 -1e9 的 Float Tensor
            else:
                attn_mask = bool_mask # 纯 Boolean Mask
        else:
            attn_mask = pair_bias

        # 4. Attention Calculation (兼容 GPS 的 log_attn_weights 风格)
        if not self.log_attn_weights:
            # 默认走 PyTorch 2.0 SDPA 极速算子
            out = F.scaled_dot_product_attention(
                q, k, v, 
                attn_mask=attn_mask,
                dropout_p=self.attn_dropout if self.training else 0.0
            )
        else:
            # 如果开启了权重记录，手动展开计算 (Fallback)
            attn_score = (q @ k.transpose(-2, -1)) / math.sqrt(D // H)
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    attn_score = attn_score.masked_fill(~attn_mask, -1e9)
                else:
                    # 如果是 Float Tensor (包含了 pair_bias)，直接相加
                    attn_score = attn_score + attn_mask
            
            A = F.softmax(attn_score, dim=-1)
            self.attn_weights = A.detach().cpu() # 记录注意力权重
            
            A = F.dropout(A, p=self.attn_dropout, training=self.training)
            out = A @ v
        
        # 5. Output projection
        out = out.transpose(1, 2).reshape(B, L, D)
        x = self.self_attn.out_proj(out)
        
        return x

    def _ff_block(self, x):
        """Feed Forward block.
        """
        x = self.ff_dropout1(self.act_fn_ff(self.ff_linear1(x)))
        return self.ff_dropout2(self.ff_linear2(x))

    def extra_repr(self):
        s = f'summary: dim_h={self.dim_h}, ' \
            f'local_gnn_type={self.local_gnn_type}, ' \
            f'global_model_type={self.global_model_type}, ' \
            f'heads={self.num_heads}'
        return s
