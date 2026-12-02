import torch
import torch.nn as nn
from torch_geometric.nn.models import DimeNetPlusPlus as PyGDimeNetPlusPlus
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import register_network

class DimeNetPlusPlusCore(nn.Module):
    """
    带有绝对安全防御机制的 DimeNet++ 核心封装
    """
    def __init__(self, hidden_channels=128, out_channels=1, num_blocks=4, cutoff=5.0,
                 int_emb_size=64, basis_emb_size=8, out_emb_channels=256,
                 num_spherical=7, num_radial=6):
        super().__init__()
        
        self.model = PyGDimeNetPlusPlus(
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_blocks=num_blocks,
            int_emb_size=int_emb_size,
            basis_emb_size=basis_emb_size,
            out_emb_channels=out_emb_channels,
            num_spherical=num_spherical,
            num_radial=num_radial,
            cutoff=cutoff,
            envelope_exponent=5,
            num_before_skip=1,
            num_after_skip=2,
            num_output_layers=3
        )
        
        # ==============================================================
        # 🛡️ 防御 1：手动清洗 PyG 糟糕初始化带来的 NaN 权重
        # ==============================================================
        self._sanitize_weights()

    def _sanitize_weights(self):
        """扫描并修复所有因自由度为0导致 NaN 的权重"""
        reinit_count = 0
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if torch.isnan(param).any() or torch.isinf(param).any():
                    # 用安全的正态分布重新覆盖 NaN 权重
                    nn.init.normal_(param, mean=0.0, std=0.01)
                    reinit_count += 1
        if reinit_count > 0:
            print(f"🔧 [DimeNet++ Fix]: 已成功拦截并修复 {reinit_count} 个 NaN 初始权重矩阵！")

    def forward(self, batch):
        # 1. 提取原子序数 z
        if hasattr(batch, 'z') and batch.z is not None:
            z = batch.z.squeeze()
        else:
            if batch.x.dim() > 1 and batch.x.size(1) >= 1:
                z = batch.x[:, 0].long()
            else:
                z = batch.x.squeeze().long()
                
        pos = batch.pos
        batch_idx = batch.batch

        # ==============================================================
        # 🛡️ 防御 2：强行封锁在 Float32 计算，免疫 AMP 的贝塞尔函数崩溃
        # ==============================================================
        with torch.amp.autocast('cuda',enabled=False):
            # 强制转换类型，确保底层 C++ 算子不出错
            z_safe = z.to(torch.long)
            pos_safe = pos.to(torch.float32)
            
            pred = self.model(z_safe, pos_safe, batch_idx)
        
        return pred

@register_network('DimeNetPP')
class DimeNetPlusPlusWrapper(nn.Module):
    """
    GraphGPS network wrapper for DimeNet++.
    """
    def __init__(self, dim_in, dim_out):
        super().__init__()
        
        # 1. 强制读取我们在 YAML 里设定的隐层大维度 (通常是 128)
        hidden_dim = getattr(cfg.gnn, 'dim_inner', 128)
        num_blocks = getattr(cfg.gnn, 'layers_mp', 4)
        cutoff = getattr(cfg.dataset, 'radius', 5.0)

        # 2. 实例化 DimeNet++ 核心，恢复其真实体量
        self.core = DimeNetPlusPlusCore(
            hidden_channels=hidden_dim,   # ✅ 修复：强制使用 128 维，不再使用 raw dim_in!
            out_channels=dim_out,
            num_blocks=num_blocks,
            int_emb_size=64,              # ✅ 恢复官方推荐的内部交互维度
            basis_emb_size=8,
            out_emb_channels=256,         # ✅ 恢复官方推荐的输出嵌入维度
            cutoff=cutoff
        )

    def forward(self, batch):
        pred = self.core(batch)
        
        if pred.size(1) == 1:
            pred = pred.view(-1)
            
        true = batch.y
        if true.dim() > 1 and true.size(1) == 1:
            true = true.view(-1)
            
        return pred, true