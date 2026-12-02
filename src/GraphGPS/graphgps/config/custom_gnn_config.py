from torch_geometric.graphgym.register import register_config
from yacs.config import CfgNode as CN


@register_config('custom_gnn')
def custom_gnn_cfg(cfg):
    """Extending config group of GraphGym's built-in GNN for purposes of our
    CustomGNN network model.
    """

    # Use residual connections between the GNN layers.
    cfg.gnn.residual = False

    # Add group for EGNN settings
    cfg.gnn.egnn = CN()
    cfg.gnn.egnn.act           = 'silu'
    cfg.gnn.egnn.attention     = False
    cfg.gnn.egnn.edge_attr_dim = 0 # int, if 0 then not use edge_attr
    cfg.gnn.egnn.normalize     = False
    cfg.gnn.egnn.coords_aggr   = 'sum'
    cfg.gnn.egnn.tanh          = False
    cfg.gnn.egnn.coords_update = False
    cfg.gnn.egnn.edge_update   = False 
    cfg.gnn.egnn.dim_se        = 16 # for SEGNN
    cfg.gnn.egnn.se_type       = 'raw' # for SEGNN
    cfg.gnn.egnn.n_rbf         = 128 # for rEGNN, crEGNN and SC-EGNN
    cfg.gnn.egnn.r_cut         = 4.5 # for rEGNN, crEGNN and SC-EGNN
    cfg.gnn.egnn.scegnn_engine = 'rEGNN' # for SC-EGNN, options: 'EGNN', 'rEGNN', 'crEGNN'

    # Add group for 2-DisGNN setting
    cfg.gnn.disgnn = CN()
    cfg.gnn.disgnn.act          = 'silu'
    cfg.gnn.disgnn.n_rbf        = 128
    cfg.gnn.disgnn.r_cuf        = 4.0
    cfg.gnn.disgnn.update_tuple = True

  # Range-separated EGNN
    cfg.gnn.rs_egnn = CN()
    cfg.gnn.rs_egnn.max_shell_neighbors = 64
    cfg.gnn.rs_egnn.layer_type = 'rEGNN'
    cfg.gnn.rs_egnn.outer_init = 'embedding'    # zero or embedding
    cfg.gnn.rs_egnn.ffn = True                  # per-shell FFN
    cfg.gnn.rs_egnn.readout_fusion = 'concat'   # concat or add
    cfg.gnn.rs_egnn.readout_ffn = False         # FFN after fusion
    cfg.gnn.rs_egnn.norm_type = None            # inherit the GNN norm unless explicitly set
    cfg.gnn.rs_egnn.norm_eps = None             # use the selected norm's default epsilon    