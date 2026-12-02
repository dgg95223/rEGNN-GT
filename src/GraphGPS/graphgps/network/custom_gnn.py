import torch
import torch_geometric.graphgym.models.head  # noqa, register module
import torch_geometric.graphgym.register as register
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.models.gnn import FeatureEncoder, GNNPreMP
from torch_geometric.graphgym.register import register_network

from graphgps.layer.egnn_layer import EGNNConvLayer, rEGNNConvLayer, crEGNNConvLayer, SCEGNNConvLayer, SEGNNConvLayer, GatedEGNNConvLayer
from graphgps.layer.gatedgcn_layer import GatedGCNLayer
from graphgps.layer.gine_conv_layer import GINEConvLayer

from addon.utility.gnn_utility import to_line_graph



@register_network('custom_gnn')
class CustomGNN(torch.nn.Module):
    """
    GNN model that customizes the torch_geometric.graphgym.models.gnn.GNN
    to support specific handling of new conv layers.
    """

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.encoder = FeatureEncoder(dim_in)
        dim_in = self.encoder.dim_in

        if cfg.gnn.layers_pre_mp > 0:
            self.pre_mp = GNNPreMP(
                dim_in, cfg.gnn.dim_inner, cfg.gnn.layers_pre_mp)
            dim_in = cfg.gnn.dim_inner

        assert cfg.gnn.dim_inner == dim_in, \
            "The inner and hidden dims must match."

        conv_model = self.build_conv_model(cfg.gnn.layer_type)
        layers = []
        gnn_type      = cfg.gnn.layer_type.lower()
        self.gnn_type = gnn_type
        dropout       = cfg.gnn.dropout
        residual      = cfg.gnn.residual # leave it as an interface, defaultly enable residual in EGNN series layers

        for _ in range(cfg.gnn.layers_mp):
            if gnn_type in ['egnn','segnn','gatedegnn','regnn','cregnn','sc-egnn']:
            # Add support for EGNN
                egnn_cfg           = cfg.gnn.egnn
                egnn_act           = egnn_cfg.act
                egnn_edge_attr_dim = egnn_cfg.edge_attr_dim
                egnn_attention     = egnn_cfg.attention
                egnn_coords_aggr   = egnn_cfg.coords_aggr
                egnn_tanh          = egnn_cfg.tanh
                egnn_coords_update = egnn_cfg.coords_update
                egnn_se_type       = egnn_cfg.se_type
                egnn_edge_update   = egnn_cfg.edge_update

                if gnn_type == 'segnn': # Use SE to build evolve message function, SEGNN
                    dim_se = egnn_cfg.dim_se
                    conv_model = SEGNNConvLayer(dim_in, dim_in, dim_se,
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
                elif ('regnn' in gnn_type) or ('sc-egnn' in gnn_type):
                    n_rbf = egnn_cfg.n_rbf
                    r_cut = egnn_cfg.r_cut
                    if 'regnn' in gnn_type:
                        if gnn_type == 'regnn':
                            rEGNNLayer = rEGNNConvLayer
                        else:
                            rEGNNLayer = crEGNNConvLayer
                        conv_model = rEGNNLayer(dim_in, dim_in, n_rbf=n_rbf, r_cut=r_cut,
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
                    else: # SCEGNN
                        engine = egnn_cfg.scegnn_engine
                        conv_model = SCEGNNConvLayer(dim_in, dim_in, egnn_engine=engine, n_rbf=n_rbf, r_cut=r_cut,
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
                elif gnn_type == 'gatedegnn': # GatedEGNN
                    conv_model = GatedEGNNConvLayer(dim_in, dim_in,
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
                    conv_model = EGNNConvLayer(dim_in, dim_in,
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
                layers.append(conv_model)
            else:
                layers.append(conv_model(dim_in,
                                        dim_in,
                                        dropout=cfg.gnn.dropout,
                                        residual=cfg.gnn.residual))
        self.gnn_layers = torch.nn.Sequential(*layers)

        GNNHead = register.head_dict[cfg.gnn.head]
        self.post_mp = GNNHead(dim_in=cfg.gnn.dim_inner, dim_out=dim_out)

    def build_conv_model(self, model_type):
        if model_type == 'gatedgcnconv':
            return GatedGCNLayer
        elif model_type == 'gineconv':
            return GINEConvLayer
        elif 'egnn' in model_type.lower():
            if any(name in cfg.dataset.name.lower() for name in['qm9', 'chromophore', 'csd']):
                return EGNNConvLayer
            else:
                raise ValueError(f"Dataset {cfg.dataset.name} is unavailable for EGNN module due to the lack of 3D coordinate data")
        else:
            raise ValueError("Model {} unavailable".format(model_type))

    def forward(self, batch):
        if self.gnn_type == 'sc-egnn':
            # SC-EGNN requires line graph input
            batch = to_line_graph(batch)
        for module in self.children():
            batch = module(batch)
        return batch
