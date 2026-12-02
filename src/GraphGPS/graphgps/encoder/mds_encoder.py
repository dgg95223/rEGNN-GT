import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.graphgym.register as register
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import register_node_encoder
from graphgps.encoder.signnet_pos_encoder import GINDeepSigns, MaskedGINDeepSigns


@register_node_encoder('MDSPE')
class MDSPENodeEncoder(torch.nn.Module):
    """MDS (Multidimensional Scaling) Positional Encoding node encoder.
    
    This encoder uses intrinsic coordinates derived from MDS as positional encoding.
    The signal ambiguity of MDS_coords of size (Num nodes) x (k) will be removed through SignNet.
    The obtained latent vectors will be saved as batch.x_pe.
    """

    def __init__(self, dim_emb, expand_x=True):
        super().__init__()
        
        pecfg = cfg.posenc_MDSPE
        self.pass_as_var = pecfg.pass_as_var
        self.concat = pecfg.concat # Concatenate posenc with x
        dim_pe = pecfg.dim_pe
        model_type = pecfg.model # 'MLP' or 'DeepSet'
        if dim_emb - dim_pe < 0:
            raise ValueError(f"MDS-PE size {dim_pe} is too large for "
                             f"desired embedding size of {dim_emb}.")
        
        if model_type == 'MLP':
            self.model = GINDeepSigns(
                in_channels=1,
                hidden_channels=pecfg.phi_hidden_dim,
                out_channels=pecfg.phi_out_dim,
                num_layers=pecfg.layers,
                k=pecfg.eigen.max_freqs,
                dim_pe=dim_pe,
                rho_num_layers=pecfg.post_layers,
                use_bn=True,
                dropout=cfg.gt.dropout,
                activation='relu'
            )
        elif model_type == 'DeepSet':
            self.model = MaskedGINDeepSigns(
                in_channels=1,
                hidden_channels=pecfg.phi_hidden_dim,
                out_channels=pecfg.phi_out_dim,
                num_layers=pecfg.layers,
                dim_pe=dim_pe,
                rho_num_layers=pecfg.post_layers,
                use_bn=True,
                dropout=cfg.gt.dropout,
                activation='relu'
            )
        else:
            raise ValueError(f"Unexpected model {self.model_type}")

        if expand_x:
            self.linear_x = nn.Linear(cfg.share.dim_in, dim_emb - dim_pe)
        self.expand_x = expand_x

    def forward(self, batch):
        # Read precompute eigvecs
        if not hasattr(batch, 'MDSPE_EigVecs'):
            raise ValueError("Precomputed eigen vectors are "
                             f"required for {self.__class__.__name__}; "
                             "set config 'posenc_MDSPE.enable' to True")
        EigVecs = batch.MDSPE_EigVecs
        pos_enc = EigVecs.unsqueeze(-1) # (N, K, 1)
        
        # Remove sign ambigul using SignNet
        pos_enc = self.model(pos_enc, batch.edge_index, batch.batch)

        if self.expand_x:
            h = self.linear_x(batch.x)
        else:
            h = batch.x

        # Concatenate x with pos_enc
        # To enble real differential input, make sure not to concatenate x with pos_enc
        if self.concat:
            batch.x = torch.cat((h, pos_enc), 1)

        # Always output MDS-PE embedding as variable
        if self.pass_as_var:
            batch.x_pe = pos_enc
        return batch
    
@register_node_encoder('MDSSE')
class MDSSENodeEncoder(torch.nn.Module):
    """MDS (Multidimensional Scaling) Structrual Embedding node encoder.
    
    This encoder uses 3 major eigenvalues of Gram matrix of local environment derived from MDS as structural encoding.
    MDS_eigvals of size ((Num nodes) * 3) will be saved as x_se.
    """

    def __init__(self, dim_emb, expand_x=True):
        super().__init__()
        
        pecfg = cfg.posenc_MDSSE
        self.concat = pecfg.concat
        self.pass_as_var = pecfg.pass_as_var
        dim_pe = pecfg.dim_pe
        # Linear projection layer from raw se to latent se
        self.se_proj = nn.Linear(pecfg.eigen.max_freqs, pecfg.dim_pe)         

        if expand_x:
            self.linear_x = nn.Linear(cfg.share.dim_in, dim_emb - dim_pe)
        self.expand_x = expand_x

    def forward(self, batch):
        # Read precompute eigvecs
        if not hasattr(batch, 'MDSSE_EigVals'):
            raise ValueError("Precomputed eigen values are "
                             f"required for {self.__class__.__name__}; "
                             "set config 'posenc_MDSSE.enable' to True")
        EigVals = batch.MDSSE_EigVals
        pos_enc = EigVals.squeeze(-1) # (N, K)
        
        if self.expand_x:
            h = self.linear_x(batch.x)
        else:
            h = batch.x

        # Concatenate x with pos_enc
        # To enble real differential input, make sure not to concatenate x with pos_enc
        if self.concat:
            h_se = self.se_proj(pos_enc)
            batch.x = torch.cat((h, h_se), 1)

        if self.pass_as_var:
            batch.x_se = pos_enc
        return batch