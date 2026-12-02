import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.graphgym.register as register
import torch_geometric.nn as pyg_nn
from torch_geometric.graphgym.models.layer import LayerConfig
from torch_geometric.graphgym.register import register_layer
from torch_geometric.utils import to_dense_batch, add_self_loops
from torch_scatter import scatter
from addon.utility.gnn_utility import GaussianRBF
from torch_geometric.data import Data

# Register SiLU in graphgym
def silu():
    return nn.SiLU()
register.register_act('silu', silu)

class EGNNConvLayer(pyg_nn.conv.MessagePassing):
    """
    E(n) Equivariant Convolutional Layer
    URL: https://doi.org/10.48550/arXiv.2102.09844
    
    The current implementation can be called in custom_gnn (pure gnn model)
    or in gps_model (gnn+transformer model) -- Jingheng 2025/8/28 

    GraphGym wrapper see EGNNGraphGymLayer
    """

    def __init__(self, input_dim, output_dim, dropout=None, residual=True, act='silu',
                 attention=False, edge_attr_dim=0, normalize=False, coords_agg='mean', tanh=False,
                 coords_update=True, edge_update=True, **kwargs):
        super().__init__(**kwargs) 

        hidden_dim = output_dim
        
        self.dropout       = dropout
        self.residual      = residual
        self.attention     = attention
        self.normalize     = normalize
        self.coords_agg    = coords_agg
        self.tanh          = tanh  # Bool
        self.epsilon       = 1e-8

        self.act           = register.act_dict[act]
        self.coords_update = coords_update
        self.edge_update   = edge_update
        self.edge_attr_dim = edge_attr_dim
        
        # Edge MLP
        input_edge = input_dim * 2 + 1

        self.edge_mlp = nn.Sequential(
            nn.Linear(input_edge + edge_attr_dim, hidden_dim),
            self.act(),
            nn.Linear(hidden_dim, hidden_dim),
            self.act()
        )
        
        # Node MLP
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, hidden_dim),
            self.act(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # Coordinate MLP
        layer = nn.Linear(hidden_dim, 1, bias=False)
        torch.nn.init.xavier_uniform_(layer.weight, gain=0.001)
        
        coord_mlp = []
        coord_mlp.append(nn.Linear(hidden_dim, hidden_dim))
        coord_mlp.append(self.act())
        coord_mlp.append(layer)
        if self.tanh:
            coord_mlp.append(nn.Tanh())
        self.coord_mlp = nn.Sequential(*coord_mlp)
        
        # Attention MLP for edge
        if self.attention:
            self.att_mlp = nn.Sequential(
                nn.Linear(hidden_dim, 1),
                nn.Sigmoid()
            )
    
    def forward(self, batch):
        if self.edge_attr_dim == 0: # Not using edge_attr
            h, edge_index, coord, edge_attr = batch.x, batch.edge_index, batch.pos, None
        else: # Use edge_attr
            h, edge_index, coord, edge_attr = batch.x, batch.edge_index, batch.pos, batch.edge_attr
            # if self.edge_attr_dim != len(edge_attr.shape)-1:
            #     print(h.shape,coord.shape,edge_attr.shape)
            #     raise ValueError("edge_attr_dim in cfg doesn't match the dimension of len(batch.edge_attr.shape)")

        row, col = edge_index
        
        # 1. convert coordinate to distance and difference 
        radial, coord_diff = self.coord2radial(edge_index, coord)
        
        # 2. compute edge features
        edge_feat = self.edge_model(h[row], h[col], radial, edge_attr)
        
        # 3. update coordinate
        if self.coords_update:
            coord = self.coord_model(coord, edge_index, coord_diff, edge_feat)
        else:
            coord = coord
        
        # 4. propagate node embedding
        # pass message with edge features
        h_out = self.propagate(edge_index, h=h, edge_feat=edge_feat)
        
        # 5. residual connection
        if self.residual:
            h_out = h + h_out
            edge_feat = edge_attr + edge_feat

        batch.x   = h_out
        batch.pos = coord
        if self.edge_update:
            batch.edge_attr = edge_feat
            
        return batch
    
    def edge_model(self, source, target, radial, edge_attr):
        """
        Compute edge features, with or without edge attribution
        """
        if edge_attr is None:
            out = torch.cat([source, target, radial], dim=1)
        else:
            out = torch.cat([source, target, radial, edge_attr], dim=1)
        
        out = self.edge_mlp(out)
        
        if self.attention:
            att_val = self.att_mlp(out)
            out = out * att_val
            
        return out
    
    def message(self, h_i, h_j, edge_feat):
        """
        Message function: pass the edge features to the node
        """
        return edge_feat
    
    def update(self, aggr_out, h):
        """
        Update function: updated node features with updated edge features
        """
        # concatate the node and updated edge features 
        out = torch.cat([h, aggr_out], dim=1)
        return self.node_mlp(out)
    
    def coord_model(self, coord, edge_index, coord_diff, edge_feat):
        """
        Aggregate function for coordinate, sum or mean
        """
        row, col = edge_index
        trans = coord_diff * self.coord_mlp(edge_feat)
        
        if self.coords_agg == 'sum':
            agg = scatter(trans, row, dim=0, dim_size=coord.size(0))
        elif self.coords_agg == 'mean':
            agg = scatter(trans, row, dim=0, dim_size=coord.size(0))
            count = scatter(torch.ones_like(trans), row, dim=0, dim_size=coord.size(0))
            agg = agg / count.clamp(min=1)
        else:
            raise ValueError(f'Wrong coords_agg parameter: {self.coords_agg}')
            
        coord = coord + agg
        return coord
    
    def coord2radial(self, edge_index, coord):
        """
        Compute interatomic distance and coordinate difference
        """
        row, col = edge_index
        coord_diff = coord[row] - coord[col]
        radial = torch.sum(coord_diff**2, 1).unsqueeze(1)
        
        if self.normalize:
            norm = torch.sqrt(radial).detach() + self.epsilon
            coord_diff = coord_diff / norm
            
        return radial, coord_diff

class SEGNNConvLayer(EGNNConvLayer):
    """
    E(n) Equivariant Convolutional Layer using SE to update message.

    Currently, only MDS-SE is available. 
    
    The current implementation can be called in custom_gnn (pure gnn model)
    or in gps_model (gnn+transformer model) -- Jingheng 2026/2/16 

    """

    def __init__(self, input_dim, output_dim, dim_se=16, **kwargs):

        self.se_type = kwargs.pop('se_type', 'raw')
        super().__init__(input_dim=input_dim, output_dim=output_dim, **kwargs)  

        hidden_dim = output_dim
        
        # Redefine Edge MLP
        input_edge = input_dim * 2 + 1 + dim_se 
        
        # Mapping cos_sim to a N-D vector

        if self.se_type == 'cos': # cosine similarity of se between nodes
            self.se_proj = nn.Linear(1, dim_se)
        elif self.se_type == 'raw': # concatenate se of nodes with se diffenerces
            self.se_proj = nn.Linear(9, dim_se)

        self.edge_mlp = nn.Sequential(
            nn.Linear(input_edge + self.edge_attr_dim, hidden_dim),
            self.act(),
            nn.Linear(hidden_dim, hidden_dim),
            self.act()
        )
        
    def forward(self, batch):
        if self.edge_attr_dim == 0: # Not using edge_attr
            h, edge_index, coord, edge_attr = batch.x, batch.edge_index, batch.pos, None
        else: # Use edge_attr
            h, edge_index, coord, edge_attr = batch.x, batch.edge_index, batch.pos, batch.edge_attr

        h_se = batch.x_se
        if h_se.dim() ==3:
            h_se = h_se.squeeze(-1)
        
        row, col = edge_index
        
        # 1. convert coordinate to distance and difference 
        radial, coord_diff = self.coord2radial(edge_index, coord)
        se_feat = self.se2feat(edge_index, h_se, type=self.se_type)
        
        # 2. compute edge features
        edge_feat = self.edge_model(h[row], h[col], radial, edge_attr, se_feat)
        
        # 3. update coordinate
        if self.coords_update:
            coord = self.coord_model(coord, edge_index, coord_diff, edge_feat)
            geom_se = self.get_geom_SE(coord, edge_index)
            batch.x_se = geom_se
        else:
            coord = coord
        
        # 4. propagate edge features
        # pass message with edge features
        h_out = self.propagate(edge_index, h=h, edge_feat=edge_feat)
        
        # 5. residual connection
        if self.residual:
            h_out = h + h_out
            edge_feat = edge_attr + edge_feat

        batch.x   = h_out
        batch.pos = coord
        if self.edge_update:
            batch.edge_attr = edge_feat
            
        return batch
    
    def edge_model(self, source, target, radial, edge_attr, se_sim):
        """
        Compute edge features, with or without edge attribution
        """
        proj_se = self.se_proj(se_sim)

        if edge_attr is None:
            out = torch.cat([source, target, radial, proj_se], dim=1)
        else:
            out = torch.cat([source, target, radial, edge_attr, proj_se], dim=1)
        
        out = self.edge_mlp(out)
        
        if self.attention:
            att_val = self.att_mlp(out)
            out = out * att_val
            
        return out

    def se2feat(self, edge_index, x_se, type='raw'):
        '''
        Compute the cosine similarity between the SE of adjacent nodes 
        '''
        row, col = edge_index
        if type == 'raw':
            se_feat = torch.cat([x_se[row],x_se[col],torch.abs(x_se[col]-x_se[row])], dim=-1)
        elif type == 'cos':
            se_feat = F.cosine_similarity(x_se[row], x_se[col], dim=-1, eps=1e-6).unsqueeze(-1)
        else:
            raise ValueError('The specified type of SE feature is not available.')
        
        return se_feat

    def get_local_patch_coords(self, coord, edge_index, num_nodes=None):
        """
        Get the coordinates of atoms in the local environment
        coord: [N, 3], edge_index: [2, E]
        """
        N = coord.size(0) if num_nodes is None else num_nodes
        # Include the central atom into the local environment
        edge_index_sl, _ = add_self_loops(edge_index, num_nodes=N)
        row, col = edge_index_sl
        # Padding 
        neighbor_coord, mask = to_dense_batch(coord[col], row, batch_size=N, max_num_nodes=None)
        return neighbor_coord, mask
    
    def compute_mds_eigvals(self, neighbor_coord, mask, k_se=3):
        """
        Calculate the eigenvalues of Gram matrix B of the local environment 
        neighbor_coord: [N, M, 3]
        mask: [N, M]
        k_se: the number of eigenvalues, take 3 as default since 3 reflects to 3D space
        """
        # 1. Calculate the D^2 matrix for the local environment ([N, M, M])
        dist_sq = torch.cdist(neighbor_coord, neighbor_coord).pow(2)
        
        # 2. Double Centering (B_local = -1/2 JD^2J )
        # Use mask to exclude the influence of Padding
        n = mask.sum(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1)
        dist_sq = dist_sq * mask.unsqueeze(1) * mask.unsqueeze(2)
        
        row_mean = dist_sq.sum(dim=-1, keepdim=True) / n
        col_mean = dist_sq.sum(dim=-2, keepdim=True) / n
        grand_mean = dist_sq.sum(dim=(-1, -2), keepdim=True) / (n**2)
        
        B_local = -0.5 * (dist_sq - row_mean - col_mean + grand_mean)
        B_local = B_local * mask.unsqueeze(1) * mask.unsqueeze(2)

        eps = 1e-7
        diag_mask = torch.eye(B_local.size(-1), device=B_local.device).unsqueeze(0)
        B_local = B_local + eps * diag_mask * mask.unsqueeze(1)
        
        # 3. Calculate the eigenvalues of B_local
        eigvals = torch.linalg.eigvalsh(B_local) # Ascending order
        
        # 4. Post-process：decending order, take 3 main features, scaling using log
        # Decending ordering
        eigvals = torch.flip(eigvals, dims=[-1])[:, :k_se]
        # Use sqrt of eigenvalues
        eigvals = torch.sqrt(eigvals.clamp_min(1e-6))
        # eigvals = torch.log1p(eigvals.clamp_min(0)) 
        
        # Padding if the num of atoms is less than 3
        if eigvals.size(1) < k_se:
            eigvals = F.pad(eigvals, (0, k_se - eigvals.size(1)), value=0.0)
            
        return eigvals

    def get_geom_SE(self, coord, edge_index):
        neighbor_coord, mask = self.get_local_patch_coords(coord, edge_index)
        geom_se = self.compute_mds_eigvals(neighbor_coord=neighbor_coord, mask=mask, k_se=3)

        return geom_se # The first 3 mds eigenvalues are used as the geom_se
    
class rEGNNConvLayer(EGNNConvLayer):
    """
    RBF-enhanced variant of EGNNConvLayer.
    - Inherits all coordinate updates and message passing logic from EGNN.
    - Replaces the 1D scalar radial distance with a high-dimensional RBF vector 
      to drastically improve sensitivity to bond lengths and structural variations.
    """

    def __init__(self, input_dim, output_dim, n_rbf=256, r_cut=6.0, **kwargs):
        # 1. Initialize parent EGNN class
        super().__init__(input_dim=input_dim, output_dim=output_dim, **kwargs)

        # 2. Initialize RBF function
        self.n_rbf = n_rbf
        self.rbf_fn = GaussianRBF(start=0.0, stop=r_cut, n_gaussians=self.n_rbf)
        
        input_edge = input_dim * 2 + self.n_rbf 
        
        self.edge_mlp = nn.Sequential(
            nn.Linear(input_edge + self.edge_attr_dim, output_dim),
            self.act(),
            nn.Linear(output_dim, output_dim),
            self.act()
        )

    def forward(self, batch):
        if self.edge_attr_dim == 0: 
            h, edge_index, coord, edge_attr = batch.x, batch.edge_index, batch.pos, None
        else: 
            h, edge_index, coord, edge_attr = batch.x, batch.edge_index, batch.pos, batch.edge_attr

        row, col = edge_index
        
        # 1. Inherit EGNN's radial (d^2) and coord difference calculation
        radial, coord_diff = self.coord2radial(edge_index, coord)
        
        # 2. Expand distance via RBF
        dist = torch.sqrt(radial.clamp_min(self.epsilon))
        radial_emb = self.rbf_fn(dist) #[E, num_rbf]
        
        # 3. Generate Edge Features using RBF instead of scalar radial
        edge_feat = self.edge_model(h[row], h[col], radial_emb, edge_attr)
        
        # 4. Inherit EGNN's Equivariant Coordinate Update
        if self.coords_update:
            coord = self.coord_model(coord, edge_index, coord_diff, edge_feat)
        else:
            coord = coord
        
        # 5. Inherit standard message propagation
        h_out = self.propagate(edge_index, h=h, edge_feat=edge_feat)
        
        if self.residual:
            h_out = h + h_out
            edge_feat = edge_attr + edge_feat

        batch.x = h_out
        batch.pos = coord
        if self.edge_update:
            batch.edge_attr = edge_feat
            
        return batch

    def edge_model(self, source, target, radial_emb, edge_attr):
        """
        Overrides parent's edge_model to accept radial_emb (RBF vector) 
        instead of radial (scalar).
        """
        if edge_attr is None:
            out = torch.cat([source, target, radial_emb], dim=1)
        else:
            out = torch.cat([source, target, radial_emb, edge_attr], dim=1)
        
        out = self.edge_mlp(out)
        
        if self.attention:
            att_val = self.att_mlp(out)
            out = out * att_val
            
        return out
    
class crEGNNConvLayer(rEGNNConvLayer):
    """
    Semant-geometry coupled variant of rEGNNConvLayer.
    - Inherits all coordinate updates and message passing logic from EGNN.
    - Replaces the 1D scalar radial distance with a high-dimensional RBF vector 
      to drastically improve sensitivity to bond lengths and structural variations.
    """
    def __init__(self, input_dim, output_dim, n_rbf=128, r_cut=6.0, **kwargs):
        kwargs['attention'] = False 
        super().__init__(input_dim=input_dim, output_dim=output_dim, n_rbf=n_rbf, r_cut=r_cut, **kwargs)

        # 1. The first half of the edge_mlp
        self.sem_proj = nn.Linear(input_dim * 2 + self.edge_attr_dim, output_dim)
        
        # 2. Project RBF
        self.rbf_proj = nn.Linear(self.n_rbf, output_dim)
        
        # 3. The second half of the edge_mlp
        self.edge_mlp = nn.Sequential(
            self.act(),
            nn.Linear(output_dim, output_dim)
        )

    def edge_model(self, source, target, radial_emb, edge_attr):
        """
        Update edge_mlp to apply the coulpling of semantic
        and geometric filters, instead of simple concatenation.
        """
        # 1. Concatenate source, target, and edge_attr (if exists)
        if edge_attr is None:
            sem_input = torch.cat([source, target], dim=-1)
        else:
            sem_input = torch.cat([source, target, edge_attr], dim=-1)
        
        # 2. Couple the semantic and geometric filters via Hadamard product
        out = self.sem_proj(sem_input) * self.rbf_proj(radial_emb)
        
        # 3. Output the coupled edge features
        out = self.edge_mlp(out)
        return out
    
class SCEGNNConvLayer(nn.Module):
    """
    Self-Consistent EGNN (SC-EGNN) Convolutional Layer.
    
    Inspired by the Self-Consistent Field (SCF) iteration concept in Quantum Chemistry:
    - Nodes (atoms) update to generate/refine the edge potential field (bonds).
    - Edge potential fields interact within the line graph space (implicitly 
      perceiving bond angles and steric hindrance).
    - The interacted edge fields feed back into the nodes, forming a self-consistent 
      3D equivariant information flow.
    """
    def __init__(self, input_dim, output_dim, egnn_engine='crEGNN', n_rbf=256, r_cut=6.0, **kwargs):
        super().__init__()
        
        # 1. Select the node and edge model 
        if egnn_engine == 'EGNN':
            ModelClass = EGNNConvLayer
        elif 'rEGNN' in egnn_engine:
            kwargs['n_rbf'] = n_rbf
            kwargs['r_cut'] = r_cut
            if egnn_engine == 'rEGNN':
                ModelClass = rEGNNConvLayer
            else:
                ModelClass = crEGNNConvLayer  # Highly recommended underlying solver
        else:
            raise ValueError(f"Unsupported model variant for SC-EGNN: {egnn_engine}")
        
        edge_attr_dim = kwargs.get('edge_attr_dim', input_dim)
        edge_attr_dim = input_dim if edge_attr_dim == 0 else edge_attr_dim

        # Parameters for node model
        node_kwargs = kwargs.copy()
        node_kwargs['edge_update']   = True 
        node_kwargs['edge_attr_dim'] = edge_attr_dim
        node_kwargs['coords_update'] = True
        node_kwargs['edge_update']   = True
        
        # Parameters for edge model
        edge_kwargs = kwargs.copy()
        edge_kwargs['edge_attr_dim'] = input_dim # 线图的边特征 = 共享中心原子的特征
        edge_kwargs['coords_update'] = False     # 线图的中点坐标绝对不能移动
        edge_kwargs['edge_update']   = False       # 线图不需要输出二阶边特征

        # ==========================================================
        # Step 1: Node Model (Analogous to computing electron density)
        # ==========================================================
        self.node_model = ModelClass(
            input_dim=input_dim, 
            output_dim=output_dim,
            **node_kwargs
        )

        # ==========================================================
        # Step 2: Edge Interaction Model (Analogous to computing the effective Fock matrix)
        # ==========================================================
        self.edge_model = ModelClass(
            input_dim=edge_attr_dim,     # Make sure edge_attr_dim is not 0
            output_dim=output_dim, 
            **edge_kwargs
        )

    def forward(self, batch):
        # Safeguard: SC-EGNN strictly relies on line graph topology
        if not hasattr(batch, 'line_edge_index'):
            raise RuntimeError(
                "SC-EGNN requires line graph topology! "
                "Ensure 'append_line_graph_topology(batch)' is called before entering the GPSModel."
            )

        # -----------------------------------------------------------
        # [SCF Phase 1]: Node Evolution -> Edges (Node to Node)
        # -----------------------------------------------------------
        batch = self.node_model(batch)
        
        # -----------------------------------------------------------
        # [SCF Phase 2]: Construct the Line Graph Potential Space
        # -----------------------------------------------------------
        # 1. Evolved edge features from the node-level graph
        line_x = batch.edge_attr 
        
        # 2. Edge coordinates = Midpoints of real chemical bonds
        row, col = batch.edge_index
        line_pos = (batch.pos[row] + batch.pos[col]) / 2.0
        
        L_E1, L_E2 = batch.line_edge_index[0], batch.line_edge_index[1]
        
        # Get atomic IDs for E1
        u1, v1 = batch.edge_index[0, L_E1], batch.edge_index[1, L_E1]
        # Get atomic IDs for E2
        u2, v2 = batch.edge_index[0, L_E2], batch.edge_index[1, L_E2]
        
        # Get the edge for line graph which is the shared node between E1 and E2.
        shared_node_idx = torch.where((u1 == u2) | (u1 == v2), u1, v1)
        
        # Get the node features of the shared node as the edge attributes for the line graph
        line_edge_attr = batch.x[shared_node_idx] 

        # 3. Construct a lightweight dummy namespace to bypass the underlying model's attribute checks
        line_batch = Data(
            x=line_x, 
            edge_index=batch.line_edge_index, 
            pos=line_pos, 
            edge_attr=line_edge_attr,
        )
        if hasattr(batch, 'batch') and batch.batch is not None:
            line_batch.batch = batch.batch[batch.edge_index[0]]
        
        # -----------------------------------------------------------
        # [SCF Phase 3]: Edge Interaction Evolution (Edge to Edge)
        # -----------------------------------------------------------
        line_batch = self.edge_model(line_batch)
        
        # -----------------------------------------------------------
        # [SCF Phase 4]: Self-Consistent Feedback
        # -----------------------------------------------------------
        
        batch.edge_attr = line_batch.x
        
        return batch

class GatedEGNNConvLayer(EGNNConvLayer):
    """
    Gated variant of EGNNConvLayer.
    - Strictly reuses the parent EGNN's edge_model to compute base messages.
    - Strictly reuses the parent EGNN's coord_model to update coordinates.
    - Only overrides the aggregate function to implement GatedGCN-style 
      weighted normalized aggregation.
    """
    def __init__(self, input_dim, output_dim, **kwargs):
        # Force disable the parent's scalar attention, 
        # as we are utilizing a high-dimensional vector gate instead.
        kwargs['attention'] = False 
        super().__init__(input_dim=input_dim, output_dim=output_dim, **kwargs)

        # Initialize RBF function
        self.n_rbf = 128
        self.rbf_fn = GaussianRBF(start=0.0, stop=6.0, n_gaussians=self.n_rbf)
        
        # Add a Gate MLP to generate a high-dimensional mask 
        # based on the raw edge_model output.
        self.gate_mlp = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.Sigmoid()
        )

        input_edge = input_dim * 2 + self.n_rbf 
        
        self.edge_mlp = nn.Sequential(
            nn.Linear(input_edge + self.edge_attr_dim, output_dim),
            self.act(),
            nn.Linear(output_dim, output_dim),
            self.act()
        )

    def forward(self, batch):
        if self.edge_attr_dim == 0: 
            h, edge_index, coord, edge_attr = batch.x, batch.edge_index, batch.pos, None
        else: 
            h, edge_index, coord, edge_attr = batch.x, batch.edge_index, batch.pos, batch.edge_attr

        row, col = edge_index
        
        # 1. Inherit EGNN's radial and coordinate difference computation
        radial, coord_diff = self.coord2radial(edge_index, coord)

        dist = torch.sqrt(radial.clamp_min(self.epsilon))
        radial = self.rbf_fn(dist) #[E, num_rbf]
        
        # 2. Inherit EGNN's edge_model to compute ungated base edge features
        edge_feat_ungated = self.edge_model(h[row], h[col], radial, edge_attr)
        
        # 3. Compute the gating mask and modulate the edge features
        gate = self.gate_mlp(edge_feat_ungated)
        edge_feat_gated = edge_feat_ungated * gate
        
        # 4. Inherit EGNN's coordinate update logic (using gated messages)
        if self.coords_update:
            coord = self.coord_model(coord, edge_index, coord_diff, edge_feat_gated)
        
        # 5. Concatenate [message, gate] and pass to the propagate function 
        # for normalized aggregation
        combined_feat = torch.cat([edge_feat_gated, gate], dim=-1)
        h_out = self.propagate(edge_index, h=h, edge_feat=combined_feat)
        
        if self.residual:
            h_out = h + h_out
            edge_feat_gated += edge_attr

        batch.x = h_out
        batch.pos = coord
        if self.edge_update:
            batch.edge_attr = edge_feat_gated
        return batch

    def message(self, h_i, h_j, edge_feat):
        # edge_feat is already the combined_feat, pass it directly to aggregate
        return edge_feat

    def aggregate(self, inputs, index, dim_size=None):
        """
        GatedGCN-style aggregation: sum(msg * gate) / (sum(gate) + eps)
        Note: The input 'msg' is already the gated_msg (msg * gate).
        """
        gated_msg, gate = inputs.chunk(2, dim=-1)
        
        numerator = scatter(gated_msg, index, dim=self.node_dim, dim_size=dim_size, reduce='sum')
        denominator = scatter(gate, index, dim=self.node_dim, dim_size=dim_size, reduce='sum')
        
        return numerator / (denominator + 1e-6)

class GatedSEGNNConvLayer(SEGNNConvLayer):
    """
    Gated variant of SEGNNConvLayer.
    - Strictly reuses all geometric interaction (SE) logic from the parent SEGNN.
    - Adopts GatedGCN-style aggregation to prevent signal explosion in long-range graphs.
    """
    def __init__(self, input_dim, output_dim, dim_se=16, **kwargs):
        # Force disable scalar attention
        kwargs['attention'] = False 
        # The parent SEGNNConvLayer automatically handles the extraction of 'se_type'
        # and the initialization of 'se_proj' and 'edge_mlp'.
        super().__init__(input_dim=input_dim, output_dim=output_dim, **kwargs)
        
        # Gate MLP to generate the modulation mask
        self.gate_mlp = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.Sigmoid()
        )

    def forward(self, batch):
        if self.edge_attr_dim == 0: 
            h, edge_index, coord, edge_attr = batch.x, batch.edge_index, batch.pos, None
        else: 
            h, edge_index, coord, edge_attr = batch.x, batch.edge_index, batch.pos, batch.edge_attr

        h_se = batch.x_se
        if h_se.dim() == 3:
            h_se = h_se.squeeze(-1)
        
        row, col = edge_index
        
        # 1. Geometry and Coordinate computation
        radial, coord_diff = self.coord2radial(edge_index, coord)
        se_feat = self.se2feat(edge_index, h_se, type=self.se_type)
        
        # 2. Reuse parent's edge_model, which internally handles se_proj and edge_mlp perfectly
        edge_feat_ungated = self.edge_model(h[row], h[col], radial, edge_attr, se_feat)
        
        # 3. Compute Gate and modulate message
        gate = self.gate_mlp(edge_feat_ungated)
        edge_feat_gated = edge_feat_ungated * gate
        
        # 4. Equivariant coordinate update & Dynamic SE refresh
        if self.coords_update:
            coord = self.coord_model(coord, edge_index, coord_diff, edge_feat_gated)
            geom_se = self.get_geom_SE(coord, edge_index)
            batch.x_se = geom_se
        else:
            coord = coord
        
        # 5. Concatenate features for normalized aggregation
        combined_feat = torch.cat([edge_feat_gated, gate], dim=-1)
        h_out = self.propagate(edge_index, h=h, edge_feat=combined_feat)
        
        if self.residual:
            h_out = h + h_out
            edge_feat_gated += edge_attr

        batch.x = h_out
        batch.pos = coord
        if self.edge_update:
            batch.edge_attr = edge_feat_gated
        return batch

    def message(self, h_i, h_j, edge_feat):
        # Directly bypass edge_feat to the aggregation phase
        return edge_feat

    def aggregate(self, inputs, index, dim_size=None):
        """
        GatedGCN-style weighted mean aggregation.
        """
        gated_msg, gate = inputs.chunk(2, dim=-1)
        
        numerator = scatter(gated_msg, index, dim=self.node_dim, dim_size=dim_size, reduce='sum')
        denominator = scatter(gate, index, dim=self.node_dim, dim_size=dim_size, reduce='sum')
        
        return numerator / (denominator + 1e-6)

