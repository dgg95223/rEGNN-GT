from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.transforms.line_graph import LineGraph
from torch_geometric.data import Data
from torch_geometric.nn import LayerNorm, radius_graph
from functools import partial
import math
from numbers import Integral, Real


class GaussianRBF(nn.Module):
    """
    Mapping distance to gaussian type RBF
    """
    def __init__(self, start=0.0, stop=6.0, n_gaussians=32):
        super().__init__()
        offset = torch.linspace(start, stop, n_gaussians)
        
        self.coeff = -0.5 / ((stop - start) / (n_gaussians - 1))**2
        self.register_buffer('offset', offset)

    def forward(self, dist):
        # dist: [E, 1]
        dist = dist.view(-1, 1) - self.offset.view(1, -1)
        return torch.exp(self.coeff * torch.pow(dist, 2))

RS_NORM_TYPES = ('none', 'post_bn', 'post_ln', 'pre_rms', 'pre_joint_rms')

class RSNorm(nn.Module):
    """Normalize a shell block's input or output at the caller's chosen position.

    RMS accepts a node feature tensor. For graph LayerNorm, pass the batch
    vector. A mask restricts statistics and outputs to active shell nodes.
    """
    def __init__(self, dim_h, norm_type, eps, bn_momentum=0.1):
        super().__init__()
        if norm_type not in RS_NORM_TYPES:
            raise ValueError(f'Unknown RS norm_type: {norm_type}')
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError('RS norm eps must be finite and positive.')
        self.dim_h = dim_h
        self.norm_type = norm_type
        self.is_pre_norm = norm_type in ('pre_rms', 'pre_joint_rms')
        self.eps = eps
        if norm_type == 'post_bn':
            self.norm = nn.BatchNorm1d(dim_h, eps=eps, momentum=bn_momentum)
        elif norm_type == 'post_ln':
            self.norm = LayerNorm(dim_h, eps=eps, mode='graph')

    def _rms(self, x):
        """Normalize [N, Kn] or [N, n] without affine parameters."""
        values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        if self.norm_type == 'pre_rms':
            values = values.unflatten(-1, (-1, self.dim_h))
        # Factor out the largest magnitude before squaring. The scale cancels
        # algebraically in x / sqrt(mean(x^2) + eps), including its gradient.
        scale = values.detach().abs().amax(dim=-1, keepdim=True)
        scale = scale.clamp_min(math.sqrt(self.eps))
        unit = values / scale
        floor = torch.full_like(scale, math.sqrt(self.eps)) / scale
        out = unit * (unit.square().mean(dim=-1, keepdim=True)
                      + floor.square()).rsqrt()
        return out.reshape_as(x).to(x.dtype)

    def forward(self, x, batch=None, mask=None):
        if self.norm_type == 'none':
            return x if mask is None else x.masked_fill(~mask[:, None], 0)

        active = x if mask is None else x[mask]
        if self.is_pre_norm:
            active = self._rms(active)
        elif self.norm_type == 'post_bn':
            if self.training and active.size(0) <= 1:
                # The unbiased running variance requires at least two nodes.
                active = F.batch_norm(active, self.norm.running_mean,
                                      self.norm.running_var, self.norm.weight,
                                      self.norm.bias, training=False, eps=self.eps)
            else:
                active = self.norm(active)
        elif active.size(0):
            if batch is None:
                graph = torch.zeros(active.size(0), dtype=torch.long, device=x.device)
            else:
                graph = batch if mask is None else batch[mask]
            values = active
            if active.dtype in (torch.float16, torch.bfloat16):
                values = active.float()
            active = self.norm(values, graph).to(x.dtype)
        else:
            # Empty graphs have no statistics. Keep affine parameters in the
            # autograd graph even on ranks with no active nodes.
            active = (active * self.norm.weight + self.norm.bias).to(x.dtype)

        if mask is None:
            return active
        out = torch.zeros_like(x)
        out[mask] = active
        return out


def to_fc_graph(dataset, attr_type='topo', radius=None):
    """
    Optimized function to convert topological graphs to fully connected graphs
    
    Args:
        dataset: A PyG dataset object
        attr_type: Type of edge attributes to use ('topo' or 'zeros') 
                  'topo' uses original edge attributes for original edges and asigns identifier '4' to new edges,
                  'zeros' sets all edge attributes to zero.
    
    Returns:
        Dataset with fully connected graphs

    Note: only work with 1-D edge_attr 2025/9/11
    """

    results = []
    desc = 'Generating FC graphs' if radius is None else f'Generating radius graphs (r={radius})'
    for igraph in tqdm(range(len(dataset)), desc=desc):
        result = to_fc_graph_single(igraph, dataset[igraph], dataset[igraph].num_nodes, attr_type=attr_type, radius=radius)

        results.append(result)
    
    # Calculate total number of edges
    total_edges = sum(result[3] for result in results)
    
    # Initialize edge index and attributes tensors
    fc_edge_index = torch.zeros((2, total_edges), dtype=torch.long)
    
    # Determine edge attribute dimension from the first result
    edge_attr_dim = 1 if len(results[0][2].shape) == 1 else results[0][2].shape[0]
    
    if edge_attr_dim > 1:
        fc_edge_attrs = torch.zeros((edge_attr_dim, total_edges), dtype=results[0][2].dtype)
    else:
        fc_edge_attrs = torch.zeros(total_edges, dtype=results[0][2].dtype)
    
    # Create new slices
    new_slices = {'edge_index': [0], 'edge_attr': [0]}
    current_idx = 0
    
    # Combine results from all graphs
    for idx, edge_index, edge_attr, n_edges in results:
        edge_count = edge_index.shape[1]
        
        # Add edge index to global tensor
        fc_edge_index[:, current_idx:current_idx+edge_count] = edge_index
        
        # Add edge attributes to global tensor
        if edge_attr_dim > 1:
            fc_edge_attrs[:, current_idx:current_idx+edge_count] = edge_attr
        else:
            fc_edge_attrs[current_idx:current_idx+edge_count] = edge_attr
        
        # Update current index and slices
        current_idx += edge_count
        new_slices['edge_index'].append(current_idx)
        new_slices['edge_attr'].append(current_idx)
    
    # Update dataset
    dataset.data.edge_index = fc_edge_index
    dataset.data.edge_attr = fc_edge_attrs
    dataset.slices['edge_index'] = torch.tensor(new_slices['edge_index'], dtype=torch.long)
    dataset.slices['edge_attr'] = torch.tensor(new_slices['edge_attr'], dtype=torch.long)
                            
    return dataset

def to_fc_graph_single(igraph, graph, n_nodes, attr_type='topo', radius=None):
    """
    Generate FC/radius graph for a single graph instance
    
    Args:
        igraph: Index of the graph
        graph: A PyG data object
        attr_type: Type of edge attributes to use ('topo' or 'zeros') 
                  'topo' uses original edge attributes for original edges and asigns identifier '4' to new edges,
                  'zeros' sets all edge attributes to zero.
        n_nodes: Number of nodes in the graph
        radius: If specified, generate radius graph instead of fully connected graph.
        
    Returns:
        Tuple of (graph_index, edge_index, n_edges)
    """

    topo_index = graph.edge_index
    topo_attr = graph.edge_attr

    if radius is not None:
        # Generate radius graph
        from torch_geometric.nn import radius_graph
        radius_indice = radius_graph(graph.pos, r=radius, max_num_neighbors=64)
    else:
        radius_indice = torch.empty((2,0), dtype=torch.long)

    if attr_type == 'topo':
        if radius is None: # fully connected graph
            fc_graph = torch.ones(n_nodes, n_nodes, dtype=torch.long) * 4
        else: # radius graph
            fc_graph = torch.ones(n_nodes, n_nodes, dtype=torch.long) * 5
            fc_graph[radius_indice[0], radius_indice[1]] = 4
        fc_graph[topo_index[0], topo_index[1]] = topo_attr
    elif attr_type =='zeros':
        fc_graph = torch.zeros(n_nodes, n_nodes, dtype=torch.long)
        if radius is not None: # radius graph
            fc_graph[radius_indice[0], radius_indice[1]] = torch.ones(radius_indice.shape[1], dtype=torch.long)
    else:
        raise ValueError('Specified attr_type not implemented yet, use zeros or topo.')
    
    # Remove diag elements (exclude self ring)
    if radius is not None:
        fc_indice = radius_indice
    else:
        diag_mask = torch.eye(n_nodes,dtype=torch.bool)
        fc_indice = torch.nonzero(~diag_mask).T
    fc_attr = fc_graph[fc_indice[0], fc_indice[1]]

    n_edges = fc_indice.shape[1]

    return igraph, fc_indice, fc_attr, n_edges

def to_line_graph(batch):
    """
    Transform the node-level graph to an edge-level line graph, 
    where each node in the line graph corresponds to an edge in the original graph.
    The edge_index of the line graph is stored in batch.line_edge_index.
    """
    if hasattr(batch, 'line_edge_index') and batch.line_edge_index is not None:
        return batch

    # 1. build a dummy data object
    line_data = Data(
        edge_index=batch.edge_index, 
        num_nodes=batch.num_nodes
    )
    
    # 2. transform to line graph
    transform = LineGraph(force_directed=False)
    line_data = transform(line_data)
    
    # 3. store the line graph edge index in batch
    batch.line_edge_index = line_data.edge_index
    
    return batch
def radius_shells(boundaries):
    if not isinstance(boundaries, (tuple, list)) or len(boundaries) < 2:
        raise ValueError('RS graphs require dataset.radius with at least two cutoffs.')
    if any(not isinstance(r, Real) or isinstance(r, bool) or
           not math.isfinite(r) or r <= 0 for r in boundaries):
        raise ValueError('RS cutoffs must be finite positive numbers.')
    if any(a >= b for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError('RS cutoffs must be strictly increasing.')
    return tuple(float(r) for r in boundaries)


def _rs_edge_attr(data, edge_index, attr_type):
    """Match directed topology keys to radius edges using sparse storage."""
    if attr_type == 'zeros':
        return edge_index.new_zeros(edge_index.size(1))
    if attr_type != 'topo':
        raise ValueError("RS attr_type must be 'topo' or 'zeros'.")

    bonds, types = data.edge_index, data.edge_attr
    if (bonds is None or bonds.dtype != torch.long or bonds.ndim != 2
            or bonds.size(0) != 2 or bonds.device != edge_index.device):
        raise ValueError('Expected a CPU long edge_index with shape [2, E].')
    if (types is None or types.ndim != 1 or types.numel() != bonds.size(1)
            or types.device != bonds.device):
        raise ValueError('Expected one scalar edge_attr per directed bond.')
    if types.is_complex() or (types.is_floating_point() and
            (not types.isfinite().all() or not torch.equal(types, types.trunc()))):
        raise ValueError('Bond types must be nonnegative integer codes.')
    types = types.long()
    if (types < 0).any():
        raise ValueError('Bond types must be nonnegative integer codes.')

    attrs = edge_index.new_full((edge_index.size(1),), 4)
    if bonds.size(1) == 0:
        return attrs
    n = data.num_nodes
    if bonds.min() < 0 or bonds.max() >= n:
        raise ValueError('Topology must use local node indices in [0, num_nodes).')
    keys, order = (bonds[0] * n + bonds[1]).sort()
    types = types[order]
    if ((keys[1:] == keys[:-1]) & (types[1:] != types[:-1])).any():
        raise ValueError('Conflicting bond types for the same directed edge.')
    query = edge_index[0] * n + edge_index[1]
    match = torch.searchsorted(keys, query).clamp_max(keys.numel() - 1)
    found = keys[match] == query
    attrs[found] = types[match[found]]
    return attrs


def _rs_limit_neighbors(edge_index, distance, indices, n, cap, k, outer):
    """Keep nearest incoming edges, breaking cutoff ties by local source id."""
    if cap <= 0 or indices.numel() <= cap:
        return indices
    source, target = edge_index[:, indices]
    counts = torch.bincount(target, minlength=n)
    if counts.max() <= cap:
        return indices
    if not outer:
        raise RuntimeError(f'RS shell {k} has incoming degree {int(counts.max())}, '
                           f'exceeding max_neighbors={cap}. Only the outermost '
                           'shell may be truncated.')
    order = torch.argsort(source)
    order = order[torch.argsort(distance[indices[order]], stable=True)]
    order = order[torch.argsort(target[order], stable=True)]
    start = counts.cumsum(0) - counts
    rank = torch.arange(order.numel()) - start[target[order]]
    return indices[order[rank < cap]]


def to_rs_graph_single(data, boundaries, attr_type='topo', max_neighbors=64):
    """Attach disjoint, right-closed shells to one local CPU molecule."""
    boundaries = radius_shells(boundaries)
    if isinstance(max_neighbors, bool) or not isinstance(max_neighbors, Integral):
        raise ValueError('max_neighbors must be an integer (<= 0 disables the cap).')
    batch = getattr(data, 'batch', None)
    if batch is not None and batch.numel() and batch.min() != batch.max():
        raise ValueError('RS preprocessing accepts one molecule at a time.')
    pos = data.pos
    if (pos is None or pos.device.type != 'cpu' or not pos.is_floating_point()
            or pos.shape != (data.num_nodes, 3) or not pos.isfinite().all()):
        raise ValueError('Expected finite CPU coordinates with shape [num_nodes, 3].')

    # Use the same precision for candidate generation and final membership.
    # The radius backend may exclude equality; bucketize enforces exact bounds.
    pos = pos.detach().double()
    n = pos.size(0)
    if n > 1:
        search_radius = boundaries[-1] * (1 + 8 * torch.finfo(pos.dtype).eps)
        edge_index = radius_graph(pos, r=search_radius, loop=False,
                                  max_num_neighbors=n, flow='source_to_target')
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    source, target = edge_index
    distance = (pos[source] - pos[target]).norm(dim=-1)
    shell = torch.bucketize(distance, pos.new_tensor(boundaries), right=False)
    attrs = _rs_edge_attr(data, edge_index, attr_type)

    for k in range(len(boundaries)):
        indices = (shell == k).nonzero(as_tuple=True)[0]
        indices = _rs_limit_neighbors(edge_index, distance, indices, n,
                                      max_neighbors, k, k == len(boundaries) - 1)
        edges = edge_index[:, indices]
        mask = torch.zeros(n, dtype=torch.bool)
        mask[edges[1]] = True
        setattr(data, f'edge_index_{k}', edges)
        setattr(data, f'edge_attr_{k}', attrs[indices])
        setattr(data, f'node_mask_{k}', mask)
    return data


def to_rs_graph(dataset, boundaries, attr_type='topo', max_neighbors=64):
    """Precompute all shells once per load, preserving topology and local ids."""
    from graphgps.transform.transforms import pre_transform_in_memory

    boundaries = radius_shells(boundaries)
    # GPS calls dataset.get(i) directly. Materialize a view in its own order.
    dataset._data_list = None
    if dataset._indices is not None:
        dataset = dataset.copy()
    if len(dataset):
        transform = partial(to_rs_graph_single, boundaries=boundaries,
                            attr_type=attr_type, max_neighbors=max_neighbors)
        pre_transform_in_memory(dataset, transform, show_progress=True)
        dataset._data_list = None
    return dataset
