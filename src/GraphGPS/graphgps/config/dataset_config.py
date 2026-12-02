from torch_geometric.graphgym.register import register_config
from yacs.config import CfgNode as CN


@register_config('dataset_cfg')
def dataset_cfg(cfg):
    """Dataset-specific config options.
    """

    # The number of node types to expect in TypeDictNodeEncoder.
    cfg.dataset.node_encoder_num_types = 0

    # The number of edge types to expect in TypeDictEdgeEncoder.
    cfg.dataset.edge_encoder_num_types = 0

    # VOC/COCO Superpixels dataset version based on SLIC compactness parameter.
    cfg.dataset.slic_compactness = 10

    # infer-link parameters (e.g., edge prediction task)
    cfg.dataset.infer_link_label = "None"
    
    # Specify the desired targets for QM9 task
    cfg.dataset.target = [0,1,2] # a list consists of the indice of targets, 0 for E_HOMO, 1 for E_LUMO, 2 for E_L-H
    
    # Graph type (topological or fully-connected or radius)
    cfg.dataset.graph_type = 'topological'
    cfg.dataset.radius = None # if graph_type is set to 'radius', this value should be set with an appropriate value, typically 8~12 $\AA$.

    # Target normalization (necessary for multi-targets dataset)
    cfg.dataset.target_normalization = True

    # Dataset path of the pretrained model (usually used for transferability test)
    cfg.dataset.pretrained_dir = None
    cfg.dataset.subset = None
