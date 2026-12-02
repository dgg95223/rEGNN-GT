from torch_geometric.graphgym.register import register_config
from yacs.config import CfgNode as CN

@register_config('generate')
def generate_cfg(cfg):
    '''
    Generation config options
    Currently, the following properties are supported:
        QM9 dataset:
            E_HOMO                      -- HOMO energy
            E_LUMO                      -- LUMO energy
            E_Gap = E_HOMO - E_LUMO
        QM9_extend dataset:
            E_HOMO
            E_LUMO
            E_GS  in the form of averged atomization energy)
            E_S1  in the form of averged atomization energy)
            E_T1 (in the form of averged atomization energy)
            E_ES1 (Excitation energy of S1 state)
            E_ET1 (Excitation energy of T1 state)
    '''
    cfg.generate = CN()
    # Number of molecules to be generated
    cfg.generate.n_molecules = 5
    # Indice of targets to be generated
    cfg.generate.target_indices = [0,1]
    # Value of targets in eV
    cfg.generate.target_values = [-5, 1]
    # Maximum number of atoms
    cfg.generate.max_size = 20
    # Minimum number of atoms
    cfg.generate.min_size = 5
    # Elements involved in the dataset
    cfg.generate.atom_types = ['H','C','N','O','F']
    # Maximum iterations for generation
    cfg.generate.max_iter = 500
    # Thresh for stop iteration
    cfg.generate.stop_thresh = 0.01
    # Weight of loss function
    cfg.generate.w_property = 1.0
    cfg.generate.w_entropy = 0.01
    cfg.generate.w_repulsion = 0.5  # 
    # Minimum interatomic distance
    cfg.generate.min_bond_length = 0.97  # bond length of O-H triple bond
    # Maximum 
    cfg.generate.max_attemps_factor = 10