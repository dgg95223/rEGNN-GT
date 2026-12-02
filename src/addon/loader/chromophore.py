import re
import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset
from rdkit import Chem  
import glob, os, logging
from tqdm import tqdm

from torch_geometric.utils import one_hot, scatter
from rdkit.Chem import rdDetermineBonds as db
from addon.loader.utils import Graph_builder

def parse_chromophore_gs_npy(npy_roots):
    '''
    get ground state properties from chromophore npy files, keyword: gs
    '''
    # load npy
    npy_paths = glob.glob(npy_roots)
    key_list = ['atom_coord','atom_sym','E_homo','E_lumo','gs_energy','atom_char','mol_smile','atom_num']
    chromo = {}
    for ipath, path in enumerate(tqdm(npy_paths)):
        
        # Extract molecular tag from filename
        tag = [j for j in re.split(' |\.|/', path) if  j][-2]
        mol_data = np.load(path, allow_pickle=True).item()[tag]
        chromo[tag] = {k: {} for k in key_list}
        
        # Append data dictionaries
        for key in key_list:
            chromo[tag][key] = mol_data[key]
    
    return chromo


def parse_chromophore_gs_es_npy(npy_roots):
    '''
    get ground and excited state properties from chromophore npy files, keyword: gs_es
    '''
    # load npy
    npy_paths = glob.glob(npy_roots)
    key_list = ['atom_coord','atom_sym','E_homo','E_lumo','gs_energy','atom_char','mol_smile','atom_num', 'S1', 'T1']
    chromo = {}
    for ipath, path in enumerate(tqdm(npy_paths,desc='Reading chromophore npy files')):
        
        # Extract molecular tag from filename
        tag = [j for j in re.split(' |\.|/', path) if  j][-2]
        mol_data = np.load(path, allow_pickle=True).item()[tag]
        chromo[tag] = {k: {} for k in key_list}
        
        # Append data dictionaries
        for key in key_list:
            chromo[tag][key] = mol_data[key]
    
    return chromo

ATOM_TYPES = {
    'C': 6,   
    'N': 7,   
    'O': 8,   
    'F': 9,   
    'H': 1,   
}

BOND_TYPES = {
    Chem.rdchem.BondType.SINGLE: 0,   # single -> index 0
    Chem.rdchem.BondType.DOUBLE: 1,   # double -> index 1
    Chem.rdchem.BondType.TRIPLE: 2,   # triple -> index 2
    Chem.rdchem.BondType.AROMATIC: 3, # aromatic -> index 3
    # Note: unkown bond type will be asigned to single bond
}

'''
============================================================
Customized Chromophore class (beased on PyG's QM9 implementation)
============================================================
'''

class Chromophore(InMemoryDataset):
    '''
    This class includes the construction of a dataset of 
    organic chromophores, two subsets are included:
    MolPackL: DOI: 10.1021/jacs.4c08132
    and 
    Ocelot chromophore v1: DOI: 10.1039/d2sc04676h

    The overlap between two dataset has been removed.
    '''
    def __init__(self, root='./datasets/chromophore/',\
                 transform=None, pre_transform=None, \
                 pre_filter=None, force_reload=False, \
                 encoding='one-hot', mol_prop_type='gs_es',\
                 subset='total'):
        '''
        Args:
            encoding:       type of encoding, option: 'one-hot' and 'raw'
            mol_prop_type:  type of molecular properties, option: 'gs_es'
            subset:         name of subset, option: 'total'   : MolPackL + Ocelot
                                                    'molpackl': MolPackL
                                                    'ocelot'  : Ocelot chromophore v1

        '''
        self.encoding          = encoding # not used
        self.prop_type         = mol_prop_type
        self.ATOM_TYPES        = {'H': 0, 'C': 1, 'N': 2, 'O': 3, 'F': 4}  # for one-hot
        if subset not in ['total', 'molpackl', 'ocelot']:
            print(f'Specified subset is {subset} which is not available, use both of molpackl and ocelot instead.')
            subset = 'total'
        else:
            pass
        self.subset            = subset
    
        if mol_prop_type == 'gs':
            self.key_list = ['atom_coord','atom_sym','atom_char','E_homo','E_lumo','gs_energy','mol_smile','atom_num']
        elif mol_prop_type == 'gs_es':
            self.key_list = ['atom_coord','atom_sym','atom_char','E_homo','E_lumo','gs_energy','mol_smile','atom_num']
        super().__init__(root, transform, pre_transform, pre_filter, force_reload=force_reload)
        # self._processed = True
        self.load(self.processed_paths[0])
        
    @property
    def raw_file_names(self):
        if self.subset == 'total':
            return ['*/*npy']  
        if self.subset == 'molpackl':
            return ['molpackl/*npy']  
        if self.subset == 'ocelot':
            return ['ocelot/*npy']  

    @property
    def processed_file_names(self):
        return ['data.pt']
    
    def mean(self, target: int) -> float:
        y = torch.cat([self.get(i).y for i in range(len(self))], dim=0)
        return float(y[:, target].mean())

    def std(self, target: int) -> float:
        y = torch.cat([self.get(i).y for i in range(len(self))], dim=0)
        return float(y[:, target].std())
    
    def parse_chromophore_npy(self, npy_root, prop_type='gs'):
            """Parse chromophore data from numpy files"""
            if prop_type == 'gs':
                return parse_chromophore_gs_npy(npy_root)
            elif prop_type == 'gs_es':
                return parse_chromophore_gs_es_npy(npy_root)
        
    def process(self):

        '''
        Import dependencies: RD-kit
        '''
        try:
            from rdkit import Chem, RDLogger
            from rdkit.Chem.rdchem import BondType as BT
            from rdkit.Chem.rdchem import HybridizationType
            RDLogger.DisableLog('rdApp.*')  # type: ignore
            WITH_RDKIT = True

        except ImportError:
            WITH_RDKIT = False

        '''
        When there is no RDKIT installed, the following code will be excecuted
        '''
        if not WITH_RDKIT:
            print(("Using a pre-processed version of the dataset. Please "
                   "install 'rdkit' to alternatively process the raw data."),
                  file=sys.stderr)

        #     data_list = torch.load(self.raw_paths[0])
        #     data_list = [Data(**data_dict) for data_dict in data_list]

        #     if self.pre_filter is not None:
        #         data_list = [d for d in data_list if self.pre_filter(d)]

        #     if self.pre_transform is not None:
        #         data_list = [self.pre_transform(d) for d in data_list]

        #     self.save(data_list, self.processed_paths[0])
        #     return

        # ATOM_TYPES_ = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9} # for atomic number

        bonds = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2, BT.AROMATIC: 3}

        '''
        Loading atomic properties
        '''

        print(self.raw_paths)
        prop_type       = self.prop_type
        chromo_data     = self.parse_chromophore_npy(self.raw_paths[0],prop_type=prop_type)
        tags            = [i for i in list(chromo_data.keys())]
        
        es_key_list = ['es_pairs', 'es_energy_ev', 'es_tot_energy', 'es_multi', 'es_osci_str']

        '''
        Loading molecular properties to construct y
        '''        

        y = {}
        for i in tags:
            try: # For gs_es type of properties
                mol_props = [
                    chromo_data[i]['E_homo'],
                    chromo_data[i]['E_lumo'], 
                    chromo_data[i]['gs_energy'],
                    chromo_data[i]['S1']['es_tot_energy'],
                    chromo_data[i]['T1']['es_tot_energy'],
                    chromo_data[i]['S1']['es_energy_ev'],
                    chromo_data[i]['T1']['es_energy_ev']
                ]
                y[i] = torch.tensor(mol_props, dtype=torch.float)
            except:
                raise ValueError(f'Error occurs when reading ES properties for molecule {i}, please check npy files.')
        '''
        Starting building molecular graph
        '''
        data_list = []
        for ii, tag in enumerate(tqdm(tags, desc='Constructing graphs')):
            name = tag

            N   = chromo_data[tag]['atom_num']
            pos = chromo_data[tag]['atom_coord']
            atomic_number = [ATOM_TYPES[i] for i in chromo_data[tag]['atom_sym']]

            pos = torch.tensor(pos, dtype=torch.float)

            type_idx = [self.ATOM_TYPES[i] for i in chromo_data[tag]['atom_sym']]    
            atomic_charge = [j for j in chromo_data[tag]['atom_char'].values()]  # add atomic charge
       
            z = torch.tensor(atomic_number, dtype=torch.long)

            '''
            Only use atomic types as the node feature
            '''
            x = torch.tensor(type_idx).to(torch.long).view(-1,1)

            smiles = chromo_data[tag]['mol_smile']
            bonds = Graph_builder()
            try:
                edge_index, edge_attr = bonds.build_graph(pos,z,smiles,ii)
            except:
                logging.warning(f'[idx: {ii}]Warning: RDKit failed to assign bond orders from template. Stop building graph.')                
                continue # skip if both of ob and rd fail on building edges

            data = Data(
                x=x,
                z=z,
                pos=pos,
                edge_index=edge_index,
                smiles=smiles,
                edge_attr=edge_attr, # use edge_type here instead of one-hot encoding
                y=y[tag].unsqueeze(0),
                name=name,
                idx=ii,
            )

            if self.pre_filter is not None and not self.pre_filter(data):
                continue
            if self.pre_transform is not None:
                data = self.pre_transform(data)

            data_list.append(data)

        self.save(data_list, self.processed_paths[0])

    