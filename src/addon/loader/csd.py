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

def parse_csd_gs_npy(npy_roots):
    '''
    get ground state properties from csd npy files, keyword: gs
    '''
    # load npy
    npy_paths = glob.glob(npy_roots)
    key_list = ['atom_coord','atom_sym','E_homo','E_lumo','gs_energy','atom_char','mol_smiles','atom_num']
    csd = {}
    for ipath, path in enumerate(tqdm(npy_paths)):
        
        # Extract molecular tag from filename
        tag = [j for j in re.split(' |\.|/', path) if  j][-2]
        mol_data = np.load(path, allow_pickle=True).item()[tag]
        csd[tag] = {k: {} for k in key_list}
        
        # Append data dictionaries
        for key in key_list:
            csd[tag][key] = mol_data[key]
    
    return csd


def parse_csd_gs_es_npy(npy_roots):
    '''
    get ground and excited state properties from csd npy files, keyword: gs_es
    '''
    # load npy
    npy_paths = glob.glob(npy_roots)
    key_list = ['atom_coord','atom_sym','E_homo','E_lumo','gs_energy','atom_char','mol_smiles','atom_num', 'S1', 'T1']
    csd = {}
    for ipath, path in enumerate(tqdm(npy_paths,desc='Reading csd npy files')):
        
        # Extract molecular tag from filename
        tag = [j for j in re.split(' |\.|/', path) if  j][-2]
        mol_data = np.load(path, allow_pickle=True).item()[tag]
        csd[tag] = {k: {} for k in key_list}
        
        # Append data dictionaries
        for key in key_list:
            csd[tag][key] = mol_data[key]
    
    return csd

ATOM_TYPES = {"H": 1, 
              "B": 5, 
              "C": 6, 
              "N": 7, 
              "O": 8, 
              "F": 9, 
              "Si": 14, 
              "P": 15, 
              "S": 16, 
              "Cl": 17, 
              "As": 33, 
              "Se": 34, 
              "Br": 35, 
              "I": 53}

BOND_TYPES = {
    Chem.rdchem.BondType.SINGLE: 0,   # single -> index 0
    Chem.rdchem.BondType.DOUBLE: 1,   # double -> index 1
    Chem.rdchem.BondType.TRIPLE: 2,   # triple -> index 2
    Chem.rdchem.BondType.AROMATIC: 3, # aromatic -> index 3
    # Note: unkown bond type will be asigned to single bond
}

'''
============================================================
Customized CSD class (beased on PyG's QM9 implementation)
============================================================
'''

class CSD(InMemoryDataset):
    '''
    This class includes the construction of Padula's CSD
    molecule, DOI: 10.1038/s41597-022-01142-7
    '''
    def __init__(self, root='./datasets/CSD/',\
                 transform=None, pre_transform=None, \
                 pre_filter=None, force_reload=False, \
                 encoding='one-hot', mol_prop_type='gs_es',\
                 subset='total'
                 ):
        '''
        Args:
            encoding:       type of encoding, option: 'one-hot' and 'raw'
            mol_prop_type:  type of molecular properties, option: 'gs_es'

        '''
        self.encoding          = encoding # not used
        self.prop_type         = mol_prop_type
        self.ATOM_TYPES        = {"H": 0, "B": 1, "C": 2, "N": 3, "O": 4, "F": 5, "Si": 6, "P": 7, "S": 8, "Cl": 9, "As": 10, "Se": 11, "Br": 12, "I": 13}

        self.subset            = subset # could be total or chonf
    
        if mol_prop_type == 'gs':
            self.key_list = ['atom_coord','atom_sym','atom_char','E_homo','E_lumo','gs_energy','mol_smiles','atom_num']
        elif mol_prop_type == 'gs_es':
            self.key_list = ['atom_coord','atom_sym','atom_char','E_homo','E_lumo','gs_energy','mol_smiles','atom_num']
        super().__init__(root, transform, pre_transform, pre_filter, force_reload=force_reload)
        # self._processed = True
        self.load(self.processed_paths[0])
        
    @property
    def raw_file_names(self):
        return ['*npy']  

    @property
    def processed_file_names(self):
        return [f'data_{self.subset}.pt']
    
    def mean(self, target: int) -> float:
        y = torch.cat([self.get(i).y for i in range(len(self))], dim=0)
        return float(y[:, target].mean())

    def std(self, target: int) -> float:
        y = torch.cat([self.get(i).y for i in range(len(self))], dim=0)
        return float(y[:, target].std())
    
    def parse_csd_npy(self, npy_root, prop_type='gs'):
            """Parse csd data from numpy files"""
            if prop_type == 'gs':
                return parse_csd_gs_npy(npy_root)
            elif prop_type == 'gs_es':
                return parse_csd_gs_es_npy(npy_root)
        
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
        csd_data        = self.parse_csd_npy(self.raw_paths[0],prop_type=prop_type)
        tags            = [i for i in list(csd_data.keys())]

        if self.subset == 'chonf':
            allowed = {'C', 'H', 'O', 'N', 'F'}
            tags = [t for t in tags
                    if set(csd_data[t]['atom_sym']).issubset(allowed)]
        
        # Remove molecules with negative excitation energies
        tags = [t for t in tags
                if csd_data[t]['S1']['es_energy_ev'] >= 0
                and csd_data[t]['T1']['es_energy_ev'] >= 0]
        
        es_key_list = ['es_pairs', 'es_energy_ev', 'es_tot_energy', 'es_s2', 'es_osci_str']

        '''
        Loading molecular properties to construct y
        '''        

        y = {}
        for i in tags:
            try: # For gs_es type of properties
                mol_props = [
                    csd_data[i]['E_homo'],
                    csd_data[i]['E_lumo'], 
                    csd_data[i]['gs_energy'],
                    csd_data[i]['S1']['es_tot_energy'],
                    csd_data[i]['T1']['es_tot_energy'],
                    csd_data[i]['S1']['es_energy_ev'],
                    csd_data[i]['T1']['es_energy_ev']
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

            N   = csd_data[tag]['atom_num']
            pos = csd_data[tag]['atom_coord']
            atomic_number = [ATOM_TYPES[i] for i in csd_data[tag]['atom_sym']]

            pos = torch.tensor(pos, dtype=torch.float)

            type_idx = [self.ATOM_TYPES[i] for i in csd_data[tag]['atom_sym']]    
            atomic_charge = [j for j in csd_data[tag]['atom_char'].values()]  # add atomic charge
       
            z = torch.tensor(atomic_number, dtype=torch.long)

            '''
            Only use atomic types as the node feature
            '''
            x = torch.tensor(type_idx).to(torch.long).view(-1,1)

            smiles = csd_data[tag]['mol_smiles']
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

    