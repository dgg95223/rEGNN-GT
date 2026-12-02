import re
import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset
from rdkit import Chem  
import glob, os
from tqdm import tqdm

from torch_geometric.utils import one_hot, scatter
from rdkit.Chem import rdDetermineBonds as db
from addon.loader.utils import Graph_builder

def parse_qm9_extend_gs_npy(npy_roots):
    '''
    get ground state properties from qm9_extend npy files, keyword: gs
    '''
    # load npy
    npy_paths = glob.glob(npy_roots)
    key_list = ['atom_coord','atom_sym','E_homo','E_lumo','gs_energy','atom_char','mol_smile','atom_num']
    qm9 = {}
    for ipath, path in enumerate(tqdm(npy_paths)):
        
        # Extract molecular tag from filename
        tag = [j for j in re.split(' |\.|/', path) if  j][-2]
        mol_data = np.load(path, allow_pickle=True).item()[tag]
        qm9[tag] = {k: {} for k in key_list}
        
        # Append data dictionaries
        for key in key_list:
            qm9[tag][key] = mol_data[key]
    
    return qm9


def parse_qm9_extend_gs_es_npy(npy_roots):
    '''
    get ground and excited state properties from qm9_extend npy files, keyword: gs_es
    '''
    # load npy
    npy_paths = glob.glob(npy_roots)
    key_list = ['atom_coord','atom_sym','E_homo','E_lumo','gs_energy','atom_char','mol_smile','atom_num', 'S1', 'T1']
    qm9 = {}
    for ipath, path in enumerate(tqdm(npy_paths,desc='Reading qm9 npy files')):
        
        # Extract molecular tag from filename
        tag = [j for j in re.split(' |\.|/', path) if  j][-2]
        mol_data = np.load(path, allow_pickle=True).item()[tag]
        qm9[tag] = {k: {} for k in key_list}
        
        # Append data dictionaries
        for key in key_list:
            qm9[tag][key] = mol_data[key]
    
    return qm9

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
Customized QM9 class (beased on PyG's QM9 implementation)
============================================================
'''

class QM9_extend(InMemoryDataset):
    def __init__(self, root='./datasets/qm9_extend/',\
                transform=None, pre_transform=None, \
                pre_filter=None, force_reload=False, \
                encoding='one-hot', mol_prop_type='gs_es'):
        self.encoding      = encoding # not used
        self.prop_type     = mol_prop_type
        self.ATOM_TYPES    = {'H': 0, 'C': 1, 'N': 2, 'O': 3, 'F': 4}  # for one-hot
    
        if mol_prop_type == 'gs':
            self.key_list = ['atom_coord','atom_sym','atom_char','E_homo','E_lumo','gs_energy','mol_smile','atom_num']
        elif mol_prop_type == 'gs_es':
            self.key_list = ['atom_coord','atom_sym','atom_char','E_homo','E_lumo','gs_energy','mol_smile','atom_num']
        super().__init__(root, transform, pre_transform, pre_filter, force_reload=force_reload)
        # self._processed = True
        self.load(self.processed_paths[0])
        

    @property
    def raw_file_names(self):
        # Modified: Match numpy files instead of original text files
        return ['*npy','uncharacterized.txt', 'gdb9.sdf']  # Path pattern for custom .npy files

    @property
    def processed_file_names(self):
        return ['data.pt']
    
    def mean(self, target: int) -> float:
        y = torch.cat([self.get(i).y for i in range(len(self))], dim=0)
        return float(y[:, target].mean())

    def std(self, target: int) -> float:
        y = torch.cat([self.get(i).y for i in range(len(self))], dim=0)
        return float(y[:, target].std())
    
    def parse_qm9_extend_npy(self, npy_root, prop_type='gs'):
            """Parse extended QM9 data from numpy files"""
            if prop_type == 'gs':
                return parse_qm9_extend_gs_npy(npy_root)
            elif prop_type == 'gs_es':
                return parse_qm9_extend_gs_es_npy(npy_root)
        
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
        prop_type    = self.prop_type
        qm9_data     = self.parse_qm9_extend_npy(self.raw_paths[0],prop_type=prop_type)
        tags         = [i for i in list(qm9_data.keys())]
        inpy_list    = np.array([int(i) for i in list(qm9_data.keys())]) 

        # for i in self.key_list:
        #     exec("%s = [qm9_data[j]['%s'] for j in tags]"%(i,i))
        # print(len(atom_syms))

        '''
        Loading list of molecules to be skipped due the inconsistance of SMILES
        '''
        with open(self.raw_paths[1], 'r') as f:
            skip =  np.array([x.split()[0]  for x in f.read().split('\n')[9:-2]], dtype=int)
        # skip2 = np.loadtxt(self.raw_paths[3], dtype=str)

        suppl = Chem.SDMolSupplier(self.raw_paths[2], removeHs=False, sanitize=False)
        es_key_list = ['es_pairs', 'es_energy_ev', 'es_tot_energy', 'es_multi', 'es_osci_str']

        # # atom_syms    = [qm9_data[i]['atom_sym'] for i in tags]    # element symbols
        # atom_charges = [qm9_data[i]['atom_char'] for i in tags]   # atomic charges
        # # atom_coords  = [qm9_data[i]['atom_coord'] for i in tags]  # atomic coordinates
        # atom_nums    = [qm9_data[i]['atom_num'] for i in tags]    # number of atoms
        '''
        Loading molecular properties to construct y
        '''        

        y = {}
        for i in tags:
            try: # For gs_es type of properties
                mol_props = [
                    qm9_data[i]['E_homo'],
                    qm9_data[i]['E_lumo'], 
                    qm9_data[i]['gs_energy'],
                    qm9_data[i]['S1']['es_tot_energy'],
                    qm9_data[i]['T1']['es_tot_energy'],
                    qm9_data[i]['S1']['es_energy_ev'],
                    qm9_data[i]['T1']['es_energy_ev']
                ]
                y[i] = torch.tensor(mol_props, dtype=torch.float)
            except:
                raise ValueError(f'Error occurs when reading ES properties for molecule {i}, please check npy files.')
        '''
        Starting building molecular graph
        '''
        data_list = []
        for ii, mol in enumerate(tqdm(suppl, desc='Constructing graphs')):
            name = mol.GetProp('_Name')
            tag  = '%06d'%int(name.split('_')[-1])
            if ii in skip-1:
                continue
            elif ii not in inpy_list-1:
                continue

            N = qm9_data[tag]['atom_num']

            conf = mol.GetConformer()
            # pos = atom_coords[ii]
            pos = conf.GetPositions()
            pos = torch.tensor(pos, dtype=torch.float)

            type_idx = []    
            atomic_number = []
            atomic_charge = [j for j in qm9_data[tag]['atom_char'].values()]  # add atomic charge
       
            for atom in mol.GetAtoms():
                type_idx.append(self.ATOM_TYPES[atom.GetSymbol()])
                atomic_number.append(atom.GetAtomicNum())

            z = torch.tensor(atomic_number, dtype=torch.long)
            # bonds = Graph_builder()
            # edge_index, edge_attr = bonds.build_topo_graph_single(pos,z)
            # edge_type = edge_attr # When one-hot encoding is not applied, edge_type == edge_attr

            '''
            Only use atomic types as the node feature
            '''
            x = torch.tensor(type_idx).to(torch.long).view(-1,1)

            # smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
            smiles = qm9_data[tag]['mol_smile']
            bonds = Graph_builder()
            edge_index, edge_attr = bonds.build_graph(pos,z,smiles,ii)
            # print('%d %s %s %s'%(ii,name,smiles, tags[ii]))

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

        # When using OpenBabel, an oversized dataset may cause unexpected warning during determining bond types,
        # Thus, applying an extra loop to determine bond types in batches may avoid potential error caused by the warning.
        # tot_size = len(data_list)
        # batch_size = 1
        # num_batch_  = tot_size // batch_size 
        # num_batch  = num_batch_ + 1 if num_batch_*batch_size < tot_size else num_batch_
        # start = 0

        # edge_indice = []
        # edge_attrs  = []

        # for ii, i in tqdm(enumerate(range(num_batch)),desc='Double checking edge_attr in batches'):
        #     if start + batch_size < tot_size:
        #         end = start + batch_size
        #     else:
        #         end = tot_size

        #     for jj, j in enumerate(data_list[start:end]):
        #         pos    = j.pos
        #         z      = j.z
        #         smiles = j.smiles
        #         bonds = Graph_builder()
        #         edge_index, edge_attr = bonds.build_graph(pos,z,smiles)
        #         edge_indice.append(edge_index)
        #         edge_attrs.append(edge_attr)

        #     start += batch_size

        # for ii, i in tqdm(enumerate(range(tot_size)),desc='Updating edge_attr'):
        #     data_list[ii].edge_index = edge_indice[ii]
        #     data_list[ii].edge_attr  = edge_attrs[ii]

        self.save(data_list, self.processed_paths[0])

    