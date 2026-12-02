from pathlib import Path
import torch
import os.path as osp
import logging
import numpy as np

from openbabel import openbabel as ob
from rdkit import Chem
from rdkit.Chem import AllChem
from contextlib import contextmanager
import tempfile
import sys, os
from tqdm import tqdm

class TargetNormalizer:
    """
    A class for normalizing target values (TN).
    """
    def __init__(self, dataset_dir, stats_file='target_stats.pt'):
        self.stats_path = osp.join(dataset_dir, stats_file)
        self.mean_ = None
        self.std_ = None

    def fit(self, y_tensor):
        """
        Calculates the mean and standard deviation from a given tensor.
        """
        # Calculate along the batch dimension (dim=0)
        # Handle 1D input (N,) -> 1D stats (scalar)
        # Handle 2D input (N, C) -> 1D stats (C,)
        self.mean_ = torch.mean(y_tensor, dim=0)
        self.std_ = torch.std(y_tensor, dim=0)
        
        # Prevent division by zero
        # Determine replacement value based on dimensionality
        if self.std_.ndim == 0: # Scalar case
            if self.std_ == 0:
                self.std_ = torch.tensor(1.0).to(self.std_.device)
        else: # Vector case
            self.std_[self.std_ == 0] = 1.0
            
        logging.info(f"Fitted TargetNormalizer: mean={self.mean_}, std={self.std_}")

    def _check_dims(self, y_tensor):
        """Helper to verify dimensions match fitted stats."""
        if self.mean_ is None:
            return
            
        # Check if features dimension matches (last dimension)
        # If mean_ is scalar, y_tensor can be (N,) or (N, 1)
        fit_shape = self.mean_.shape
        input_shape = y_tensor.shape
        
        if len(fit_shape) == 0: # Fitted on scalar/1D
            if len(input_shape) > 1 and input_shape[-1] != 1:
                 logging.warning(f"TargetNormalizer warning: Fitted on scalar, input has shape {input_shape}")
        else: # Fitted on vector (C,)
            if input_shape[-1] != fit_shape[0]:
                raise RuntimeError(
                    f"Dimension mismatch! Normalizer fitted on {fit_shape[0]} targets, "
                    f"but input has {input_shape[-1]} targets. "
                    "This usually means 'cfg.dataset.target' changed but the old stats file was loaded."
                )

    def transform(self, y_tensor):
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Normalizer has not been fitted yet. Call .fit() first.")
        
        self._check_dims(y_tensor)
        
        mean = self.mean_.to(y_tensor.device)
        std = self.std_.to(y_tensor.device)
        
        return (y_tensor - mean) / std

    def inverse_transform(self, y_tensor):
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Normalizer has not been fitted yet.")
            
        self._check_dims(y_tensor)

        mean = self.mean_.to(y_tensor.device)
        std = self.std_.to(y_tensor.device)

        return y_tensor * std + mean

    def save(self):
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Nothing to save. Call .fit() first.")
        
        stats = {'mean': self.mean_, 'std': self.std_}
        torch.save(stats, self.stats_path)
        logging.info(f"TargetNormalizer stats saved to {self.stats_path}")

    def load(self):
        if not osp.exists(self.stats_path):
            logging.info(f"No pre-computed stats found at {self.stats_path}")
            return False
        
        try:
            stats = torch.load(self.stats_path)
            self.mean_ = stats.get('mean')
            self.std_ = stats.get('std')
            logging.info(f"Loaded TargetNormalizer stats from {self.stats_path}")
            return True
        except Exception as e:
            logging.warning(f"Failed to load stats file: {e}")
            return False
        
class Post_Process():
    '''
    This is a calculator for post-processing the data points of train/val/test splits.
    The data is expected to be saved in the form of a csv file.
    '''
    def __init__(self, seed=0, root=None, dataset_name=None):
        # assert csv_path is not None, "No csv path is given, please specify the path of csv files"
        assert (root is not None) or (dataset_name is not None), "No dataset path is specified, please specify the dataset to be processed."
        dataset_path = root + '/'+ dataset_name

        self.split_path = root + '/splits/' + 'seed_%d/'%seed
        self.seed = seed

        if 'qm9' == dataset_name.lower():
            from addon.loader.qm9 import QM9
            dataset = QM9(root=dataset_path)
        elif 'qm9_extend' == dataset_name.lower():
            from addon.loader.qm9_extend import QM9_extend
            dataset = QM9_extend(root=dataset_path)
        elif 'custom': # when new dataset is used, implement it here
            dataset = None
        else:
            print('No available dataset found in the given directory.')
            raise ValueError

        self.dataset = dataset

        # mapping mol_name to the indice of the dataset
        all_names = dataset.data.name
        self.name_to_id = {name: i for i, name in enumerate(all_names)}

        atom_energy_au = {
        '6': -37.8513341139,
        '9': -99.7305950505,
        '1': -0.5002727827,
        '7': -54.5877746662,
        '8': -75.0676047392
        }
        au2ev = 27.2114
        self.atom_energy_ev = {key: value * au2ev for key, value in atom_energy_au.items()}

    def reproduce_tot_ene_single(self, mol_id, mean_atomic_energy):
        '''
        This function transforms the mean atomization energy (eV/atom) to the total molecular energy.
        input:
            mol_id: the index of mol in the dataset object
            mean_atomic_energy: the mean atomization energy of the molecule indexed with mol_id
        '''
        

        idx1 = self.dataset.slices['x'][mol_id]
        idx2 = self.dataset.slices['x'][mol_id+1]            
        syms = [str(j) for j in self.dataset.z[idx1:idx2].tolist()]
        atom_energy = [self.atom_energy_ev[j] for j in syms]
        tot_atom_energy = sum(atom_energy)            
        atom_num = len(self.dataset[mol_id].x)
        tot_ene = mean_atomic_energy * atom_num + tot_atom_energy

        return tot_ene
    
    def reproduce_tot_ene(self, infer_path=None, target_indices=[2,3,4,10,11,12]):
        assert infer_path is not None, 'No inferred data path, please provide the path of results.csv'
        split_type = ['train', 'val', 'test']
        split_dict = {}
        true_ene = {}
        pred_ene = {}
        
        n_tar = len(target_indices) // 2
        # the first n indices are the pred values; the last n indices are the true values
        itrue = tuple(target_indices[n_tar:2*n_tar])
        ipred = tuple(target_indices[0:n_tar])
        tot_ene_split = {}
        for split in split_type:
            split_dict[split] = np.loadtxt(self.split_path + '%s_indices.txt'%split,dtype=np.int64)
            infer_file = infer_path + f'/{self.seed}/{split}/results.csv'
            _split = {}
            true_ = np.loadtxt(infer_file, usecols=itrue, dtype=np.float64, delimiter=',')
            pred_ = np.loadtxt(infer_file, usecols=ipred, dtype=np.float64, delimiter=',')
            _true = []
            _pred = []
            for ii, id in tqdm(enumerate(split_dict[split]), desc=f"Reproducing total energies for '{split}' set: "):
                tot_true = self.reproduce_tot_ene_single(id, true_[ii])
                tot_pred = self.reproduce_tot_ene_single(id, pred_[ii])
                _split[str(id)] = tot_pred
                _true.append(tot_true)
                _pred.append(tot_pred)
            true_ene[split] = true_
            pred_ene[split] = pred_

            tot_ene_split[split] = _split

        return tot_ene_split, true_ene, pred_ene
    
@contextmanager
def capture_stderr_fd(): # Capture C-level stderr of OpenBabel
    """
    Temporarily capture C-level stderr (e.g., OpenBabel messages) to a temp file.
    Yields the path to the temp file so the content can be read.
    """
    # Get stderr file descriptor
    try:
        stderr_fd = sys.stderr.fileno()
    except Exception:
        yield None
        return

    # Create a temporary file
    temp_fd, temp_path = tempfile.mkstemp()
    
    # Backup original stderr fd
    saved_stderr_fd = os.dup(stderr_fd)
    
    try:
        # Redirect stderr to temp file
        sys.stderr.flush()
        os.dup2(temp_fd, stderr_fd)
        os.close(temp_fd) # Close the duplicate fd
        
        # Yield control back to caller
        yield temp_path
        
    finally:
        # Restore original stderr
        os.dup2(saved_stderr_fd, stderr_fd)
        os.close(saved_stderr_fd)


class Graph_builder():
    '''
    This is a graph builder to build topological graphs from coordinates using OpenBabel.
    '''
    def __init__(self, method='hybrid'):
        '''
        Two methods are supported for building topological graphs:
            'hybrid'   : use OpenBabel to build bonds from coordinates, then use RDKit to adjust bond orders based on SMILES template.
            'openbabel': use OpenBabel only to build bonds from coordinates.
        '''
        # self.mol = None
        self.method = method

    def build_graph(self, pos, z, smiles=None, idx=None):
        """
        Build topological graph based on the specified method.
        
        parameters:
            pos: atomic coordinates [num_nodes, 3]
            z: atomic numbers [num_nodes]
            smiles: SMILES string for the molecule (required for 'hybrid' method)
        
        returns:
            edge_index: bond indice [2, num_edges]
            edge_attr: bond type [num_edges, 1] (0: single, 1: double, 2: triple, 3: aromatic)
        """
        if self.method == 'hybrid':
            if smiles is None:
                raise ValueError("SMILES string must be provided for 'hybrid' method.")
            return self.build_graph_ob_rdkit_bridge(pos, z, smiles, idx=idx)
        elif self.method == 'openbabel':
            return self.build_topo_graph_ob_single(pos, z)
        else:
            raise ValueError(f"Unknown graph building method: {self.method}")

    def build_graph_ob_rdkit_bridge(self, pos, z, smiles, idx=None):
        """
        Build topological graph using OpenBabel and RDKit based on atomic coordinates and SMILES.
        OpenBabel is used to infer bonds from coordinates, and RDKit is used to adjust bond orders based on the SMILES template.
        parameters:
            pos: atomic coordinates [num_nodes, 3], torch tensor
            z: atomic numbers [num_nodes], torch tensor
            smiles: SMILES string for the molecule
            idx: optional, index of the molecule for logging purposes
        returns:
            edge_index: bond indice [2, num_edges]
            edge_attr: bond type [num_edges, 1] (0: single, 1: double, 2: triple, 3: aromatic)
        """
        # To numpy array
        pos = pos.numpy().astype(np.float64)
        z = z.numpy().astype(np.int32)
        num_nodes = len(z)

        # Build bonds using OpenBabel
        mol_ob = ob.OBMol()
        ob_kekulize_fail = False
        err_ids = []
        with capture_stderr_fd() as err_path:
            try:
                for i in range(num_nodes):
                    a = mol_ob.NewAtom()
                    a.SetAtomicNum(int(z[i]))
                    a.SetVector(float(pos[i][0]), float(pos[i][1]), float(pos[i][2]))
                mol_ob.ConnectTheDots()
                mol_ob.PerceiveBondOrders()
            except Exception as e:
                logging.warning(f"[idx: {idx}] OpenBabel failed to build bonds: {e}")
                # err_ids.append(idx)
            if err_path:
                try:
                    stderr_output = Path(err_path).read_text().strip()
                    if stderr_output:
                        lowered = stderr_output.lower()
                        if "kekul" in lowered: # detect failed kekulization warning
                            ob_kekulize_fail = True
                            logging.warning(f"[idx: {idx}] OpenBabel kekulization warning: {stderr_output}")
                            # err_ids.append(idx)
                            
                finally:
                    # Clean up temp file
                    Path(err_path).unlink(missing_ok=True)

        num_bonds = mol_ob.NumBonds()
        
        
        row_list, col_list, type_list = [], [], []

        if ob_kekulize_fail:  # Use RDKit to determine bond order
            # Translate OpenBabel mol to RDKit mol
            mol_rd = Chem.RWMol()
            type_map = {
                Chem.BondType.SINGLE: 0,
                Chem.BondType.DOUBLE: 1,
                Chem.BondType.TRIPLE: 2,
                Chem.BondType.AROMATIC: 3
            }
            for atomic_num in z:
                mol_rd.AddAtom(Chem.Atom(int(atomic_num)))
            
            for i in range(num_bonds):
                bond = mol_ob.GetBond(i)
                # Index in OpenBabel starts from 1, convert to 0-based index
                src = bond.GetBeginAtom().GetIdx() - 1
                dst = bond.GetEndAtom().GetIdx() - 1
                mol_rd.AddBond(src, dst, Chem.BondType.SINGLE)

            conf = Chem.Conformer(num_nodes)
            for i in range(num_nodes):
                conf.SetAtomPosition(i, pos[i])
            mol_rd.AddConformer(conf)

            # Infer bond orders using RDKit with SMILES template
            try:
                mol_template = Chem.MolFromSmiles(smiles)
                if mol_template:
                    mol_template = Chem.AddHs(mol_template)
                    new_mol = AllChem.AssignBondOrdersFromTemplate(mol_template, mol_rd)
                else:
                    new_mol = mol_rd
            except:
                with open('./error_log','a') as log:
                    log.write(f'{idx}\n')
                logging.warning(f'[idx: {idx}]Warning: RDKit failed to assign bond orders from template. Stop building graph.')                
                # new_mol = mol_rd
                raise Exception

            # Extract edge_index and edge_attr
            for bond in new_mol.GetBonds():
                u = bond.GetBeginAtomIdx()
                v = bond.GetEndAtomIdx()
                b_type = type_map.get(bond.GetBondType(), 1)
                
                row_list.extend([u, v])
                col_list.extend([v, u])
                type_list.extend([b_type, b_type])
            
        else: # No warning pop out from OpenBabel, use the result of OpenBabel
            new_mol = mol_ob
            for i in range(num_bonds):
                bond = mol_ob.GetBond(i)
                u = bond.GetBeginAtomIdx() - 1
                v = bond.GetEndAtomIdx() - 1
                
                order = bond.GetBondOrder() - 1
                is_aromatic = bond.IsAromatic()
                
                if is_aromatic or order == 4:
                    b_type = 3
                else: 
                    if order < 3:
                        b_type = order
                    else:
                        b_type = 0 # Set to single bond
                
                row_list.extend([u, v])
                col_list.extend([v, u])
                type_list.extend([b_type, b_type])

        edge_index = torch.tensor([row_list, col_list], dtype=torch.long)
        edge_attr = torch.tensor(type_list, dtype=torch.long)
        
        # Sorting edges by the increasing order of edge_index[0] 
        if edge_index.numel() > 0:
            perm = (edge_index[0] * num_nodes + edge_index[1]).argsort()
            edge_index = edge_index[:, perm]
            edge_attr = edge_attr[perm]            
        return edge_index, edge_attr

    def build_topo_graph_ob_single(self, pos, z):
        
        """
        Build topological graph only using OpenBabel based on atomic coordinates.
        
        parameters:
            data: pyg.dataset.data object, includes pos, z, edge_index(optional)
        
        returns:
            edge_index: bond indice [2, num_edges]
            edge_attr: bond type [num_edges, 1] (0: single, 1: double, 2: triple, 3: aromatic)
        """
        # create OpenBabel mol object
        mol = ob.OBMol()
        # self.mol = mol
        
        # add atoms to the mol from data
        for i, (z, pos) in enumerate(zip(z, pos)):
            atom = ob.OBAtom()
            atom.SetAtomicNum(int(z))
            atom.SetVector(float(pos[0]), float(pos[1]), float(pos[2]))
            mol.AddAtom(atom)
        
        # Identify bonds based on distances and atomic types
        mol.ConnectTheDots()
        
        # Identify bond orders
        mol.PerceiveBondOrders()
        
        # Collect bond information
        edges = []
        bond_types = []
        
        for bond in ob.OBMolBondIter(mol):
            # Note: In OpenBabel, index starts from 1，we convert it to 0-based index
            src = bond.GetBeginAtomIdx() - 1
            dst = bond.GetEndAtomIdx() - 1
            
            # Add edges (both directions for undirected graph)
            edges.append([src, dst])
            edges.append([dst, src])
            
            # Obtain bond order (0=single, 1=double, 2=triple, 3=aromatic)
            bond_order = bond.GetBondOrder() - 1
            
            if bond_order == 4:
                bond_order = 3  # 3 for aromatic
            
            # Add bond types for both directions
            bond_types.append(bond_order)
            bond_types.append(bond_order)
        
        if not edges:
            # If no bonds found, return empty tensors
            print("Warning: No bonds found in the molecule.")
            return (torch.empty((2, 0), dtype=torch.long), 
                    torch.empty((0, 1), dtype=torch.long))
        
        # Convert to tensor
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(bond_types, dtype=torch.long).unsqueeze(1)

        # Sort the edge in the increasing order of edge_index[0]
        sorted_indice = torch.argsort(edge_index[0])
        sorted_edge_index = edge_index[:,sorted_indice]
        sorted_edge_attr  = edge_attr[sorted_indice]
        
        return sorted_edge_index, sorted_edge_attr.T.squeeze(0)
    