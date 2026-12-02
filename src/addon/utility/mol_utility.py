# Utilities for visualize molecules after generation

import logging
from rdkit import Chem
from rdkit.Chem import AllChem, Draw

from rdkit import rdBase
rdBase.DisableLog('rdApp.*') 

def xyz_to_rdkit_mol(atom_symbols, coordinates):
    """
    Converts atom symbols and their XYZ coordinates to an RDKit molecule object.
    This function attempts to infer connectivity and bond orders based on geometry.

    Args:
        atom_symbols (list of str): List of atom symbols (e.g., ['C', 'O', 'H', ...]).
        coordinates (np.ndarray or list of lists): Nx3 array of atomic coordinates.

    Returns:
        RDKit.Chem.Mol or None: An RDKit molecule object, or None if conversion fails.
    """
    try:
        # 1. Create a molecule from a template XYZ block
        xyz_block = f"{len(atom_symbols)}\n\n"
        for symbol, coord in zip(atom_symbols, coordinates):
            xyz_block += f"{symbol} {coord[0]:.6f} {coord[1]:.6f} {coord[2]:.6f}\n"
        
        raw_mol = Chem.MolFromXYZBlock(xyz_block)
        if raw_mol is None:
            logging.warning("RDKit could not parse the XYZ block.")
            return None

        # 2. Infer connectivity and bond orders
        # RDKit's MolFromXYZBlock doesn't infer bonds, so we use a common workaround.
        # We write to a temporary MOL block and read it back, as MolFromMolBlock has
        # better heuristics for bond inference.
        mol_block = Chem.MolToMolBlock(raw_mol)
        mol = Chem.MolFromMolBlock(mol_block, removeHs=False)

        if mol is None:
            logging.warning("RDKit could not infer connectivity from the geometry.")
            return None
        
        # 3. Sanitize the molecule (check for valency issues, etc.)
        # This is a crucial step to validate the chemical reasonableness.
        Chem.SanitizeMol(mol)

        return mol

    except Exception as e:
        logging.error(f"Failed during XYZ to RDKit Mol conversion: {e}")
        return None

def get_smiles_from_mol(mol):
    """
    Converts an RDKit molecule object to its canonical SMILES string.

    Args:
        mol (RDKit.Chem.Mol): A valid RDKit molecule object.

    Returns:
        str or None: The canonical SMILES string, or None if conversion fails.
    """
    if mol is None:
        return None
    try:
        # Create a canonical SMILES string. Isomeric SMILES includes stereochemistry.
        smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
        return smiles
    except Exception as e:
        logging.error(f"Failed during Mol to SMILES conversion: {e}")
        return None

def draw_smiles_to_file(smiles, filename, size=(300, 300), legend=""):
    """
    Draws a 2D depiction of a molecule from a SMILES string and saves it to a file.

    Args:
        smiles (str): The SMILES string of the molecule.
        filename (str): The path to save the output image file (e.g., 'molecule.png').
        size (tuple, optional): The dimensions of the output image. Defaults to (300, 300).
        legend (str, optional): A caption to display below the molecule. Defaults to "".
    """
    if smiles is None:
        logging.warning(f"Cannot draw molecule: provided SMILES is None.")
        return
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logging.warning(f"RDKit could not parse SMILES for drawing: {smiles}")
            return
        
        # Prepare the molecule for drawing (compute 2D coordinates)
        AllChem.Compute2DCoords(mol)
        
        # Create a drawing options object
        drawOptions = Draw.MolDrawOptions()
        drawOptions.addAtomIndices = False # Set to True to see atom indices
        drawOptions.legendFontSize = 20
        
        # Generate the drawing and save to file
        img = Draw.MolToImage(mol, size=size, legend=legend, options=drawOptions)
        img.save(filename)
        logging.info(f"Saved 2D molecule drawing to {filename}")

    except Exception as e:
        logging.error(f"Failed to draw SMILES {smiles} to {filename}: {e}")