import numpy as np
import biotite.database.rcsb as rcsb
import biotite.structure as struc
import biotite.structure.info as info
import biotite.structure.io.pdbx as pdbx
from rdkit import Chem
from scipy.spatial.transform import Rotation


PT = Chem.GetPeriodicTable()


AA =  ["ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
      "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL","UNK"]


RES_TO_ID = {r: i for i,r in enumerate(AA)}

"""
For random rotations of coordinates in structure to ensure
invariance to rotaion and translation
"""
def rand_rot_center(coord: np.ndarray) -> np.ndarray:
    c = coord - coord.mean(axis=0, keepdims=True)
    rot_mat = Rotation.random().as_matrix().T
    return (c @ rot_mat).astype(np.float32)


# 1. Fetch a protein-ligand complex (.cif) from RCSB PDB
cif_path = rcsb.fetch("1STP", "cif", target_path="./data")

# 2. Load into a flat Biotite AtomArray (model=1, with covalent bonds)
cif_file = pdbx.CIFFile.read(cif_path)
atoms = pdbx.get_structure(cif_file, model=1, include_bonds=True)

# 3. Keep heavy atoms only and drop water (just like Boltz-2)
atoms = atoms[(atoms.element != "H") & (atoms.res_name != "HOH")]

# 4. Split protein vs ligand using boolean masks
protein = atoms[struc.filter_amino_acids(atoms)]
ligand = atoms[atoms.res_name == "BTN"]  # Biotin


print(f"Total heavy atoms: {len(atoms)}")
print(f"Protein: {struc.get_residue_count(protein)} residues, {len(protein)} atoms")
print(f"Ligand (BTN): {len(ligand)} heavy atoms -> {ligand.atom_name[:8]}")