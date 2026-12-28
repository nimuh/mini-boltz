import numpy as np
import biotite.database.rcsb as rcsb
import biotite.structure as struc
import biotite.structure.info as info
import biotite.structure.io.pdbx as pdbx
from rdkit import Chem
from scipy.spatial.transform import Rotation
import torch


PT = Chem.GetPeriodicTable()

AA =  ["ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
      "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL","UNK"]

RES_TO_ID = {r: i for i,r in enumerate(AA)}


# TODO Remove this later. just for initial building and overfitting
STARTER_COMPLEXES = [
    ("1STP", "BTN"),  # Streptavidin + Biotin        (~121 res, 16 lig atoms) — 1 chain
    ("1FKF", "FK5"),  # FKBP12 + Tacrolimus/FK506    (~107 res, 57 lig atoms) — 1 chain (very compact!)
    ("3PTB", "BEN"),  # Trypsin + Benzamidine        (~223 res,  9 lig atoms) — 1 chain (tiny fragment)
    ("1IEP", "STI"),  # Abl kinase + Imatinib        (~275 res, 37 lig atoms) — classic drug target
    ("1M17", "AQ4"),  # EGFR kinase + Erlotinib      (~310 res, 29 lig atoms) — classic drug target
    ("1HSG", "MK1"),  # HIV-1 protease + Indinavir   (2×99 res, 45 lig atoms) — tests 2-chain homodimer
]

"""
For random rotations of coordinates in structure to ensure
invariance to rotaion and translation
"""
def rand_rot_center(coord: np.ndarray) -> np.ndarray:
    c = coord - coord.mean(axis=0, keepdims=True)
    rot_mat = Rotation.random().as_matrix().T
    return (c @ rot_mat).astype(np.float32)


"""
Extracts pdb and ligand from database 
"""
def get_sample(pdb_id: str, lig_code: str):

    # pull the data from the pdbx and filter out water, keep heavy atoms
    cif_path = rcsb.fetch(pdb_ids=pdb_id, format="cif", target_path="./data")
    cif_file = pdbx.CIFFile.read(cif_path)
    atoms = pdbx.get_structure(cif_file, model=1)
    atoms.bonds = struc.connect_via_residue_names(atoms)
    atoms = atoms[(atoms.element != "H") & (atoms.res_name != "HOH")]

    # extract proteins and ligand separately
    protein = atoms[struc.filter_amino_acids(atoms)]
    ligand = atoms[atoms.res_name == lig_code]

    coords, ref_pos, elem, uid, atom_to_tok = [], [], [], [], []
    tok_res, tok_chain = [], []
    tok_id, cur_uid = 0, 0

    # process protein to atoms
    # pull generic coordinates of atoms of each residue for model input
    for res in struc.residue_iter(protein):
        residue_name = res.res_name[0]
        textbook_info = info.residue(residue_name)
        textbook_map = {str(n): c for n, c in zip(textbook_info.atom_name, textbook_info.coord)}

        # this filters the proteins from the pdbx to align with the textbook data
        keep_these = [i for i, n in enumerate(res.atom_name) if str(n) in textbook_map]
        res = res[keep_these]

        coords.append(res.coord.astype(np.float32))
        textbook_coords = np.array([textbook_map[n] for n in res.atom_name])
        rot_ref_pos = rand_rot_center(textbook_coords)
        ref_pos.append(rot_ref_pos)

        elem.extend([PT.GetAtomicNumber(e) for e in res.element])

        # grouping for atoms -> residue
        uid.extend([cur_uid] * len(res))
        atom_to_tok.extend([tok_id] * len(res))

        tok_res.append(RES_TO_ID.get(residue_name, RES_TO_ID["UNK"]))
        tok_chain.append(0)
        tok_id += 1
        cur_uid += 1

    # process ligand here
    lig_tok_start = tok_id
    textbook_lig = info.residue(lig_code)
    textbook_lig_map = {n: c for n, c in zip(textbook_lig.atom_name, textbook_lig.coord)}

    coords.append(ligand.coord.astype(np.float32))
    rot_ref_pos_lig = rand_rot_center(np.array([textbook_lig_map[a] for a in ligand.atom_name]))
    ref_pos.append(rot_ref_pos_lig)
    elem.extend([PT.GetAtomicNumber(e) for e in ligand.element])
    uid.extend([cur_uid] * len(ligand))

    for _ in range(len(ligand)):
        atom_to_tok.append(tok_id)
        tok_res.append(RES_TO_ID["UNK"])
        tok_chain.append(1)
        tok_id += 1

    bonds = torch.zeros(tok_id, tok_id)
    for a1, a2, bond_type in ligand.bonds.as_array():
        atom_idx_1, atom_idx_2 = lig_tok_start + a1, lig_tok_start + a2
        bonds[atom_idx_1, atom_idx_2] = bonds[atom_idx_2, atom_idx_1] = 1.0

    true_coords = torch.from_numpy(np.concatenate(coords, axis=0))
    true_coords = true_coords - true_coords.mean(dim=0, keepdim=True)

    ref_pos = torch.from_numpy(np.concatenate(ref_pos, axis=0))
    assert ref_pos.size() == (len(atoms), 3)

    ref_element = torch.tensor(elem, dtype=torch.long)
    assert ref_element.size() == (len(atoms),)

    ref_space_uid = torch.tensor(uid, dtype=torch.long)
    assert ref_space_uid.size() == (len(atoms),)

    atom_to_token = torch.tensor(atom_to_tok, dtype=torch.long)
    assert atom_to_token.size() == (len(atoms),)

    assert true_coords.size() == (len(atoms), 3)

    res_type = torch.tensor(tok_res, dtype=torch.long)
    assert res_type.size() == (tok_id,)

    chain_id = torch.tensor(tok_chain, dtype=torch.long)
    assert chain_id.size() == (tok_id,)

    assert bonds.size() == (tok_id, tok_id)


    return {
        "ref_pos": ref_pos,
        "ref_element": ref_element,
        "ref_space_uid": ref_space_uid,
        "atom_to_token": atom_to_token,
        "coords": true_coords,
        "res_type": res_type,
        "chain_id": chain_id,
        "token_bonds": bonds,
    }


# TODO
# RDKIT QM9 3D conformer loader
# returns same thing as get_sample 

pdb_id, lig_code = STARTER_COMPLEXES[0]
sample = get_sample(pdb_id=pdb_id, lig_code=lig_code)
print(sample)