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

    # TODO
    # process ligand here
    # lig_tok_start = tok_id
    # textbook_lig = info.residue(lig_code)
    # textbook_lig_map = {n: c for n, c in zip(textbook_lig.atom_name, textbook_lig.coord)}

    # coords.append(ligand.coord.astype(np.float32))


    
    # exit()

        

   
       
    #print(f"Total heavy atoms: {len(atoms)}")
    #print(f"Protein: {struc.get_residue_count(protein)} residues, {len(protein)} atoms")
    #print(f"Ligand (BTN): {len(ligand)} heavy atoms -> {ligand.atom_name[:8]}")






pdb_id, lig_code = STARTER_COMPLEXES[0]
get_sample(pdb_id=pdb_id, lig_code=lig_code)