
import pandas as pd
from pathlib import Path
import biotite.structure.info as info
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from tqdm import tqdm
from sklearn.model_selection import train_test_split

RDLogger.DisableLog("rdApp.*")

LIGAND_EXCLUSION = set(Path("../data/ligand_exclusion.txt").read_text().splitlines())
LIGAND_EXCLUSION.update({"HOH", "DNA", "RNA", "PEPTIDE", "III", "NUC", "UUU"})
DATA_PATH = '../data/biolip/BioLiP_nr.txt'


PT = Chem.GetPeriodicTable()

BT_TO_RDKIT = {
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
    5: Chem.BondType.AROMATIC,
    6: Chem.BondType.AROMATIC,
}

COLS = {
    0: "pdb_id",
    1: "receptor_chain",
    2: "resolution",
    4: "lig_code",
    5: "lig_chain",
    19: "lig_res_id",
    20: "sequence",
}

cols_dtypes = {"pdb_id": str,
               "receptor_chain": str,
               "lig_code": str,
               "lig_chain": str,
               "sequence": str,
               }



# Takes a ligand code and produces the SMILES string using RDKit
def ccd_to_smiles_and_scaffold(lig_code: str) -> tuple[str, str] | None:
    """Convert a PDB CCD ligand code -> (canonical SMILES, Bemis-Murcko scaffold) offline."""
    try:
        arr = info.residue(lig_code)
    except KeyError:
        return None

    # Heavy atoms only; drop metal ions & tiny fragments (<6 heavy atoms or no Carbon)
    arr = arr[arr.element != "H"]
    if len(arr) < 6 or "C" not in set(arr.element) or arr.bonds is None:
        return None

    rw = Chem.RWMol()
    charges = arr.charge if "charge" in arr.get_annotation_categories() else [0] * len(arr)
    for elem, chg in zip(arr.element, charges):
        atom = Chem.Atom(PT.GetAtomicNumber(str(elem).capitalize()))
        atom.SetFormalCharge(int(chg))
        rw.AddAtom(atom)

    for a1, a2, btype in arr.bonds.as_array():
        rw.AddBond(int(a1), int(a2), BT_TO_RDKIT.get(int(btype), Chem.BondType.SINGLE))

    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None

    smiles = Chem.MolToSmiles(mol, canonical=True)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or smiles  # fallback if acyclic
    return smiles, scaffold


def save_proteins_to_fasta(df: pd.DataFrame, path: Path):
    pdb_ids = list(df['pdb_id'])
    seqs = list(df['sequence'])

    with open(path, "w") as fasta_file:
        for i in range(len(pdb_ids)):
            fasta_file.write(f">{pdb_ids[i]}\n")
            fasta_file.write(f"{seqs[i]}\n")

    fasta_file.close()
        

def groupby_scaffold(df):
    #df = pd.read_json("../../data/biolip/manifest.json")
    scaffolds = df['scaffold'].unique()
    train_scaffolds, val_scaffolds = train_test_split(scaffolds, test_size=0.2)

    train_mask = (df['scaffold'].isin(train_scaffolds))
    val_mask = df['scaffold'].isin(val_scaffolds)
    train_df = df[train_mask]
    val_df = df[val_mask]

    return train_df, val_df
    



def build_manifest(
        data_path: Path = Path(DATA_PATH),
        exclusion_path: Path = Path("../data/ligand_exclusion.txt"),
        out_path: Path = Path("../data/biolip/manifest.json"),
        out_train_path: Path = Path("../data/biolip/manifest_train.json"),
        out_val_path: Path = Path("../data/biolip/manifest_val.json"),
        out_path_fasta: Path = Path("../data/biolip/protein_seqs.fasta"),
        max_resolution: float = 2.5,
        min_seq_len: int = 50,
        max_seq_len: int = 400,
):

    ligand_exc = set(exclusion_path.read_text().splitlines())
    ligand_exc.update({"HOH", "DNA", "RNA", "PEPTIDE", "III", "NUC", "UUU"})

    df = pd.read_csv(
        data_path, 
        sep='\t',
        header=None,
        usecols=list(COLS.keys()),
        names=list(COLS.values()),
        dtype=cols_dtypes,
        keep_default_na=False,
        )

    df["resolution"] = pd.to_numeric(df["resolution"], errors="coerce")

    mask = (
        (df["resolution"] > 0)
        & (df["resolution"] <= max_resolution)
        & (df["sequence"].str.len().between(min_seq_len, max_seq_len))
        & (~df["lig_code"].str.strip().str.upper().isin(ligand_exc))
    )

    df = df[mask]
    df = df.sort_values("resolution").drop_duplicates(subset=["pdb_id"], keep="first")
    
    smiles, scaffold = [], []
    for code in tqdm(df.lig_code, desc="Processing ligands"):
        try:
            smiles_build = ccd_to_smiles_and_scaffold(code)
            if smiles_build is not None:
                sm_str, scaf = smiles_build[0], smiles_build[1]
                smiles.append(sm_str)   
                scaffold.append(scaf)
            else:
                smiles.append("None")
                scaffold.append("None")
        except:
            smiles.append("None")
            scaffold.append("None")

    df["smiles"] = smiles
    df["scaffold"] = scaffold
    df = df[df['smiles'] != "None"]
    df['lig_res_id'] = df['lig_res_id'].str.strip()
    df.to_json(out_path, orient='records', indent=2)

    save_proteins_to_fasta(df, out_path_fasta)
    train_df, val_df = groupby_scaffold(df)

    train_df.to_json(out_train_path, orient='records', indent=2)
    val_df.to_json(out_val_path, orient='records', indent=2)

    print(
        f"Saved {len(df)} complexes to {out_path} \n"
        f"Saved sequences to fasta file {out_path_fasta} \n"
        f"({df['pdb_id'].nunique()} PDBs, {df['lig_code'].nunique()} ligands, "
        f"{df['scaffold'].nunique()} unique scaffolds) \n"
        f"Train split (<= 30%, grouped by ligand scaffold) saved to {out_train_path} \n"
        f"Val split (<= 30%, grouped by ligand scaffold) saved to {out_val_path} \n"

    )



build_manifest()

