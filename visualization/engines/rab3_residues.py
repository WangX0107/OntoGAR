from pathlib import Path

AA = dict(
    zip(
        "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL MSE SEC PYL".split(),
        "ARNDCQEGHILKMFPSTWYVMUO",
    )
)


def structure_residues(path):
    """First model, author numbering, observed CA; ambiguous alt identity rejected."""
    result = {}
    p = Path(path)
    if p.suffix.lower() in [".cif", ".mmcif"]:
        from Bio.PDB import MMCIFParser

        model = next(
            MMCIFParser(QUIET=True, auth_chains=True, auth_residues=True)
            .get_structure("s", str(p))
            .get_models()
        )
        records = []
        for chain in model:
            for residue in chain:
                if residue.is_disordered() == 2:
                    raise ValueError("Ambiguous mmCIF residue identity")
                if "CA" in residue and residue.resname in AA:
                    ca = residue["CA"]
                    conformers = (
                        ca.disordered_get_list() if ca.is_disordered() else [ca]
                    )
                    if any(atom.get_altloc() in [" ", "A"] for atom in conformers):
                        records.append(
                            (
                                (chain.id, str(residue.id[1]), residue.id[2].strip()),
                                AA[residue.resname],
                            )
                        )
    else:
        records = []
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("ENDMDL"):
                break
            if (
                line[:6].strip() not in ["ATOM", "HETATM"]
                or line[12:16].strip() != "CA"
                or line[16:17] not in [" ", "A"]
            ):
                continue
            name = line[17:20].strip()
            if name in AA:
                records.append(
                    ((line[21:22], line[22:26].strip(), line[26:27].strip()), AA[name])
                )
    for key, aa in records:
        if key in result and result[key] != aa:
            raise ValueError(f"Ambiguous residue identity: {key}")
        result[key] = aa
    if not result:
        raise ValueError("No observed amino-acid CA coordinates")
    return result
