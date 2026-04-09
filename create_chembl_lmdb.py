"""
Copyright (c) 2025 - Institute of Chemical Research of Catalonia (ICIQ)

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Create the LMDB file for ChemBL/chemnet data.

Run after scripts/create_chembl_pickle.py has produced
./data/chembl_ir_raman.pkl.

Usage (from the vibraclip/ directory):
    python create_chembl_lmdb.py
"""

from vibraclip.preprocessing.graph import QM9Spectra

# Atom types present in the ChemBL/chemnet dataset.
# This is a superset of the original QM9S types {H, C, N, O, F}.
# Molecules containing elements not listed here will be filtered out.
CHEMBL_ATOM_TYPES = {
    "H": 0,
    "C": 1,
    "N": 2,
    "O": 3,
    "F": 4,
    "S": 5,
    "Cl": 6,
    "Br": 7,
    "P": 8,
    "Si": 9,
    "B": 10,
    "Se": 11,
    "Na": 12,
    "K": 13,
}

# Paths
data_path = "./data/chembl_ir_raman.pkl"
db_path = "./data/chembl_ir_raman.lmdb"

print(
    f"Building ChemBL LMDB from {data_path} -> {db_path}",
    flush=True,
)

# LMDB generator
extractor = QM9Spectra(
    data_path=data_path,
    db_path=db_path,
    spectra_dim=1750,
    atom_types=CHEMBL_ATOM_TYPES,
)

# Run
extractor.get_lmdb()
