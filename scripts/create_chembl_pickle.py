"""
Copyright (c) 2025 - Institute of Chemical Research of Catalonia (ICIQ)

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Convert ChemBL/chemnet long-format CSV data to the vibraclip pickle format.

The chemnet data uses DFT-computed stick spectra (discrete vibrational
modes), whereas vibraclip expects broadened continuous spectra on an
evenly spaced wavenumber grid. This script applies Lorentzian line-shape
broadening to produce the continuous spectra.

Input files (long-format CSVs):
  smiles.csv   : molecule_id, smiles, database, sdf_name, num_atoms, ...
  ir.csv       : molecule_id, frequency_idx, frequency, ir_intensity
  raman.csv    : molecule_id, frequency_idx, frequency, raman_activity, ...

Output:
  <output_path>.pkl — dict keyed by molecule_id:
      {
          molecule_id: {
              "smile"        : str,          SMILES string
              "n_atoms"      : int,          heavy-atom count
              "ir_spectra"   : np.array(2, N_POINTS),  [x_axis, y_axis]
              "raman_spectra": np.array(2, N_POINTS),  [x_axis, y_axis]
          }
      }

Usage (run from the vibraclip/ directory):
    python scripts/create_chembl_pickle.py \\
        --data_dir /path/to/chemnet/data/chembl/processed/separate/1 \\
        --output   ./data/chembl_ir_raman.pkl \\
        --fwhm     10.0
"""

import argparse
import pickle

import numpy as np
import pandas as pd
from tqdm import tqdm

# Wavenumber grid — must match the range expected by vibraclip (500–4000 cm⁻¹)
X_MIN = 500.0    # cm^-1
X_MAX = 4000.0   # cm^-1
N_POINTS = 3501


def lorentzian_broaden(x_grid, frequencies, intensities, fwhm):
    """
    Apply Lorentzian line-shape broadening to a stick spectrum.

    Each vibrational mode at (frequency, intensity) is broadened as:
        L(x) = intensity * (gamma^2) / ((x - frequency)^2 + gamma^2)
    where gamma = fwhm / 2 (half-width at half-maximum).

    Args:
        x_grid      : 1D array of wavenumber values (cm^-1)
        frequencies : 1D array of vibrational frequencies (cm^-1)
        intensities : 1D array of intensities or activities
        fwhm        : Full-width at half-maximum of the Lorentzian (cm^-1)

    Returns:
        1D array with the broadened spectrum evaluated on x_grid
    """
    gamma = fwhm / 2.0
    spectrum = np.zeros(len(x_grid), dtype=np.float64)
    for freq, intensity in zip(frequencies, intensities):
        spectrum += intensity * (gamma ** 2) / ((x_grid - freq) ** 2 + gamma ** 2)
    return spectrum


def main():
    parser = argparse.ArgumentParser(
        description="Convert chemnet ChemBL CSVs to vibraclip pickle format"
    )
    parser.add_argument(
        "--data_dir",
        required=True,
        help="Directory containing smiles.csv, ir.csv, raman.csv",
    )
    parser.add_argument(
        "--output",
        default="./data/chembl_ir_raman.pkl",
        help="Path for the output pickle file (default: ./data/chembl_ir_raman.pkl)",
    )
    parser.add_argument(
        "--fwhm",
        type=float,
        default=10.0,
        help="Lorentzian FWHM in cm^-1 for spectral broadening (default: 10.0)",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.rstrip("/")
    print(f"Reading data from: {data_dir}")

    smiles_df = pd.read_csv(f"{data_dir}/smiles.csv")
    ir_df = pd.read_csv(f"{data_dir}/ir.csv")
    raman_df = pd.read_csv(f"{data_dir}/raman.csv")

    print(
        f"  smiles: {len(smiles_df)} molecules | "
        f"ir rows: {len(ir_df)} | raman rows: {len(raman_df)}"
    )

    # Build wavenumber grid
    x_grid = np.linspace(X_MIN, X_MAX, N_POINTS)

    # Pre-group by molecule_id for fast lookup
    ir_grouped = ir_df.groupby("molecule_id")
    raman_grouped = raman_df.groupby("molecule_id")

    dataset_dict = {}
    skipped = 0

    for _, row in tqdm(smiles_df.iterrows(), total=len(smiles_df), desc="Processing molecules"):
        mol_id = int(row["molecule_id"])

        # Skip molecules missing spectra data in either file
        if mol_id not in ir_grouped.groups or mol_id not in raman_grouped.groups:
            skipped += 1
            continue

        ir_group = ir_grouped.get_group(mol_id)
        raman_group = raman_grouped.get_group(mol_id)

        ir_spectrum = lorentzian_broaden(
            x_grid,
            ir_group["frequency"].values,
            ir_group["ir_intensity"].values,
            args.fwhm,
        )
        raman_spectrum = lorentzian_broaden(
            x_grid,
            raman_group["frequency"].values,
            raman_group["raman_activity"].values,
            args.fwhm,
        )

        # Stack as shape (2, N_POINTS): row 0 = x_axis, row 1 = y_axis
        dataset_dict[mol_id] = {
            "smile": row["smiles"],
            "n_atoms": int(row["num_atoms"]),
            "ir_spectra": np.vstack([x_grid, ir_spectrum]),
            "raman_spectra": np.vstack([x_grid, raman_spectrum]),
        }

    print(f"\nCreated dataset: {len(dataset_dict)} molecules ({skipped} skipped — missing spectra)")
    print(f"Saving to: {args.output}")
    with open(args.output, "wb") as f:
        pickle.dump(dataset_dict, f, protocol=-1)
    print("Done.")


if __name__ == "__main__":
    main()
