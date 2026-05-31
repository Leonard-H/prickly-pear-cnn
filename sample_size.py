import ast
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATAFRAME_DIR = BASE_DIR / "17" / "dataframes"

INPUT_FILES = {
    "ac_consensus_66": DATAFRAME_DIR / "ac_consensus_66.csv",
    "ac_consensus_90": DATAFRAME_DIR / "ac_consensus_90.csv",
    "ac_consensus_100": DATAFRAME_DIR / "ac_consensus_100.csv",
}
OUTPUT_FILE = DATAFRAME_DIR / "sample_sizes_by_species.csv"


def parse_species(value):
    if isinstance(value, str):
        parsed = ast.literal_eval(value)
        if isinstance(parsed, list):
            return parsed[0]
        return parsed
    if isinstance(value, list):
        return value[0]
    return value


def species_counts(csv_path):
    df = pd.read_csv(csv_path)
    species = df["TrueSpecies"].apply(parse_species)
    return species.value_counts().sort_index()


sample_sizes = pd.concat(
    {name: species_counts(path) for name, path in INPUT_FILES.items()},
    axis=1,
)
sample_sizes = sample_sizes.fillna(0).astype(int)
sample_sizes.index.name = "species"
sample_sizes.to_csv(OUTPUT_FILE)
print(f"Saved sample sizes to {OUTPUT_FILE}")