"""
Script for (re)generating the theta analysis data structures in GridMaze/analysis/processing/populate_analysis_data.py,
one SLURM job per maze session. Overwrites only the files listed in THETA_DATA_STRUCTURES (old versions from 2025-07
are backed up in data/analysis_data_backups/theta_2025-07). Run from experiment/code.
@peterdoohan
"""

# %% Imports
import os
import json

# %% Global Variables
from GridMaze.paths import EXPERIMENT_INFO_PATH, PROCESSED_DATA_PATH, ANALYSIS_DATA_PATH

with open(EXPERIMENT_INFO_PATH / "subject_IDs.json", "r") as input_file:
    SUBJECT_IDS = json.load(input_file)

# order matters: theta modulation metrics are computed from the saved theta spike counts
THETA_DATA_STRUCTURES = [
    "frames.thetaSpikeCounts.parquet",
    "frames.thetaPhaseOccupancy.parquet",
    "clusters.thetaModulationMetrics.parquet",
]

# %% Functions


def HPC_populate_theta_analysis_data(overwrite=True):
    """Submit one job per maze session."""
    for folder in ["out", "err", "slurm"]:
        os.makedirs(f"jobs/populate_theta_analysis_data/{folder}", exist_ok=True)
    for subject_ID in SUBJECT_IDS:
        for processed_data_path in sorted((PROCESSED_DATA_PATH / subject_ID).glob("*.maze")):
            script_path = get_SLURM_script(subject_ID, processed_data_path.name, overwrite)
            print(f"submitting {subject_ID} {processed_data_path.name} to HPC")
            os.system(f"chmod +x {script_path}")
            os.system(f"sbatch {script_path}")
    return print("All sessions submitted to HPC")


def get_SLURM_script(subject_ID, session_folder, overwrite):
    job_name = f"{subject_ID}_{session_folder}"
    script = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output=jobs/populate_theta_analysis_data/out/{job_name}.out
#SBATCH --error=jobs/populate_theta_analysis_data/err/{job_name}.err
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH -p cpu_backfill
#SBATCH --mem=32GB
#SBATCH --time=01:00:00

module load miniconda
conda deactivate
conda activate goalNav_mEC

python <<EOF
from pathlib import Path
from GridMaze.analysis.processing import populate_analysis_data as pad
pad.populate_analysis_data_single_session(
    Path('{(PROCESSED_DATA_PATH / subject_ID / session_folder).resolve()}'),
    Path('{(ANALYSIS_DATA_PATH / subject_ID / session_folder).resolve()}'),
    data_structures={THETA_DATA_STRUCTURES},
    overwrite={overwrite},
)
EOF
"""
    script_path = f"jobs/populate_theta_analysis_data/slurm/{job_name}.sh"
    with open(script_path, "w") as f:
        f.write(script)
    return script_path
