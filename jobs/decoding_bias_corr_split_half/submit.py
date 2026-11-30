"""
SLURM submission for theta_mod/decoding_bias_corr.get_split_half_df: one job running N_DRAWS random split-halves of
the place- and distance-tuned pools over all sessions of the real run and saving
RESULTS_PATH/theta_mod/decoding_bias_corr_split_half_df.parquet.
~11 core-h (109 sessions x 10 draws x 2 half-pool runs; one session per task, ~1.2 GB per worker), so 32 CPUs gives
~30-40 min. Short enough for cpu_backfill (pre-emption restarts the job; the cpu partition was down on 2026-11-28).

Usage (from experiment/code):
    python -c "from jobs.decoding_bias_corr_split_half.submit import submit; submit()"
@peterdoohan
"""

# %% Imports
import os
from pathlib import Path

from GridMaze.analysis.theta_mod.decoding_bias_corr import RESULTS_DIR

# %% Global Variables

N_DRAWS = 10
N_CPUS = 32  # parallel sessions

# %% Functions


def submit():
    """Write and sbatch the SLURM script, unless the results are already saved."""
    for folder in ["slurm", "out", "err"]:
        Path(f"jobs/decoding_bias_corr_split_half/{folder}").mkdir(parents=True, exist_ok=True)
    job_name = "decoding_bias_corr_split_half"
    if (RESULTS_DIR / f"{job_name}_df.parquet").exists():
        print(f"skipping {job_name}: already saved")
        return
    script = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output=jobs/decoding_bias_corr_split_half/out/{job_name}.out
#SBATCH --error=jobs/decoding_bias_corr_split_half/err/{job_name}.err
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task={N_CPUS}
#SBATCH -p cpu_backfill
#SBATCH --mem=64GB
#SBATCH --time=4:00:00

module load miniconda
conda deactivate
conda activate goalNav_mEC
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python -u <<EOF
from GridMaze.analysis.theta_mod import decoding_bias_corr as bc
bc.get_split_half_df(n_draws={N_DRAWS}, n_jobs={N_CPUS}, save=True)
EOF
"""
    script_path = Path(f"jobs/decoding_bias_corr_split_half/slurm/{job_name}.sh")
    script_path.write_text(script)
    print(f"submitting {job_name}")
    os.system(f"sbatch {script_path}")
