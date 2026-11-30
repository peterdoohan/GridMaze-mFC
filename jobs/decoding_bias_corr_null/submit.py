"""
SLURM submission for theta_mod/decoding_bias_corr.get_null_corr_df: one job per circular-shift mode, each running
N_SHIFTS shifts over all sessions of the real run and saving one combined file to
RESULTS_PATH/theta_mod/decoding_bias_corr_null_<mode>.parquet:
    "joint"     all units shifted against behaviour by one offset
    "separate"  place- and distance-tuned pools shifted by independent offsets
~800 core-h per mode (109 sessions x 1000 shifts x ~27 s per session run on backfill nodes), so each job asks for
32 CPUs (~26 h) and ~1.2 GB per worker. On 2026-11-27 the cpu partition was drained/down (and has only 20-CPU nodes),
so jobs go to cpu_backfill (CPU jobs on GPU nodes; they can be pre-empted and requeued, which restarts them). 64-CPU
requests waited long for a free node there, hence 32.

Usage (from experiment/code):
    python -c "from jobs.decoding_bias_corr_null.submit import submit_all; submit_all()"
@peterdoohan
"""

# %% Imports
import os
from pathlib import Path

from GridMaze.analysis.theta_mod.decoding_bias_corr import RESULTS_DIR

# %% Global Variables

SHIFT_MODES = ["joint", "separate"]
N_SHIFTS = 1000
N_CPUS = 32  # parallel (session, chunk of shifts) tasks

# %% Functions


def submit_all():
    """Write and sbatch one SLURM script per shift mode, skipping modes already saved."""
    for folder in ["slurm", "out", "err"]:
        Path(f"jobs/decoding_bias_corr_null/{folder}").mkdir(parents=True, exist_ok=True)
    for shift_mode in SHIFT_MODES:
        job_name = f"decoding_bias_corr_null_{shift_mode}"
        if (RESULTS_DIR / f"{job_name}.parquet").exists():
            print(f"skipping {job_name}: already saved")
            continue
        script = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output=jobs/decoding_bias_corr_null/out/{job_name}.out
#SBATCH --error=jobs/decoding_bias_corr_null/err/{job_name}.err
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task={N_CPUS}
#SBATCH -p cpu_backfill
#SBATCH --mem=64GB
#SBATCH --time=48:00:00

module load miniconda
conda deactivate
conda activate goalNav_mEC
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python -u <<EOF
from GridMaze.analysis.theta_mod import decoding_bias_corr as bc
bc.get_null_corr_df(shift_mode="{shift_mode}", n_shifts={N_SHIFTS}, n_jobs={N_CPUS}, save=True)
EOF
"""
        script_path = Path(f"jobs/decoding_bias_corr_null/slurm/{job_name}.sh")
        script_path.write_text(script)
        print(f"submitting {job_name}")
        os.system(f"sbatch {script_path}")
