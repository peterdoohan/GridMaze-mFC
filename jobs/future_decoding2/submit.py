"""
SLURM submission for place_direction/future_decoding2.get_decoding_df: one job per parameter set in PARAM_SETS, each
decoding all late maze_1 / maze_2 sessions and saving to RESULTS_PATH/place_direction/future_decoding2*.parquet (file
named by the params, as get_decoding_df):
    {}                          the improved analysis (baseline = current place-direction + previous place)
    {"previous_place": False}   the control without the previous place (the original baseline)
Each session's 12 offsets run in parallel, so each job asks for 12 CPUs. On 2026-11-25 the cpu partition was down and
gpu_lowp did not backfill CPU-only jobs, so jobs go to cpu_backfill (CPU jobs on GPU nodes; they can be pre-empted and
requeued if higher priority jobs need the CPUs, which restarts them). ~3 h per job expected with 10 folds, 12 h limit.

Usage (from experiment/code):
    python -c "from jobs.future_decoding2.submit import submit_all; submit_all()"
@peterdoohan
"""

# %% Imports
import os
from pathlib import Path

from GridMaze.analysis.place_direction.future_decoding2 import RESULTS_DIR

# %% Global Variables

PARAM_SETS = [{}, {"previous_place": False}]
N_CPUS = 12  # one per decoding offset

# %% Functions


def submit_all():
    """Write and sbatch one SLURM script per entry in PARAM_SETS, skipping parameter sets already saved."""
    for folder in ["slurm", "out", "err"]:
        Path(f"jobs/future_decoding2/{folder}").mkdir(parents=True, exist_ok=True)
    for params in PARAM_SETS:
        job_name = "future_decoding2" + "".join(f"_{key}-{value}" for key, value in sorted(params.items()))
        if (RESULTS_DIR / f"{job_name}.parquet").exists():
            print(f"skipping {job_name}: already saved")
            continue
        params_str = "".join(f", {key}={value!r}" for key, value in params.items())
        script = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output=jobs/future_decoding2/out/{job_name}.out
#SBATCH --error=jobs/future_decoding2/err/{job_name}.err
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task={N_CPUS}
#SBATCH -p cpu_backfill
#SBATCH --mem=32GB
#SBATCH --time=12:00:00

module load miniconda
conda deactivate
conda activate goalNav_mEC

python -u <<EOF
from GridMaze.analysis.place_direction import future_decoding2 as fd2
fd2.get_decoding_df(save=True, n_jobs={N_CPUS}{params_str})
EOF
"""
        script_path = Path(f"jobs/future_decoding2/slurm/{job_name}.sh")
        script_path.write_text(script)
        print(f"submitting {job_name}")
        os.system(f"sbatch {script_path}")
