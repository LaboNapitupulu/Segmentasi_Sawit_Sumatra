"""Run the registered nested cross-validation and full-data refits.

Finished fits in ``artifacts/`` are kept, so an interrupted run can be resumed.
"""

from oilpalm.config import load_experiment
from oilpalm.dataset import load_cohort
from oilpalm.training import run_experiment

if __name__ == "__main__":
    print(run_experiment(load_cohort(), load_experiment())["full_data"])
