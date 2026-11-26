from divergence_meter.constants import CONFIG_DIR, DATA_DIR, RESULTS_DIR
from divergence_meter.experiments.classical import run_classical

if __name__ == "__main__":
    print(run_classical(CONFIG_DIR / "exp2_char_lr.json", DATA_DIR / "splits", RESULTS_DIR))
