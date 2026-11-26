from divergence_meter.constants import CONFIG_DIR, DATA_DIR, RESULTS_DIR
from divergence_meter.experiments.neural import run_neural

if __name__ == "__main__":
    print(run_neural(CONFIG_DIR / "exp4_char_cnn.json", DATA_DIR / "splits", RESULTS_DIR))
