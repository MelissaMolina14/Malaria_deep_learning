from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import pandas as pd

from src.training import ExperimentConfig, run_benchmark


DEFAULT_CONFIGS = [
    ExperimentConfig(
        experiment_name="exp_01_baseline",
        model_name="baseline_cnn",
        epochs=8,
        batch_size=64,
        learning_rate=1e-3,
    ),
    ExperimentConfig(
        experiment_name="exp_02_residual",
        model_name="residual_cnn",
        epochs=10,
        batch_size=64,
        learning_rate=8e-4,
    ),
    ExperimentConfig(
        experiment_name="exp_03_transfer_resnet18",
        model_name="transfer_resnet18",
        epochs=6,
        batch_size=32,
        learning_rate=1e-3,
    ),
]


if __name__ == "__main__":
    results = run_benchmark(DEFAULT_CONFIGS)
    output_path = ROOT / "reports" / "benchmark_results.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    pd.set_option("display.max_columns", None)
    print(results)
    print(f"Saved results to {output_path}")
