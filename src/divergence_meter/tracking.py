from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


@contextmanager
def mlflow_run(
    run_name: str,
    parameters: dict[str, Any],
    enabled: bool = True,
    tracking_uri: str = "mlruns",
    experiment_name: str = "divergence-meter",
) -> Iterator[Any | None]:
    if not enabled:
        yield None
        return
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name) as run:
        safe_parameters = {key: str(value) if isinstance(value, (list, dict, tuple)) else value for key, value in parameters.items()}
        mlflow.log_params(safe_parameters)
        yield run


def log_outputs(metrics: dict[str, Any], output_dir: Path, enabled: bool) -> None:
    if not enabled:
        return
    import mlflow

    numeric = {key: float(value) for key, value in metrics.items() if isinstance(value, (int, float))}
    mlflow.log_metrics(numeric)
    mlflow.log_artifacts(str(output_dir))
