from pathlib import Path
from math import isfinite
import tomllib

_PARAMETERS_PATH = Path(__file__).resolve().parent / "parameters.toml"
_REQUIRED_PARAMETERS = {
    "sigmoid_steepness",
    "sigmoid_midpoint",
    "adaptive_weight_coefficient",
    "adaptation_exponent",
    "interaction_coefficient",
    "output_exponent",
    "stability_epsilon",
}

def load_toml(path: Path) -> dict[str, int | float]:
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)

        if not data:
            raise RuntimeError(f"{path.name} is empty")

        values = data.get("parameters")
        if not isinstance(values, dict):
            raise RuntimeError(f"{path.name} must define a [parameters] table")

        missing = _REQUIRED_PARAMETERS - values.keys()
        unexpected = values.keys() - _REQUIRED_PARAMETERS
        if missing or unexpected:
            details = []
            if missing:
                details.append(f"missing: {', '.join(sorted(missing))}")
            if unexpected:
                details.append(f"unknown: {', '.join(sorted(unexpected))}")
            raise RuntimeError(f"Invalid parameters in {path.name} ({'; '.join(details)})")

        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
                raise RuntimeError(f"Parameter '{name}' in {path.name} must be a finite number")

        positive = ("sigmoid_steepness", "adaptation_exponent", "output_exponent")
        non_negative = ("adaptive_weight_coefficient", "interaction_coefficient")
        
        for name in positive:
            if values[name] <= 0:
                raise RuntimeError(f"Parameter '{name}' in {path.name} must be greater than zero")

        for name in non_negative:
            if values[name] < 0:
                raise RuntimeError(f"Parameter '{name}' in {path.name} must be non-negative")

        if not 0 < values["sigmoid_midpoint"] < 1:
            raise RuntimeError(f"Parameter 'sigmoid_midpoint' in {path.name} must be in (0, 1)")

        if not 0 < values["stability_epsilon"] < 0.5:
            raise RuntimeError(f"Parameter 'stability_epsilon' in {path.name} must be in (0, 0.5)")

        return values

    except FileNotFoundError:
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        ) from None

    except tomllib.TOMLDecodeError as e:
        raise RuntimeError(
            f"Error parsing {path.name}: {e}"
        ) from e

parameters = load_toml(_PARAMETERS_PATH)
