"""Request handlers of the local web interface (no HTTP code in this module).

Every handler takes a plain ``dict`` (decoded JSON) and returns a JSON-safe
``dict``. Library errors (:class:`ScientificLabError`) become
``{"error": message, "type": ClassName}``; they are reported to the user, never
swallowed. This keeps the logic testable without a server or a browser.
"""

import base64
import dataclasses
import io
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp
from matplotlib.figure import Figure

from scientificlab.constants import list_constants
from scientificlab.mathematics.statistics import (
    confidence_interval_mean,
    correlation,
    describe,
    linear_regression,
    t_test_one_sample,
)
from scientificlab.simulations import (
    SimulationResult,
    simulate_cooling,
    simulate_free_fall,
    simulate_harmonic_oscillator,
    simulate_projectile,
    simulate_rc_circuit,
    simulate_string_wave,
)
from scientificlab.solvers import EquationSolver
from scientificlab.units import convert
from scientificlab.utils.exceptions import InvalidInputError, ScientificLabError
from scientificlab.visualization import (
    plot_functions,
    plot_histogram,
    plot_regression,
    plot_simulation,
    plot_trajectory,
    plot_wave_snapshots,
)

MAX_TEXT = 500
MAX_LINES = 10
MAX_VALUES = 10_000
MAX_FRAMES = 120
MAX_POINTS = 240
_FORMATS = ("svg", "png", "pdf")


@dataclass(frozen=True)
class Param:
    """Description of one input of a simulation form."""

    name: str
    label: str
    default: float | str
    minimum: float = 0.0
    maximum: float = 1.0
    step: float = 0.1
    unit: str = ""
    options: tuple[tuple[str, str], ...] = ()  # (value, label) for selects


# --------------------------------------------------------------------- helpers
def _json_safe(value: Any) -> Any:
    """Recursively convert NumPy/SymPy values to JSON-safe ones (NaN/inf -> None)."""
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, bool | str) or value is None:
        return value
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    return str(value)


def _check_text(text: object, name: str) -> str:
    """Basic input hygiene for strings that SymPy will parse.

    Defense in depth only: the real protection is that the server listens on the
    loopback interface and requires a per-session token (see ``server``).
    """
    if not isinstance(text, str) or not text.strip():
        raise InvalidInputError(f"{name} must be a non-empty text.")
    if len(text) > MAX_TEXT:
        raise InvalidInputError(f"{name} is too long (max {MAX_TEXT} characters).")
    lowered = text.lower()
    if "__" in text or any(w in lowered for w in ("import", "exec", "eval", "open(")):
        raise InvalidInputError(f"{name} contains a forbidden construct.")
    return text


def _number(params: Mapping[str, Any], name: str) -> float:
    value = params.get(name)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidInputError(f"{name} must be a number.")
    return float(value)


def _render(fig: Figure, fmt: str) -> dict[str, str]:
    if fmt not in _FORMATS:
        raise InvalidInputError(f"format must be one of {_FORMATS}.")
    buffer = io.BytesIO()
    fig.savefig(buffer, format=fmt, dpi=150)
    raw = buffer.getvalue()
    if fmt == "svg":
        return {"format": fmt, "data": raw.decode("utf-8")}
    return {"format": fmt, "data": base64.b64encode(raw).decode("ascii")}


def _guard(
    handler: Callable[[Mapping[str, Any]], dict[str, Any]],
) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    def wrapper(params: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(params, Mapping):
            return {"error": "The request body must be a JSON object.", "type": "Bad"}
        try:
            return _json_safe(handler(params))  # type: ignore[no-any-return]
        except ScientificLabError as error:
            return {"error": str(error), "type": type(error).__name__}

    wrapper.__name__ = handler.__name__
    wrapper.__doc__ = handler.__doc__
    return wrapper


# ------------------------------------------------------------------- animation
def _thin(values: np.ndarray, count: int) -> np.ndarray:
    """Pick at most ``count`` evenly spaced entries along the first axis."""
    if values.shape[0] <= count:
        return values
    indices = np.linspace(0, values.shape[0] - 1, count).round().astype(int)
    return np.asarray(values[indices])


def _sig(values: np.ndarray, digits: int = 5) -> list[Any]:
    """Round to ``digits`` significant digits (keeps JSON small), as nested lists."""
    array = np.asarray(values, dtype=float)
    if array.ndim > 1:
        return [_sig(row, digits) for row in array]
    return [float(f"{v:.{digits}g}") for v in array]


def _series_animation(kind: str, result: SimulationResult) -> dict[str, Any] | None:
    """Data for a client-side animation of the trajectory / oscillator."""
    time = np.asarray(result.time, dtype=float)
    if kind == "projectile":
        idx = np.linspace(0, time.size - 1, min(time.size, MAX_POINTS)).round()
        pick = idx.astype(int)
        return {
            "type": "trajectory",
            "time": _sig(time[pick]),
            "x": _sig(result.series["x (m)"][pick]),
            "y": _sig(result.series["y (m)"][pick]),
        }
    if kind == "oscillator":
        pick = np.linspace(0, time.size - 1, min(time.size, MAX_POINTS * 2))
        pick = pick.round().astype(int)
        return {
            "type": "oscillator",
            "time": _sig(time[pick]),
            "position": _sig(result.series["x (m)"][pick]),
        }
    return None


# ----------------------------------------------------------------- simulations
_G = 9.80665

SIMULATION_FORMS: dict[str, tuple[str, tuple[Param, ...]]] = {
    "projectile": (
        "Projectile",
        (
            Param("speed", "Vitesse initiale", 20, 1, 200, 1, "m/s"),
            Param("angle", "Angle de tir", 45, 0, 90, 1, "°"),
            Param("height", "Hauteur de départ", 0, 0, 100, 1, "m"),
            Param("gravity", "Gravité", _G, 0.5, 30, 0.01, "m/s²"),
            Param("drag", "Traînée quadratique c", 0, 0, 0.1, 0.001, "1/m"),
        ),
    ),
    "free_fall": (
        "Chute libre",
        (
            Param("height", "Hauteur", 100, 1, 5000, 1, "m"),
            Param("gravity", "Gravité", _G, 0.5, 30, 0.01, "m/s²"),
            Param("drag", "Traînée quadratique c", 0, 0, 0.1, 0.001, "1/m"),
        ),
    ),
    "oscillator": (
        "Oscillateur harmonique",
        (
            Param("mass", "Masse", 1, 0.1, 20, 0.1, "kg"),
            Param("stiffness", "Raideur du ressort", 100, 1, 1000, 1, "N/m"),
            Param("damping", "Amortissement c", 2, 0, 60, 0.1, "kg/s"),
            Param("x0", "Position initiale", 1, -2, 2, 0.1, "m"),
            Param("v0", "Vitesse initiale", 0, -10, 10, 0.1, "m/s"),
        ),
    ),
    "rc": (
        "Circuit RC",
        (
            Param("source_voltage", "Tension de la source", 5, 0, 24, 0.1, "V"),
            Param("resistance", "Résistance", 1000, 10, 100000, 10, "Ω"),
            Param("capacitance_mf", "Capacité", 1, 0.01, 10, 0.01, "mF"),
            Param(
                "initial_voltage",
                "Tension initiale du condensateur",
                0,
                0,
                24,
                0.1,
                "V",
            ),
        ),
    ),
    "cooling": (
        "Refroidissement (loi de Newton)",
        (
            Param("t0", "Température initiale", 90, -50, 300, 1, "°C"),
            Param("ambient", "Température ambiante", 20, -50, 100, 1, "°C"),
            Param(
                "k_per_min",
                "Constante de refroidissement k",
                0.05,
                0.001,
                1,
                0.001,
                "1/min",
            ),
            Param("minutes", "Durée simulée", 60, 1, 600, 1, "min"),
        ),
    ),
    "wave": (
        "Onde sur une corde",
        (
            Param("length", "Longueur de la corde", 1, 0.1, 10, 0.1, "m"),
            Param("speed", "Vitesse de l'onde", 100, 1, 1000, 1, "m/s"),
            Param(
                "shape",
                "Forme initiale",
                "pluck",
                options=(
                    ("pluck", "Pincement gaussien"),
                    ("mode", "Mode propre"),
                ),
            ),
            Param(
                "position",
                "Position du pincement (fraction)",
                0.3,
                0.05,
                0.95,
                0.01,
                "",
            ),
            Param("mode", "Numéro du mode", 3, 1, 10, 1, ""),
            Param("duration_ms", "Durée simulée", 20, 1, 200, 1, "ms"),
        ),
    ),
}


def _run_simulation(
    kind: str, p: Mapping[str, Any]
) -> tuple[
    list[tuple[str, Figure]],
    dict[str, Any],
    tuple[str, ...],
    str,
    dict[str, Any] | None,
]:
    """Run ``kind``; return (titled figures, summary, notes, method, animation)."""

    def num(name: str) -> float:
        return _number(p, name)

    result: SimulationResult
    if kind == "projectile":
        result = simulate_projectile(
            num("speed"),
            num("angle"),
            height=num("height"),
            gravity=num("gravity"),
            drag=num("drag"),
        )
        figures = [
            ("Trajectoire", plot_trajectory(result)),
            ("Vitesses", plot_simulation(result, ["vx (m/s)", "vy (m/s)"])),
        ]
    elif kind == "free_fall":
        result = simulate_free_fall(
            num("height"), gravity=num("gravity"), drag=num("drag")
        )
        figures = [("Chute", plot_simulation(result))]
    elif kind == "oscillator":
        result = simulate_harmonic_oscillator(
            num("mass"),
            num("stiffness"),
            damping=num("damping"),
            initial_position=num("x0"),
            initial_velocity=num("v0"),
        )
        figures = [("Mouvement", plot_simulation(result))]
    elif kind == "rc":
        result = simulate_rc_circuit(
            num("source_voltage"),
            num("resistance"),
            num("capacitance_mf") * 1e-3,
            initial_voltage=num("initial_voltage"),
        )
        figures = [
            ("Circuit", plot_simulation(result, ["voltage (V)", "current (A)"])),
            (
                "Énergie",
                plot_simulation(
                    result,
                    [
                        "stored energy (J)",
                        "dissipated energy (J)",
                        "supplied energy (J)",
                    ],
                ),
            ),
        ]
    elif kind == "cooling":
        t0 = float(convert(num("t0"), "degC", "K").magnitude)
        ta = float(convert(num("ambient"), "degC", "K").magnitude)
        k = num("k_per_min") / 60.0
        kelvin = simulate_cooling(t0, ta, k, duration=num("minutes") * 60.0)
        celsius = kelvin.series["temperature (K)"] - 273.15
        summary = {
            key: val
            for key, val in kelvin.summary.items()
            if key != "final_temperature"
        }
        summary["final_temperature_c"] = float(celsius[-1])
        result = dataclasses.replace(
            kelvin, series={"temperature (°C)": celsius}, summary=summary
        )
        figures = [("Température", plot_simulation(result))]
    elif kind == "wave":
        length = num("length")
        speed = num("speed")
        if p.get("shape") == "mode":
            n = int(num("mode"))

            def shape(x: np.ndarray) -> np.ndarray:
                return np.sin(n * np.pi * x / length)
        else:
            centre, width = num("position") * length, 0.05 * length

            def shape(x: np.ndarray) -> np.ndarray:
                # Subtract the (tiny) end values so the data vanishes at both ends.
                g = np.exp(-(((x - centre) / width) ** 2))
                return np.asarray(g - g[0] * (1 - x / length) - g[-1] * (x / length))

        wave = simulate_string_wave(
            length, speed, shape, duration=num("duration_ms") * 1e-3, nx=201
        )
        drift = float((wave.energy.max() - wave.energy.min()) / wave.energy.mean())
        summary = {**wave.summary, "energy_relative_drift": drift}
        frames = _thin(wave.displacement, MAX_FRAMES)
        animation = {
            "type": "wave",
            "x": _sig(wave.x),
            "time": _sig(_thin(wave.time, MAX_FRAMES)),
            "frames": _sig(frames),
        }
        return (
            [("Profils", plot_wave_snapshots(wave))],
            summary,
            wave.notes,
            wave.method,
            animation,
        )
    else:
        raise InvalidInputError(f"Unknown simulation {kind!r}.")
    return (
        figures,
        dict(result.summary),
        result.notes,
        result.method,
        _series_animation(kind, result),
    )


@_guard
def simulate(params: Mapping[str, Any]) -> dict[str, Any]:
    """Run a simulation and return titled figures, summary, notes and method."""
    kind = params.get("kind")
    if kind not in SIMULATION_FORMS:
        raise InvalidInputError(f"Unknown simulation {kind!r}.")
    values = params.get("values", {})
    if not isinstance(values, Mapping):
        raise InvalidInputError("values must be an object.")
    fmt = str(params.get("format", "svg"))
    figures, summary, notes, method, animation = _run_simulation(str(kind), values)
    return {
        "figures": [{"title": t, **_render(f, fmt)} for t, f in figures],
        "summary": summary,
        "notes": list(notes),
        "method": method,
        "animation": animation,
    }


# ------------------------------------------------------------------ the others
@_guard
def schema(_params: Mapping[str, Any]) -> dict[str, Any]:
    """Describe the simulation forms so the page can build them."""
    return {
        "simulations": {
            key: {"title": title, "params": [dataclasses.asdict(p) for p in plist]}
            for key, (title, plist) in SIMULATION_FORMS.items()
        }
    }


@_guard
def constants(_params: Mapping[str, Any]) -> dict[str, Any]:
    """List all physical constants with unit, uncertainty and source."""
    return {
        "constants": [
            {
                "key": c.key,
                "name": c.name,
                "symbol": c.symbol,
                "value": c.value,
                "unit": c.unit,
                "uncertainty": c.uncertainty,
                "exact": c.exact,
                "edition": c.edition,
            }
            for c in list_constants()
        ]
    }


@_guard
def convert_units(params: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a value between units (checked dimensions)."""
    result = convert(
        _number(params, "value"),
        _check_text(params.get("from"), "from"),
        _check_text(params.get("to"), "to"),
    )
    return {"value": float(result.magnitude), "text": str(result)}


def _solution_view(s: sp.Expr) -> dict[str, Any]:
    try:
        number = complex(sp.N(s))
        numeric: Any = number.real if number.imag == 0 else str(number)
    except TypeError:
        numeric = None
    return {"exact": str(s), "numeric": numeric}


@_guard
def solve(params: Mapping[str, Any]) -> dict[str, Any]:
    """Solve one equation (one line) or a system (several lines)."""
    raw = params.get("equations")
    if not isinstance(raw, Sequence) or isinstance(raw, str) or not raw:
        raise InvalidInputError("equations must be a non-empty list of texts.")
    if len(raw) > MAX_LINES:
        raise InvalidInputError(f"At most {MAX_LINES} equations.")
    equations = [_check_text(e, "equation") for e in raw]
    values = params.get("values") or {}
    if not isinstance(values, Mapping):
        raise InvalidInputError("values must be an object.")
    solver = EquationSolver(domain=str(params.get("domain", "real")))
    variable = params.get("variable") or None
    guess = params.get("initial_guess")
    if len(equations) == 1:
        single = solver.solve(
            equations[0],
            None if variable is None else str(variable),
            values=values,
            initial_guess=None if guess in (None, "") else float(guess),
        )
        return {
            "kind": "equation",
            "variable": single.variable,
            "solutions": [_solution_view(s) for s in single.solutions],
            "method": single.method,
            "exact": single.exact,
            "complete": single.complete,
            "verified": single.verified,
            "warnings": list(single.warnings),
        }
    system = solver.solve_system(equations, values=values)
    return {
        "kind": "system",
        "variables": list(system.variables),
        "solutions": [
            {name: _solution_view(v) for name, v in sol.items()}
            for sol in system.solutions
        ],
        "method": system.method,
        "exact": system.exact,
        "complete": system.complete,
        "verified": system.verified,
        "warnings": list(system.warnings),
    }


@_guard
def plot_expressions(params: Mapping[str, Any]) -> dict[str, Any]:
    """Plot one or more expressions in ``x`` over a range."""
    raw = params.get("expressions")
    if not isinstance(raw, Sequence) or isinstance(raw, str) or not raw:
        raise InvalidInputError("expressions must be a non-empty list of texts.")
    if len(raw) > MAX_LINES:
        raise InvalidInputError(f"At most {MAX_LINES} expressions.")
    expressions = [_check_text(e, "expression") for e in raw]
    limits = None
    if params.get("ymin") not in (None, "") and params.get("ymax") not in (None, ""):
        limits = (_number(params, "ymin"), _number(params, "ymax"))
    fig = plot_functions(
        expressions, (_number(params, "xmin"), _number(params, "xmax")), y_limits=limits
    )
    return _render(fig, str(params.get("format", "svg")))


# ------------------------------------------------------------------- statistics
_TOKEN_SPLIT = re.compile(r"[\s;]+")
_DECIMAL_COMMA = re.compile(r"^[-+]?\d+,\d+(?:[eE][-+]?\d+)?$")


def parse_numbers(text: object, name: str) -> list[float]:
    """Read numbers typed by a person (no ``eval``).

    Separators: spaces, line breaks, semicolons. A comma between two digits
    (``3,5``) is a **decimal comma**; commas followed by a space or ending a token
    (``1, 2, 3``) separate values. Anything unreadable is an error, never skipped.

    Raises:
        InvalidInputError: Not text, too long, unreadable token, non-finite value,
            or more than ``MAX_VALUES`` numbers.
    """
    if isinstance(text, Sequence) and not isinstance(text, str):
        text = " ".join(str(v) for v in text)
    if not isinstance(text, str):
        raise InvalidInputError(f"{name} must be text with numbers.")
    if len(text) > 100_000:
        raise InvalidInputError(f"{name} is too long.")
    numbers: list[float] = []
    for token in _TOKEN_SPLIT.split(text.strip()):
        if not token:
            continue
        pieces = (
            [token.replace(",", ".")]
            if _DECIMAL_COMMA.match(token)
            else [t for t in token.split(",") if t]
        )
        for piece in pieces:
            try:
                value = float(piece)
            except ValueError as error:
                raise InvalidInputError(
                    f"{name}: unreadable value {piece[:20]!r}."
                ) from error
            if not math.isfinite(value):
                raise InvalidInputError(f"{name}: values must be finite.")
            numbers.append(value)
    if len(numbers) > MAX_VALUES:
        raise InvalidInputError(f"{name}: at most {MAX_VALUES} values.")
    return numbers


@_guard
def statistics(params: Mapping[str, Any]) -> dict[str, Any]:
    """Describe a sample; optionally test its mean and regress ``y`` on ``x``.

    ``data`` is always required. With ``y`` too, ``data`` is ``x`` and a linear
    regression is added. ``popmean`` adds a one-sample t-test.
    """
    fmt = str(params.get("format", "svg"))
    data = parse_numbers(params.get("data"), "data")
    level = 0.95 if params.get("level") in (None, "") else _number(params, "level")
    bins = 10 if params.get("bins") in (None, "") else int(_number(params, "bins"))
    if not 1 <= bins <= 200:
        raise InvalidInputError("bins must be between 1 and 200.")
    summary = describe(data)
    interval = confidence_interval_mean(data, level)
    result: dict[str, Any] = {
        "summary": {
            **dataclasses.asdict(summary),
            "interquartile_range": summary.interquartile_range,
        },
        "confidence_interval": dataclasses.asdict(interval),
        "ttest": None,
        "regression": None,
        "notes": [
            "Écart type et variance d'échantillon (dénominateur n - 1). "
            "L'intervalle de confiance est celui de la moyenne (loi de Student)."
        ],
    }
    figures: list[tuple[str, Figure]] = [
        ("Histogramme", plot_histogram(data, bins=bins))
    ]
    if params.get("popmean") not in (None, ""):
        test = t_test_one_sample(data, _number(params, "popmean"))
        result["ttest"] = {
            "name": test.name,
            "statistic": test.statistic,
            "p_value": test.p_value,
            "df": test.df,
            "assumptions": list(test.assumptions),
        }
    if params.get("y") not in (None, ""):
        y = parse_numbers(params.get("y"), "y")
        if len(y) != len(data):
            raise InvalidInputError(
                f"x and y must have the same number of values, got {len(data)} and "
                f"{len(y)}."
            )
        fit = linear_regression(data, y)
        result["regression"] = {
            **dataclasses.asdict(fit),
            "correlation": correlation(data, y),
        }
        figures.append(("Régression linéaire", plot_regression(data, y, fit)))
    result["figures"] = [{"title": t, **_render(f, fmt)} for t, f in figures]
    return result


HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "schema": schema,
    "constants": constants,
    "convert": convert_units,
    "solve": solve,
    "plot": plot_expressions,
    "simulate": simulate,
    "statistics": statistics,
}
