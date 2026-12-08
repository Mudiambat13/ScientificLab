"""Generate the tutorial notebooks in notebooks/ (run from the repository root).

The notebooks are executed by ``tests/test_notebooks.py``, so every printed
number below is checked against the library. Regenerate after editing:

    python scripts/make_notebooks.py
"""

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

OUT = Path(__file__).resolve().parents[1] / "notebooks"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text: str):
    return nbf.v4.new_code_cell(text.strip("\n"))


SHOW_FIGURES = code("""
# ScientificLab figures are plain matplotlib Figure objects (no pyplot state).
# This registers an inline PNG display for them in Jupyter.
from IPython import get_ipython
from IPython.core.pylabtools import print_figure
from matplotlib.figure import Figure

get_ipython().display_formatter.formatters["image/png"].for_type(
    Figure, lambda fig: print_figure(fig, "png", bbox_inches="tight")
)
""")

NOTEBOOKS: dict[str, list] = {}

NOTEBOOKS["01_quickstart.ipynb"] = [
    md("""
# ScientificLab - quick start

Constants with their uncertainty, unit conversion, equation solving and basic
statistics. Every result is a real calculation; exceptions are explicit.
"""),
    SHOW_FIGURES,
    md("## Physical constants (CODATA 2022 / SI 2019)"),
    code("""
from scientificlab.constants import get_constant

G = get_constant("G")
print(G)
print("exact?", G.exact, "| relative uncertainty:", f"{G.relative_uncertainty:.2e}")
print(get_constant("speed of light"))
"""),
    md("## Units: dimensions are checked"),
    code("""
from scientificlab.units import convert
from scientificlab.utils.exceptions import UnitError

print(convert(100, "km/h", "m/s"))
print(convert(25, "degC", "K"))
try:
    convert(1, "m", "s")
except UnitError as error:
    print("refused:", error)
"""),
    md("""
## Solving equations

The result says what is guaranteed: `exact` (symbolic), `complete` (all
solutions found) and `verified` (checked by substitution).
"""),
    code("""
from scientificlab.solvers import solve_equation

result = solve_equation("x**2 - 5*x + 6 = 0")
print(result.solutions, "| exact:", result.exact, "complete:", result.complete,
      "verified:", result.verified)
"""),
    md("## Statistics"),
    code("""
from scientificlab.mathematics.statistics import describe, confidence_interval_mean

data = [2, 4, 4, 4, 5, 5, 7, 9]
summary = describe(data)
print("mean", summary.mean, "| sample SD", round(summary.standard_deviation, 4))
ci = confidence_interval_mean(data)
print(f"95 % CI for the mean: [{ci.lower:.3f}, {ci.upper:.3f}]")
"""),
    md("## Plots poles as gaps, never joined"),
    code("""
from scientificlab.visualization import plot_functions

plot_functions(["1/x", "sin(x)/x"], (-10, 10), y_limits=(-5, 5))
"""),
]

NOTEBOOKS["02_simulations.ipynb"] = [
    md("""
# Simulations

Closed forms are used when they exist (oscillator, RC circuit, cooling);
otherwise a documented numerical method (RK45 for drag, leapfrog for the wave).
Each result states its `method` and `notes`.
"""),
    SHOW_FIGURES,
    md("## Projectile with and without air drag"),
    code("""
from scientificlab.simulations import simulate_projectile
from scientificlab.visualization import plot_trajectory

vacuum = simulate_projectile(30, 45)
drag = simulate_projectile(30, 45, drag=0.02)
print("range in vacuum:", round(vacuum.summary["range"], 2), "m")
print("range with drag:", round(drag.summary["range"], 2), "m")
print(drag.method)
plot_trajectory(drag)
"""),
    md("## Damped oscillator: the three regimes"),
    code("""
from scientificlab.simulations import simulate_harmonic_oscillator

for damping in (2.0, 20.0, 60.0):
    run = simulate_harmonic_oscillator(1.0, 100.0, damping=damping)
    print(f"c = {damping:>4}: {run.summary['regime']}, zeta = {run.summary['damping_ratio']:.2f}")
"""),
    md("## Wave on a string: reflection flips the sign"),
    code("""
import numpy as np
from scientificlab.simulations import simulate_string_wave
from scientificlab.visualization import plot_wave_snapshots

def pulse(x):
    return np.exp(-(((x - 0.3) / 0.05) ** 2))

wave = simulate_string_wave(1.0, 100.0, pulse, duration=0.02, nx=401, courant=1.0)
drift = (wave.energy.max() - wave.energy.min()) / wave.energy.mean()
print("energy drift:", f"{drift:.1e}")
plot_wave_snapshots(wave)
"""),
    md("""
## Honest errors

An unphysical request raises an explicit exception rather than returning a
meaningless number.
"""),
    code("""
from scientificlab.utils.exceptions import InvalidInputError

try:
    simulate_projectile(30, 120)
except InvalidInputError as error:
    print("refused:", error)
"""),
]

NOTEBOOKS["03_statistics.ipynb"] = [
    md("""
# Statistics and hypothesis tests

All values are checked against `scipy.stats` in the test suite.
A p-value is the probability, **if the null hypothesis were true**, of a result at
least as extreme as the one observed. It is not the probability that the null
hypothesis is true.
"""),
    SHOW_FIGURES,
    md("## Linear regression"),
    code("""
from scientificlab.mathematics.statistics import linear_regression
from scientificlab.visualization import plot_regression

x = [1, 2, 3, 4, 5]
y = [2.1, 3.9, 6.2, 7.8, 10.1]
fit = linear_regression(x, y)
print(f"slope = {fit.slope:.3f} +/- {fit.slope_stderr:.3f}, R2 = {fit.r_squared:.4f}")
plot_regression(x, y, fit)
"""),
    md("## Comparing two groups (Welch t-test, unequal variances allowed)"),
    code("""
import numpy as np
from scientificlab.mathematics.statistics import t_test_welch

rng = np.random.default_rng(42)
control = rng.normal(10.0, 2.0, 30)
treated = rng.normal(11.5, 3.0, 28)
test = t_test_welch(control, treated)
print(f"t = {test.statistic:.3f}, df = {test.df:.1f}, p = {test.p_value:.4f}")
print("reject H0 at 5 %:", test.reject(0.05))
print("assumptions:", *test.assumptions, sep="\\n  - ")
"""),
    md("## Chi-square tests"),
    code("""
from scientificlab.mathematics.statistics import (
    chi_square_goodness_of_fit,
    chi_square_independence,
)

die = chi_square_goodness_of_fit([5, 8, 9, 8, 10, 20])
print(f"fair die? chi2 = {die.statistic}, p = {die.p_value:.4f}")

table = [[30, 20, 25], [15, 35, 40]]
independence = chi_square_independence(table)
print(f"independence: chi2 = {independence.statistic:.3f}, df = {independence.df:.0f}, "
      f"p = {independence.p_value:.4f}")
"""),
    md("""
Small expected counts make the chi-square approximation unreliable; the library
warns (`ApproximationWarning`) instead of staying silent.
"""),
    code("""
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    chi_square_goodness_of_fit([2, 3, 1])
print(caught[0].category.__name__, "-", caught[0].message)
"""),
    md("## One-way ANOVA"),
    code("""
from scientificlab.mathematics.statistics import anova_oneway

anova = anova_oneway([[1, 2, 3], [2, 3, 4], [3, 4, 5]])
print(f"F = {anova.statistic}, df = {anova.df}, p = {anova.p_value:.4f}")
"""),
]

NOTEBOOKS["04_uncertainty.ipynb"] = [
    md("""
# Measurement uncertainty

`Measure(value, error)` carries a **standard uncertainty** (one standard
deviation). Arithmetic propagates independent uncertainties to first order.
"""),
    md("## Measuring g with a pendulum: g = 4 pi^2 L / T^2"),
    code("""
import math
from scientificlab.uncertainty import Measure, propagate

length = Measure(1.000, 0.002)   # m
period = Measure(2.007, 0.005)   # s

g = 4 * math.pi**2 * length / period**2
print("g =", g, "m/s^2")
print("same result via propagate():", propagate(lambda l, t: 4 * math.pi**2 * l / t**2, length, period))
"""),
    md("Is it compatible with the standard value 9.80665 m/s^2?"),
    code("""
from scientificlab.constants import STANDARD_GRAVITY

print("compatible within 2 sigma:", g.is_compatible_with(Measure(STANDARD_GRAVITY), coverage=2))
"""),
    md("""
## Checking the first-order approximation

First-order propagation is accurate for small relative uncertainties. Monte Carlo
sampling captures non-linearity: for `x**2` with `x = 1 +/- 0.5` the mean is
1.25, not 1.
"""),
    code("""
import warnings
from scientificlab.uncertainty import monte_carlo

x = Measure(1.0, 0.5)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    first_order = propagate(lambda a: a**2, x)
sampled = monte_carlo(lambda a: a**2, x, samples=200_000, seed=1)
print("first order:", first_order.value, "+/-", round(first_order.error, 3))
print("Monte Carlo:", round(sampled.value, 2), "+/-", round(sampled.error, 3))
"""),
    md("""
## Combining measurements

An inverse-variance weighted mean gives a smaller uncertainty than any single
measurement.
"""),
    code("""
from scientificlab.uncertainty import weighted_mean

print(weighted_mean([Measure(10.0, 1.0), Measure(12.0, 2.0)]))
"""),
    md("""
## Limitation: correlations are not tracked

Operators treat operands as independent, so `x - x` is *not* exactly zero.
Use `propagate` on the whole formula when a quantity appears twice.
"""),
    code("""
x = Measure(10.0, 0.3)
print("x - x           :", x - x)
print("propagate(a - a):", propagate(lambda a: a - a, x))
"""),
]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        notebook = nbf.v4.new_notebook()
        notebook.cells = cells
        notebook.metadata["kernelspec"] = {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
        # Store the outputs so the notebooks render with results on GitHub.
        NotebookClient(
            notebook, timeout=180, resources={"metadata": {"path": str(OUT)}}
        ).execute()
        nbf.validate(notebook)
        nbf.write(notebook, OUT / name)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
