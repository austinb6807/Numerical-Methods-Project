import numpy as np
import matplotlib.pyplot as plt

from inputs import Di, Do, T_am, T_f, cp, hi, ho, kw, mdot, pipe_length
from solver import euler, improved_euler, runge_kutta


ERROR_TOLERANCE = 0.0001
INITIAL_STEP_SIZE = pipe_length
MAX_REFINEMENTS = 50

R_TOTAL = (
    1 / (hi * np.pi * Di)
    + np.log(Do / Di) / (2 * np.pi * kw)
    + 1 / (ho * np.pi * Do)
)

METHODS = [
    ("Euler", euler, 1),
    ("Improved Euler", improved_euler, 2),
    ("RK4", runge_kutta, 4),
]


def exact_solution(x):
    return T_am + (T_f - T_am) * np.exp(-x / (mdot * cp * R_TOTAL))


def compare_step_size(method, h, slopes_per_step):
    step_count = max(1, int(np.ceil(pipe_length / h)))
    actual_h = pipe_length / step_count

    def slope(x, temperature):
        return -(temperature - T_am) / (mdot * cp * R_TOTAL)

    end_time = np.nextafter(pipe_length + actual_h, np.inf)
    positions, temperatures = method(slope, 0, actual_h, [T_f], end_time)
    errors = np.abs(exact_solution(positions) - temperatures[:, 0])

    error = np.max(errors)
    slope_evaluations = step_count * slopes_per_step
    return error, actual_h, slope_evaluations


def find_step_sizes():
    print(f"Step size and slope evaluations (error tolerance: {ERROR_TOLERANCE} K)")
    graph_data = []

    for name, method, slopes_per_step in METHODS:
        h = INITIAL_STEP_SIZE
        computation_counts = []
        errors = []

        for _ in range(MAX_REFINEMENTS):
            error, actual_h, slope_evaluations = compare_step_size(
                method, h, slopes_per_step
            )
            computation_counts.append(slope_evaluations)
            errors.append(error)

            if error <= ERROR_TOLERANCE:
                print(f"{name}: step size h = {actual_h:g} m, slope evaluations = {slope_evaluations}")
                break

            h = h / 2
        else:
            print(f"{name}: no passing step size found")

        graph_data.append((name, computation_counts, errors))

    for name, computation_counts, errors in graph_data:
        plt.loglog(computation_counts, errors, marker="o", label=name)

    plt.axhline(ERROR_TOLERANCE, color="black", linestyle="--", label="Error tolerance")
    plt.xlabel("Number of slope evaluations (computations)")
    plt.ylabel("Maximum error (K)")
    plt.title("Step Size vs. Error")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.show()


if __name__ == "__main__":
    find_step_sizes()
