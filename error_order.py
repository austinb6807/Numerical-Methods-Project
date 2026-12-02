import numpy as np
import matplotlib.pyplot as plt
from solver import euler, improved_euler, runge_kutta
from pipe_iterate import pipe_iterate
from inputs import *

R_tot = 1 / (hi * np.pi * Di) + np.log(Do / Di) / (2 * np.pi * kw) + 1 / (ho * np.pi * Do)
pipe_length = 100 # m

#log-log analysis of pipe temperature fluid flow 

#create array of timesteps
h_list_e = np.logspace(-3, 0, 100)

def exact_solution(l):
    exact_solution = T_am + (T_f - T_am) * np.e**(-l/(mdot * cp * R_tot))
    return exact_solution


#create arrays for nuermical and analytical solution
errors_e = []
for h in h_list_e:
    euler_steps, euler_temps = pipe_iterate(euler, h, pipe_length, 0, 0, 0, 0 , kw, mdot, cp, T_f, T_am, R_tot)
    temps_actual = np.array([exact_solution(ti) for ti in euler_steps])

    #compute error
    errors_e.append(np.max(np.abs(temps_actual - euler_temps[:, 0])))



#slope analysis using np.polyfit
slope_e, intercept = np.polyfit(np.log(h_list_e), np.log(errors_e), 1)
print(f"Slope Euler: {slope_e:.4f}")


def method_errors(method, h_list):
    errors = []
    for h in h_list:
        positions, temperatures = pipe_iterate(method, h, pipe_length, 0, 0, 0, 0, kw ,mdot, cp, T_f, T_am, R_tot)
        temperatures_actual = exact_solution(positions)
        errors.append(np.max(np.abs(temperatures_actual - temperatures[:, 0])))
    return np.array(errors)


def convergence_mask(h_list, errors, analysis_length=pipe_length):
    # Roundoff accumulates over the updates: a fixed epsilon cutoff can retain
    # noisy errors at the smallest h. This is a conservative screening estimate,
    # not a rigorous error bound.
    num_steps = np.maximum(1, np.floor(analysis_length / h_list))
    error_floor = (
        100 * np.finfo(float).eps
        * max(1.0, abs(T_f), abs(T_am)) * np.sqrt(num_steps)
    )
    resolved = np.isfinite(errors) & (errors > error_floor)

    # h_list is increasing. Truncate the fine-step end through the last
    # unresolved point, so isolated roundoff spikes cannot re-enter the fit.
    unresolved = np.flatnonzero(~resolved)
    start = unresolved[-1] + 1 if unresolved.size else 0
    return np.arange(len(h_list)) >= start


def fit_order(h_list, errors, name, analysis_length=pipe_length):
    mask = convergence_mask(h_list, errors, analysis_length)
    if np.count_nonzero(mask) < 3:
        print(f"Slope {name}: unavailable")
        return np.nan
    slope, _ = np.polyfit(np.log(h_list[mask]), np.log(errors[mask]), 1)
    print(f"Slope {name}: {slope:.4f}")
    return slope


# Improved Euler has second-order global error.
h_list_ie = np.logspace(-3, 0, 100)
errors_ie = method_errors(improved_euler, h_list_ie)
slope_ie = fit_order(h_list_ie, errors_ie, "Improved Euler")


# RK4 needs larger steps AND a longer test interval to resolve its error for
# these parameters. One cooling length makes the exponential decay measurable.
# This convergence experiment does not change pipe_length in inputs.py.
rk_analysis_length = max(pipe_length, mdot * cp * R_tot)
rk_step_counts = np.unique(np.rint(np.geomspace(16, 256, 100)).astype(int))[::-1]
h_list_rk = rk_analysis_length / rk_step_counts
errors_rk = []
for h in h_list_rk:
    # solver.py returns int(time/h) samples, excluding the endpoint. Request
    # one extra sample so every refinement includes the same final position.
    solver_stop = np.nextafter(rk_analysis_length + h, np.inf)
    positions, temperatures = pipe_iterate(
        runge_kutta, h, solver_stop, 0, 0, 0, 0, kw,mdot, cp, T_f, T_am, R_tot
    )
    errors_rk.append(np.max(np.abs(exact_solution(positions) - temperatures[:, 0])))
errors_rk = np.array(errors_rk)
slope_rk = fit_order(
    h_list_rk, errors_rk, "Runge-Kutta", analysis_length=rk_analysis_length
)


# Log-log error plots for all three methods.
fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
plot_data = [
    ("Euler", h_list_e, errors_e, slope_e, "tab:blue", np.ones(len(h_list_e), dtype=bool)),
    ("Improved Euler", h_list_ie, errors_ie, slope_ie, "tab:orange",
     convergence_mask(h_list_ie, errors_ie)),
    ("Runge-Kutta 4", h_list_rk, errors_rk, slope_rk, "tab:green",
     convergence_mask(h_list_rk, errors_rk, rk_analysis_length)),
]

for ax, (name, steps, errors, slope, color, fit_mask) in zip(axes, plot_data):
    errors = np.asarray(errors)
    valid = fit_mask & np.isfinite(errors) & (errors > 0)
    ax.loglog(steps[valid], errors[valid], "-", color=color, marker="")
    slope_label = f"{slope:.4f}" if np.isfinite(slope) else "unavailable"
    ax.set_title(f"{name} | slope: {slope_label}")
    ax.set_xlabel("Step size h (m)")
    ax.set_ylabel("Maximum absolute temperature error (K)")
    ax.grid(False, which="both")

plt.show()
