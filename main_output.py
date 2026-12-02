from inputs import *
from pipe_iterate import pipe_iterate
from solver import *
import numpy as np
import matplotlib.pyplot as plt

import tkinter as tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


root = tk.Tk()
root.title("Pipe Solver")
root.geometry("1100x900")
root.grid_columnconfigure(3, weight=1)
root.grid_rowconfigure(0, weight=1)
root.grid_rowconfigure(12, weight=1)

# Input boxes
names = ["hi", "ho", "Di", "Do", "kw", "mdot", "cp",
         "T_f", "T_am", "step_size", "pipe_length"]

values = [hi, ho, Di, Do, kw, mdot, cp,
          T_f, T_am, step_size, pipe_length]

entries = []

for i in range(len(names)):
    tk.Label(root, text=names[i]).grid(row=i, column=0)
    entry = tk.Entry(root)
    entry.insert(0, str(values[i]))
    entry.grid(row=i, column=1)
    entries.append(entry)


# Calculate
def calculate():

    hi, ho, Di, Do, kw, mdot, cp, T_f, T_am, step_size, pipe_length = [
        float(entry.get()) for entry in entries
    ]

    R_tot = 1 / (hi * np.pi * Di) + np.log(Do / Di) / (2 * np.pi * kw) + 1 / (ho * np.pi * Do)

    euler_steps, euler_temps = pipe_iterate(euler, step_size, pipe_length, hi, ho, Di, Do , kw , mdot, cp, T_f, T_am, R_tot)
    meuler_steps, meuler_temps = pipe_iterate(improved_euler, step_size, pipe_length, hi, ho, Di, Do , kw , mdot, cp, T_f, T_am, R_tot)
    rk4_steps, rk4_temps = pipe_iterate(runge_kutta, step_size, pipe_length, hi, ho, Di, Do , kw , mdot, cp, T_f, T_am, R_tot)

    exact_solution = T_am + (T_f - T_am) * np.e**(-pipe_length/(mdot * cp * R_tot))

    #, axes = plt.subplots(3, 1, figsize=(8, 12), sharex=True, layout='constrained')
    #for ax in axes:
    #    ax.ticklabel_format(axis='y', useOffset=False, style='plain')

    #fig, axes = plt.subplots(3, 1, figsize=(8, 12), sharex=True)
    fig.clear()
    axes = fig.subplots(3, 1, sharex=True)
    print(f"Exact final temp: {exact_solution:.6f}")
    print(f"Euler final temp: {euler_temps[-1, 0]:.6f}")
    print(f"Improved Euler final temp: {meuler_temps[-1, 0]:.6f}")
    print(f"RK4 final temp: {rk4_temps[-1, 0]:.6f}")

    # Euler plots
    axes[0].plot(euler_steps, euler_temps, 'b-', linewidth=1, label='Euler')
    axes[0].set_ylabel('Temperature (K)', fontsize=10)
    axes[0].set_title('Euler Method', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9)

    # Improved Euler plots
    axes[1].plot(meuler_steps, meuler_temps, 'm-', linewidth=1, label='Improved Euler')
    axes[1].set_ylabel('Temperature (K)', fontsize=10)
    axes[1].set_title('Improved Euler Method', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=9)

    # RK4 plots
    axes[2].plot(rk4_steps, rk4_temps, 'g-', linewidth=1, label='RK4')
    axes[2].set_ylabel('Temperature (K)', fontsize=10)
    axes[2].set_xlabel('Distance Along Pipe (m)', fontsize=10)
    axes[2].set_title('Runge-Kutta 4', fontsize=12)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=9)

    fig.suptitle(f'Water Temperature Along {pipe_length}m Long Pipe', fontsize=12)
    #plt.show()

    fig.tight_layout()

    x = np.ravel(euler_steps).astype(float)
    T = np.asarray(euler_temps, dtype=float)[:, 0]
    assert x.shape == T.shape, f"steps {x.shape} vs temps {T.shape}"

    #fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True, layout='constrained',
    #                                gridspec_kw={"height_ratios": [1, 3]})
    fig2.clear()
    ax1, ax2 = fig2.subplots(2, 1, sharex=True,
                        gridspec_kw={"height_ratios": [1, 3]})

    # pcolormesh puts each color exactly at its x value (works for uneven steps too)
    im = ax1.pcolormesh(x, [0, 1], np.vstack([T, T]),
                        cmap="coolwarm", vmin=T.min(), vmax=T.max())
    ax1.set_yticks([])
    ax1.set_title("Temperature along pipe")
    fig2.colorbar(im, ax=[ax1, ax2], label="T [K]")

    ax2.plot(x, T)
    ax2.set_xlabel("x [m]")
    ax2.set_ylabel("T [K]")
    ax2.grid(True)

    #fig2.tight_layout()
    canvas1.draw()
    canvas2.draw()

# Graph windows
fig = plt.Figure(figsize=(8, 5))
fig2 = plt.Figure(figsize=(8, 4))

canvas1 = FigureCanvasTkAgg(fig, root)
canvas1.get_tk_widget().grid(row=0, column=3, rowspan=12, sticky="nsew")

canvas2 = FigureCanvasTkAgg(fig2, root)
canvas2.get_tk_widget().grid(row=12, column=3, rowspan=12, sticky="nsew")

# Button
tk.Button(root, text="Calculate", command=calculate).grid(row=12, column=0)

calculate()

root.mainloop()