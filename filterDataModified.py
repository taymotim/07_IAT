import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import os

# ------------------ DATA ------------------



#248 seconds!!!! And the nekst one is: 031

calledFile = "Raw2ndRacket"
base_folder = "2ndData"
os.makedirs(base_folder, exist_ok=True)

df = pd.read_csv(f"{base_folder}/{calledFile}.csv")

t = df["Time (s)"].values
wx = df["Gyroscope x (rad/s)"].values
wy = df["Gyroscope y (rad/s)"].values
wz = df["Gyroscope z (rad/s)"].values

t_min, t_max = t.min(), t.max()

# ------------------ STATE ------------------
save_counter = 0

# ------------------ FIGURE ------------------
fig, ax = plt.subplots(figsize=(11, 6))
plt.subplots_adjust(bottom=0.30)

ax.plot(t, wy, label="ωx")
ax.plot(t, wx, label="ωy")
ax.plot(t, wz, label="ωz")

ax.set_xlabel("Time (s)")
ax.set_ylabel("Angular velocity (rad/s)")
ax.legend()
ax.grid(True)

# initial values
t0_init = 0.5 * (t_min + t_max)
dL_init = 1.0
dR_init = 1.0

ax.set_xlim(t0_init - dL_init, t0_init + dR_init)

# ------------------ SLIDERS ------------------
ax_pos = plt.axes([0.10, 0.20, 0.80, 0.03])
ax_L   = plt.axes([0.10, 0.15, 0.80, 0.03])
ax_R   = plt.axes([0.10, 0.10, 0.80, 0.03])

pos_slider = Slider(
    ax_pos, "Position t₀",
    t_min, t_max,
    valinit=t0_init
)

left_slider = Slider(
    ax_L, "Left Δ",
    0.0, 5.0,
    valinit=dL_init
)

right_slider = Slider(
    ax_R, "Right Δ",
    0.0, 5.0,
    valinit=dR_init
)

def update(_):
    t0 = pos_slider.val
    dL = left_slider.val
    dR = right_slider.val

    x0 = max(t_min, t0 - dL)
    x1 = min(t_max, t0 + dR)

    ax.set_xlim(x0, x1)
    ax.figure.canvas.draw_idle()

pos_slider.on_changed(update)
left_slider.on_changed(update)
right_slider.on_changed(update)

# ------------------ SAVE BUTTON ------------------
ax_save = plt.axes([0.82, 0.02, 0.15, 0.05])
save_button = Button(ax_save, "Save window")

starting_count = 32
save_counter = starting_count

def save(_):
    global save_counter
    save_counter += 1

    x0, x1 = ax.get_xlim()
    mask = (t >= x0) & (t <= x1)
    out = df[mask]

    fname = f"{calledFile}_filtered_{save_counter:03d}.csv"
    path = os.path.join("filtered", fname)
    out.to_csv(path, index=False)

    print(f"Saved: {path}")

save_button.on_clicked(save)

plt.show()
