import pandas as pd
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import numpy as np

# Read the CSV file
#called_inertia = '3'
#calledFile = f'i{called_inertia}pendRaw'
calledFile = 'raw_data'
imported_file = f'experimental results/{calledFile}.csv'
df = pd.read_csv(imported_file)

"""
I1 corresponds to omega y on the graph
I2 corresponds to omega x on the graph
I3 corresponds to omega z on the graph
"""

# Create the figure and axis
fig, ax = plt.subplots(figsize=(10, 6))
plt.subplots_adjust(bottom=0.25)

# Get initial time range
time_min = df['Time (s)'].min()
time_max = df['Time (s)'].max()

# Initial plot
line1, = ax.plot(df['Time (s)'], df['Gyroscope x (rad/s)'], label='ωy', color='red', linewidth=1.5)
line2, = ax.plot(df['Time (s)'], df['Gyroscope y (rad/s)'], label='ωx', color='blue', linewidth=1.5)
line3, = ax.plot(df['Time (s)'], df['Gyroscope z (rad/s)'], label='ωz', color='green', linewidth=1.5)

# Add labels and title
ax.set_xlabel('Time (s)', fontsize=12)
ax.set_ylabel('Angular Velocity (rad/s)', fontsize=12)
ax.set_title('Angular Velocities Over Time', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# Create slider axes
ax_start = plt.axes([0.15, 0.10, 0.65, 0.03])
ax_end = plt.axes([0.15, 0.05, 0.65, 0.03])

# Create sliders
slider_start = Slider(ax_start, 'Start Time', time_min, time_max, valinit=time_min, valstep=0.01)
slider_end = Slider(ax_end, 'End Time', time_min, time_max, valinit=time_max, valstep=0.01)

# Create save button
ax_button = plt.axes([0.85, 0.075, 0.1, 0.05])
btn_save = Button(ax_button, 'Save')

# Store filtered dataframe globally
filtered_df = df.copy()


# Update function for sliders
def update(val):
    global filtered_df
    start_time = slider_start.val
    end_time = slider_end.val

    # Ensure start is before end
    if start_time >= end_time:
        return

    # Filter dataframe
    filtered_df = df[(df['Time (s)'] >= start_time) & (df['Time (s)'] <= end_time)]

    # Update plot data
    line1.set_data(filtered_df['Time (s)'], filtered_df['Gyroscope x (rad/s)'])
    line2.set_data(filtered_df['Time (s)'], filtered_df['Gyroscope y (rad/s)'])
    line3.set_data(filtered_df['Time (s)'], filtered_df['Gyroscope z (rad/s)'])

    # Adjust axis limits
    ax.set_xlim(start_time, end_time)

    # Recalculate y limits for the visible data
    y_values = np.concatenate([
        filtered_df['Gyroscope x (rad/s)'].values,
        filtered_df['Gyroscope y (rad/s)'].values,
        filtered_df['Gyroscope z (rad/s)'].values
    ])
    if len(y_values) > 0:
        y_margin = (y_values.max() - y_values.min()) * 0.1
        ax.set_ylim(y_values.min() - y_margin, y_values.max() + y_margin)

    fig.canvas.draw_idle()


# Save function for button
def save(event):
    global filtered_df
    output_file = f'filtered/{calledFile}_filtered.csv'
    filtered_df.to_csv(output_file, index=False)
    print(f'Filtered data saved to: {output_file}')


# Connect sliders and button to their functions
slider_start.on_changed(update)
slider_end.on_changed(update)
btn_save.on_clicked(save)

plt.show()