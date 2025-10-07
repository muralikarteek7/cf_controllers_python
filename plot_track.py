import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import re
import numpy as np

# Find all flight log files
log_files = glob.glob('flight_log_*.csv')

if not log_files:
    print("No flight log files found.")
else:
    print(f"Found {len(log_files)} log files.")
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title('Comparison of Flight Trajectories at Different Speeds')
    
    # Define a list of colors to cycle through
    colors = plt.cm.get_cmap('hsv', len(log_files))
    
    all_x = []
    all_y = []
    all_z = []
    
    for i, file_path in enumerate(log_files):
        try:
            df = pd.read_csv(file_path)
            
            # Extract speed from filename
            match = re.search(r'speed_([0-9.]+)\.csv', file_path)
            speed_str = 'Unknown'
            if match:
                speed_str = match.group(1)
            
            label = f'Avg. Velocity: {speed_str} m/s'
            
            # Plot the trajectory
            ax.plot(df['actual_x'], df['actual_y'], df['actual_z'], color=colors(i), label=label)
            
            # Collect all coordinates to set consistent axis limits later
            all_x.extend(df['actual_x'].tolist())
            all_y.extend(df['actual_y'].tolist())
            all_z.extend(df['actual_z'].tolist())
            
        except KeyError as e:
            print(f"Warning: Skipping file {file_path}. Missing expected column: {e}")
        except FileNotFoundError:
            print(f"Error: File not found at {file_path}. Skipping.")
        except Exception as e:
            print(f"An unexpected error occurred with file {file_path}: {e}")

    # Set labels and legend
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_zlabel('Z Position (m)')
    ax.legend(title='Trajectory Speed')
    ax.grid(True)
    
    # Adjust axis limits to fit all trajectories
    if all_x and all_y and all_z:
        max_range = np.array([np.ptp(all_x), np.ptp(all_y), np.ptp(all_z)]).max() / 2.0
        mid_x = np.mean(all_x)
        mid_y = np.mean(all_y)
        mid_z = np.mean(all_z)
        
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('all_trajectories.png')
    print("Plot saved to 'all_trajectories.png'")