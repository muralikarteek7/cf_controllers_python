import numpy as np
import cvxpy as cp
from scipy.spatial.transform import Rotation as R
import math # Import the standard math library
from scipy.linalg import block_diag # Import for combining matrices
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import re
import numpy as np




class MinSnapPlanner:
    """
    Plans a smooth, minimum-snap trajectory through a series of 6-DOF gates.
    """

    def __init__(self, mass=0.032, max_velocity=1.0*math.sqrt(3), max_acceleration=7.0*math.sqrt(3)):
        self.mass = mass
        self.g = 9.81
        self.polynom_coeffs_x = None
        self.polynom_coeffs_y = None
        self.polynom_coeffs_z = None
        self.polynom_coeffs_yaw = None
        self.segment_times = None
        self.num_segments = 0
        self.max_velocity = 1.0 * math.sqrt(3)  # Default max velocity
        self.max_acceleration = 7.0 * math.sqrt(3)  # Default max acceleration

    def _create_poly_matrices(self, order, t):
        p = np.array([t**i for i in range(order + 1)])
        v = np.array([i * t**(i - 1) if i > 0 else 0 for i in range(order + 1)])
        a = np.array([i * (i - 1) * t**(i - 2) if i > 1 else 0 for i in range(order + 1)])
        j = np.array([i * (i - 1) * (i - 2) * t**(i - 3) if i > 2 else 0 for i in range(order + 1)])
        return p, v, a, j

    def plan(self, waypoints, avg_velocity=0.7, max_velocity=1.0*math.sqrt(3), max_acceleration=7.0*math.sqrt(3)):
        max_velocity = self.max_velocity
        max_acceleration = self.max_acceleration
        waypoints = np.array(waypoints, dtype=float)
        self.num_segments = len(waypoints) - 1
        if self.num_segments < 1:
            return False

        distances = np.linalg.norm(np.diff(waypoints[:, :3], axis=0), axis=1)
        self.segment_times = np.maximum(distances / avg_velocity, 0.1)
        self.cumulative_times = np.insert(np.cumsum(self.segment_times), 0, 0)
        
        self._plan_yaw_trajectory(waypoints[:, 5], self.segment_times)

        order = 7
        
        num_coeffs = order + 1
        coeffs = cp.Variable(3 * self.num_segments * num_coeffs)
        
        Q_x = self._create_cost_matrix(order, self.segment_times, derivative_order=4)
        Q_y = self._create_cost_matrix(order, self.segment_times, derivative_order=4)
        Q_z = self._create_cost_matrix(order, self.segment_times, derivative_order=4)
        
        Q_full = block_diag(Q_x, Q_y, Q_z)
        cost = cp.quad_form(coeffs, cp.psd_wrap(Q_full))

        constraints = self._setup_xyz_constraints(order, waypoints, coeffs)
        
        problem = cp.Problem(cp.Minimize(cost), constraints)

        try:
            problem.solve(solver=cp.OSQP, verbose=False)
            if problem.status not in ['optimal', 'optimal_inaccurate']:
                print(f"[Planner] Error: Optimization failed. Status: {problem.status}")
                return False
            
            all_coeffs = coeffs.value
            if all_coeffs is None:
                print("[Planner] Error: Solver returned a solution of None.")
                return False

            self.polynom_coeffs_x = all_coeffs[:self.num_segments*num_coeffs].reshape((self.num_segments, num_coeffs))
            self.polynom_coeffs_y = all_coeffs[self.num_segments*num_coeffs : 2*self.num_segments*num_coeffs].reshape((self.num_segments, num_coeffs))
            self.polynom_coeffs_z = all_coeffs[2*self.num_segments*num_coeffs:].reshape((self.num_segments, num_coeffs))

        except Exception as e:
            print(f"[Planner] An exception occurred during optimization: {e}")
            return False

        self.check_constraints(max_velocity, max_acceleration)
        print("[Planner] Trajectory planning successful.")
        return True
    
    def _setup_xyz_constraints(self, order, waypoints, coeffs):
        num_coeffs = order + 1
        num_axis_coeffs = self.num_segments * num_coeffs
        coeffs_x = coeffs[:num_axis_coeffs]
        coeffs_y = coeffs[num_axis_coeffs : 2*num_axis_coeffs]
        coeffs_z = coeffs[2*num_axis_coeffs:]
        
        constraints = []
        
        for i in range(self.num_segments):
            p0, v0, a0, j0 = self._create_poly_matrices(order, 0)
            p1, v1, a1, j1 = self._create_poly_matrices(order, self.segment_times[i])
            
            constraints.append(p0 @ coeffs_x[i*num_coeffs:(i+1)*num_coeffs] == waypoints[i, 0])
            constraints.append(p1 @ coeffs_x[i*num_coeffs:(i+1)*num_coeffs] == waypoints[i+1, 0])
            constraints.append(p0 @ coeffs_y[i*num_coeffs:(i+1)*num_coeffs] == waypoints[i, 1])
            constraints.append(p1 @ coeffs_y[i*num_coeffs:(i+1)*num_coeffs] == waypoints[i+1, 1])
            constraints.append(p0 @ coeffs_z[i*num_coeffs:(i+1)*num_coeffs] == waypoints[i, 2])
            constraints.append(p1 @ coeffs_z[i*num_coeffs:(i+1)*num_coeffs] == waypoints[i+1, 2])
            
            if i == 0:
                constraints += [v0 @ coeffs_x[0:num_coeffs] == 0, a0 @ coeffs_x[0:num_coeffs] == 0, j0 @ coeffs_x[0:num_coeffs] == 0]
                constraints += [v0 @ coeffs_y[0:num_coeffs] == 0, a0 @ coeffs_y[0:num_coeffs] == 0, j0 @ coeffs_y[0:num_coeffs] == 0]
                constraints += [v0 @ coeffs_z[0:num_coeffs] == 0, a0 @ coeffs_z[0:num_coeffs] == 0, j0 @ coeffs_z[0:num_coeffs] == 0]

            if i == self.num_segments - 1:
                constraints += [v1 @ coeffs_x[i*num_coeffs:(i+1)*num_coeffs] == 0, a1 @ coeffs_x[i*num_coeffs:(i+1)*num_coeffs] == 0, j1 @ coeffs_x[i*num_coeffs:(i+1)*num_coeffs] == 0]
                constraints += [v1 @ coeffs_y[i*num_coeffs:(i+1)*num_coeffs] == 0, a1 @ coeffs_y[i*num_coeffs:(i+1)*num_coeffs] == 0, j1 @ coeffs_y[i*num_coeffs:(i+1)*num_coeffs] == 0]
                constraints += [v1 @ coeffs_z[i*num_coeffs:(i+1)*num_coeffs] == 0, a1 @ coeffs_z[i*num_coeffs:(i+1)*num_coeffs] == 0, j1 @ coeffs_z[i*num_coeffs:(i+1)*num_coeffs] == 0]
                
        for i in range(self.num_segments - 1):
            T = self.segment_times[i]
            _, v_end, a_end, j_end = self._create_poly_matrices(order, T)
            _, v_start, a_start, j_start = self._create_poly_matrices(order, 0)
            
            base_curr = i*num_coeffs; base_next = (i+1)*num_coeffs
            
            # Velocity Continuity
            constraints.append(v_end @ coeffs_x[base_curr:base_curr+num_coeffs] == v_start @ coeffs_x[base_next:base_next+num_coeffs])
            constraints.append(v_end @ coeffs_y[base_curr:base_curr+num_coeffs] == v_start @ coeffs_y[base_next:base_next+num_coeffs])
            constraints.append(v_end @ coeffs_z[base_curr:base_curr+num_coeffs] == v_start @ coeffs_z[base_next:base_next+num_coeffs])
            
            # Acceleration Continuity
            constraints.append(a_end @ coeffs_x[base_curr:base_curr+num_coeffs] == a_start @ coeffs_x[base_next:base_next+num_coeffs])
            constraints.append(a_end @ coeffs_y[base_curr:base_curr+num_coeffs] == a_start @ coeffs_y[base_next:base_next+num_coeffs])
            constraints.append(a_end @ coeffs_z[base_curr:base_curr+num_coeffs] == a_start @ coeffs_z[base_next:base_next+num_coeffs])
            
            # Jerk Continuity
            constraints.append(j_end @ coeffs_x[base_curr:base_curr+num_coeffs] == j_start @ coeffs_x[base_next:base_next+num_coeffs])
            constraints.append(j_end @ coeffs_y[base_curr:base_curr+num_coeffs] == j_start @ coeffs_y[base_next:base_next+num_coeffs])
            constraints.append(j_end @ coeffs_z[base_curr:base_curr+num_coeffs] == j_start @ coeffs_z[base_next:base_next+num_coeffs])
        
        return constraints
        
    def _plan_yaw_trajectory(self, yaw_points, segment_times):
        self.polynom_coeffs_yaw = []
        num_coeffs = 5 + 1
        for i in range(self.num_segments):
            A = np.zeros((6, 6)); b = np.zeros(6)
            T = segment_times[i]
            A[0,:]=[0,0,0,0,0,1]; A[1,:]=[T**5,T**4,T**3,T**2,T,1]
            A[2,:]=[0,0,0,0,1,0]; A[3,:]=[5*T**4,4*T**3,3*T**2,2*T,1,0]
            A[4,:]=[0,0,0,2,0,0]; A[5,:]=[20*T**3,12*T**2,6*T,2,0,0]
            
            yaw_start_rad = yaw_points[i] # Use the raw input value
            yaw_end_rad = yaw_points[i+1] # Use the raw input value
            
            # This part handles the shortest path on the circle.
            yaw_diff = (yaw_end_rad - yaw_start_rad + np.pi) % (2 * np.pi) - np.pi
            b[0] = yaw_start_rad; b[1] = yaw_start_rad + yaw_diff
            
            coeffs = np.linalg.solve(A, b)
            self.polynom_coeffs_yaw.append(np.flip(coeffs))

    def _create_cost_matrix(self, order, times, derivative_order):
        num_coeffs = order + 1
        total_coeffs_axis = self.num_segments * num_coeffs
        Q = np.zeros((total_coeffs_axis, total_coeffs_axis))
        for i in range(self.num_segments):
            T = times[i]
            Q_i = np.zeros((num_coeffs, num_coeffs))
            for r in range(derivative_order, num_coeffs):
                for c in range(derivative_order, num_coeffs):
                    p1 = math.factorial(r) / math.factorial(r - derivative_order)
                    p2 = math.factorial(c) / math.factorial(c - derivative_order)
                    exponent = r + c - 2 * derivative_order + 1
                    if exponent > 0:
                        Q_i[r, c] = p1 * p2 * (T**exponent) / exponent
            start_idx = i * num_coeffs
            Q[start_idx:start_idx+num_coeffs, start_idx:start_idx+num_coeffs] = Q_i
            
        Q = 0.5 * (Q + Q.T)
        Q += 1e-6 * np.eye(Q.shape[0])
        return Q

    def evaluate(self, t):
        if self.polynom_coeffs_x is None or t < 0 or t > self.cumulative_times[-1]:
            return None
        segment_idx = np.searchsorted(self.cumulative_times, t, side='right') - 1
        segment_idx = np.clip(segment_idx, 0, self.num_segments - 1)
        t_local = t - self.cumulative_times[segment_idx]
        
        coeffs_x=self.polynom_coeffs_x[segment_idx]; coeffs_y=self.polynom_coeffs_y[segment_idx]
        coeffs_z=self.polynom_coeffs_z[segment_idx]; coeffs_yaw=self.polynom_coeffs_yaw[segment_idx]
        p,v,a,_=self._create_poly_matrices(7,t_local); p_y,v_y,_,_=self._create_poly_matrices(5,t_local)
        pos=np.array([coeffs_x@p,coeffs_y@p,coeffs_z@p]); vel=np.array([coeffs_x@v,coeffs_y@v,coeffs_z@v])
        acc=np.array([coeffs_x@a,coeffs_y@a,coeffs_z@a]); yaw=coeffs_yaw@p_y; yaw_rate=coeffs_yaw@v_y
        return {"pos":pos,"vel":vel,"acc":acc,"yaw":yaw,"yaw_rate":yaw_rate}
        
    def check_constraints(self, max_v, max_a):
        num_samples = int(self.cumulative_times[-1] * 100) + 2
        t_samples = np.linspace(0, self.cumulative_times[-1], num_samples)
        max_v_found=0; max_a_found=0
        for t in t_samples:
            state=self.evaluate(t)
            if state:
                v_mag=np.linalg.norm(state['vel']); a_mag=np.linalg.norm(state['acc'])
                if v_mag>max_v_found: max_v_found=v_mag
                if a_mag>max_a_found: max_a_found=a_mag
        print(f"[Planner] Constraint Check: Max Velocity = {max_v_found:.2f} m/s (Limit: {max_v:.2f} m/s)")
        print(f"[Planner] Constraint Check: Max Acceleration = {max_a_found:.2f} m/s^2 (Limit: {max_a:.2f} m/s^2)")
        if max_v_found>max_v or max_a_found>max_a:
            print("\n[Planner] WARNING: Trajectory violates dynamic constraints! Try a lower avg_velocity.\n")


    def visualize_dynamics(self, max_velocity, max_acceleration):
        """
        Creates graphs for velocity and acceleration components over time.
        """
        if self.polynom_coeffs_x is None:
            print("Planner has not generated a trajectory yet.")
            return

        num_samples = 500
        t_samples = np.linspace(0, self.cumulative_times[-1], num_samples)
        
        velocities = np.array([self.evaluate(t)['vel'] for t in t_samples])
        accelerations = np.array([self.evaluate(t)['acc'] for t in t_samples])

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

        # Plot Velocity Components
        ax1.plot(t_samples, velocities[:, 0], label='Vx')
        ax1.plot(t_samples, velocities[:, 1], label='Vy')
        ax1.plot(t_samples, velocities[:, 2], label='Vz')
        ax1.axhline(y=max_velocity, color='r', linestyle='--', label='Max Velocity Limit')
        ax1.axhline(y=-max_velocity, color='r', linestyle='--')
        ax1.set_title('Velocity Components')
        ax1.set_ylabel('Velocity (m/s)')
        ax1.legend()
        ax1.grid(True)

        # Plot Acceleration Components
        ax2.plot(t_samples, accelerations[:, 0], label='Ax')
        ax2.plot(t_samples, accelerations[:, 1], label='Ay')
        ax2.plot(t_samples, accelerations[:, 2], label='Az')
        ax2.axhline(y=max_acceleration, color='r', linestyle='--', label='Max Acceleration Limit')
        ax2.axhline(y=-max_acceleration, color='r', linestyle='--')
        ax2.set_title('Acceleration Components')
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Acceleration (m/s^2)')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.show()



def visualize_trajectory(planner, waypoints, gate_radius=0.5):
    """
    Creates a 3D plot of the planned trajectory and the gates.
    """
    if planner.polynom_coeffs_x is None:
        print("[Visualizer] Planner has not generated a trajectory yet.")
        return

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    t_samples = np.linspace(0, planner.cumulative_times[-1], 500)
    positions = np.array([planner.evaluate(t)['pos'] for t in t_samples])
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], label='Planned Trajectory', color='b')

    waypoints = np.array(waypoints)
    ax.scatter(waypoints[0, 0], waypoints[0, 1], waypoints[0, 2], color='green', s=100, label='Start')
    ax.scatter(waypoints[-1, 0], waypoints[-1, 1], waypoints[-1, 2], color='red', s=100, label='End')

    for i in range(1, len(waypoints)-1):
        pos = waypoints[i, 0:3]
        rpy_deg = waypoints[i, 3:6]
        
        theta = np.linspace(0, 2 * np.pi, 25)
        # Create a circle in the Y-Z plane of the gate's local frame
        circle_body = np.zeros((len(theta), 3))
        circle_body[:, 1] = gate_radius * np.cos(theta)
        circle_body[:, 2] = gate_radius * np.sin(theta)

        rot = R.from_euler('zyx', [rpy_deg[2], rpy_deg[1], rpy_deg[0]], degrees= False)
        
        circle_world = rot.apply(circle_body) + pos
        
        ax.plot(circle_world[:, 0], circle_world[:, 1], circle_world[:, 2], color='purple', alpha=0.7)

    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')
    #ax.set_title('Minimum Snap Trajectory Visualization')
    
    max_range = np.array([positions[:, 0].max()-positions[:, 0].min(), 
                           positions[:, 1].max()-positions[:, 1].min(), 
                           positions[:, 2].max()-positions[:, 2].min()]).max() / 2.0
    
    mid_x = (positions[:, 0].max()+positions[:, 0].min()) * 0.5
    mid_y = (positions[:, 1].max()+positions[:, 1].min()) * 0.5
    mid_z = (positions[:, 2].max()+positions[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    ax.legend()
    plt.show()



def visualize_trajectory_with_gates(planner, waypoints, ax, gate_radius=0.7):
    """
    Plots the planned trajectory and the gates on a given 3D axis.
    """
    if planner.polynom_coeffs_x is None:
        print("[Visualizer] Planner has not generated a trajectory yet.")
        return

    # Plot Planned Trajectory
    t_samples = np.linspace(0, planner.cumulative_times[-1], 500)
    positions = np.array([planner.evaluate(t)['pos'] for t in t_samples])
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], label='Planned Trajectory', color='blue', linewidth=2)

    waypoints = np.array(waypoints)
    ax.scatter(waypoints[0, 0], waypoints[0, 1], waypoints[0, 2], color='green', s=100, label='Start', marker='o')
    ax.scatter(waypoints[-1, 0], waypoints[-1, 1], waypoints[-1, 2], color='red', s=100, label='End', marker='X')

    for i in range(1, len(waypoints)-1):
        pos = waypoints[i, 0:3]
        rpy_rad = waypoints[i, 3:6]
        
        theta = np.linspace(0, 2 * np.pi, 25)
        circle_body = np.zeros((len(theta), 3))
        circle_body[:, 1] = gate_radius * np.cos(theta)
        circle_body[:, 2] = gate_radius * np.sin(theta)

        rot = R.from_euler('zyx', [rpy_rad[2], rpy_rad[1], rpy_rad[0]], degrees= False)
        
        circle_world = rot.apply(circle_body) + pos
        
        ax.plot(circle_world[:, 0], circle_world[:, 1], circle_world[:, 2], color='purple', alpha=0.7)

    # Automatically adjust axis limits to fit the planned trajectory and gates
    all_points = np.vstack([positions, waypoints[:, 0:3]])
    max_range = np.array([all_points[:, 0].max()-all_points[:, 0].min(), 
                          all_points[:, 1].max()-all_points[:, 1].min(), 
                          all_points[:, 2].max()-all_points[:, 2].min()]).max() / 2.0
    
    mid_x = (all_points[:, 0].max()+all_points[:, 0].min()) * 0.5
    mid_y = (all_points[:, 1].max()+all_points[:, 1].min()) * 0.5
    mid_z = (all_points[:, 2].max()+all_points[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')

def visualize_all_trajectories(planner, waypoints):
    """
    Creates a single plot showing the planned trajectory, gates, and all
    logged actual trajectories from CSV files.
    """
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # First, plot the planned trajectory and the gates
    visualize_trajectory_with_gates(planner, waypoints, ax)
    
    # Find and plot all actual trajectories from log files
    log_files = glob.glob('flight_log_*.csv')
    if not log_files:
        print("[Visualizer] No flight log files found.")
        ax.set_title('Minimum Snap Trajectory Visualization')
    else:
        print(f"[Visualizer] Found {len(log_files)} log files. Plotting actual trajectories...")
        ax.set_title('Planned vs. Actual Trajectories at Different Speeds')
        
        # Define a list of colors to cycle through
        colors = plt.cm.get_cmap('hsv', len(log_files))
        all_x = []
        all_y = []
        all_z = []
        
        for i, file_path in enumerate(log_files):
            try:
                df = pd.read_csv(file_path)
                match = re.search(r'speed_([0-9.]+)\.csv', file_path)
                speed_str = match.group(1) if match else 'Unknown'
                label = f'Actual Trajectory (Avg. Vel: {speed_str} m/s)'
                
                ax.plot(df['actual_x'], df['actual_y'], df['actual_z'], color=colors(i), linestyle='--', label=label)
                
                all_x.extend(df['actual_x'].tolist())
                all_y.extend(df['actual_y'].tolist())
                all_z.extend(df['actual_z'].tolist())
            except KeyError as e:
                print(f"[Visualizer] Warning: Skipping file {file_path}. Missing expected column: {e}")
            except Exception as e:
                print(f"[Visualizer] An unexpected error occurred with file {file_path}: {e}")
                
        # Combine all points to set the final view limits
        all_x_combined = ax.get_xlim() + tuple(all_x)
        all_y_combined = ax.get_ylim() + tuple(all_y)
        all_z_combined = ax.get_zlim() + tuple(all_z)

        max_range = np.array([np.ptp(all_x_combined), 
                              np.ptp(all_y_combined), 
                              np.ptp(all_z_combined)]).max() / 2.0
        
        mid_x = np.mean(all_x_combined)
        mid_y = np.mean(all_y_combined)
        mid_z = np.mean(all_z_combined)
        
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
    ax.legend()
    plt.tight_layout()
    plt.show()









if __name__ == '__main__':
    gates = [[-0.3851426325543571, 0.5410293848511293, 0.94, -3.083169445224572, -0.012888699022887277, 3.005002659274843], 
    [0.8690785784219482, 0.5443773448306243, 0.8890276256449581, -0.00033643412901123197, -0.0004978269813067937, -9.811743056642436e-05], 
    [1.9629947461947037, -1.2264409686550297, 0.8192818300661437, -0.021017872570483008, 0.022539748171657784, -1.630061952093103], 
    [0.27214914471202356, -2.319455606656153, 0.8405002747269621, 0.0007497311598161712, 0.0013479509626500995, 3.0990900522913187], 
    [-0.9270762471679754, -1.0110721468004886, 0.908378064501874, -0.005171292856687668, 0.008487256419868916, -1.6810400612653895], 
    [-0.3851426325543571, 0.5410293848511293, 0.14287860900626864, -3.083169445224572, -0.012888699022887277, 3.005002659274843]]

    
    planner =  MinSnapPlanner()
    
    # Plan the trajectory
    success = planner.plan(waypoints=gates, avg_velocity=0.8)
    
    if success:
        # Evaluate a point on the trajectory
        t_eval = 2.5
        state = planner.evaluate(t_eval)
        if state:
            print(f"\nState at t={t_eval}s:")
            print(f"  Position: {np.round(state['pos'], 2)}")
            print(f"  Velocity: {np.round(state['vel'], 2)}")
            print(f"  Acceleration: {np.round(state['acc'], 2)}")
            print(f"  Yaw: {state['yaw']:.2f} deg")

        # --- Visualize the result ---
        ax = visualize_trajectory(planner, gates)
        planner.visualize_dynamics(max_velocity=1.0, max_acceleration=7.0)



        visualize_all_trajectories(planner, gates)