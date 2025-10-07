import numpy as np
from scipy.optimize import minimize
from scipy.linalg import block_diag
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import CubicSpline
import json
import warnings


class MinimumSnapTrajectory:
    def __init__(self, file_path, total_time=6.0, vmax=None, amax=None, waypoints=None, v_in =0, a_in = 2.0):
       
        self.vmax = vmax
        self.amax = amax
        self.vin = v_in  # Initial vz
        self.ain = a_in  # Initial az
        if waypoints is None:
            self.file_path = file_path
            self.waypoints, self.times = self._load_waypoints_from_json(file_path, total_time)
        else:
            self.file_path = None
            self.waypoints, self.times = self._compute_times_from_waypoints(waypoints, total_time)
        self.N = 7
        self.dim = 3
        self.segments = len(self.times)
        self.coeffs = self._compute_all_axes()
        self.yaw_coeffs = self._compute_yaw_poly()
        



    def _compute_times_from_waypoints(self, waypoints, total_time):
        distances = [
            np.linalg.norm(np.array(waypoints[i+1][:3]) - np.array(waypoints[i][:3]))
            for i in range(len(waypoints) - 1)
        ]
        total_distance = sum(distances)
        segment_times = [total_time * (d / total_distance) for d in distances]
        return waypoints, segment_times


    def _load_waypoints_from_json(self, file_path, total_time):
        with open(file_path, "r") as f:
            data = json.load(f)

        waypoints = []
        drone_pos = data['drone']['position']
        drone_orient = data['drone']['orientation']
        waypoints.append([*drone_pos, np.radians(drone_orient[2])])

        for gate in data['gates']:
            pos = gate['position']
            orient = gate['orientation']
            yaw_rad = np.radians(orient[2])
            waypoints.append([*pos, yaw_rad])

        # Compute distances between consecutive waypoints
        distances = [
            np.linalg.norm(np.array(waypoints[i+1][:3]) - np.array(waypoints[i][:3]))
            for i in range(len(waypoints) - 1)
        ]
        total_distance = sum(distances)

        # Time for each segment proportional to distance
        times = [total_time * (d / total_distance) for d in distances]

        return waypoints, times


    def _Q_matrix(self, T):
        Q = np.zeros((8, 8))
        for i in range(4, 8):
            for j in range(4, 8):
                Q[i, j] = (
                    (i * (i - 1) * (i - 2) * (i - 3))
                    * (j * (j - 1) * (j - 2) * (j - 3))
                    * T ** (i + j - 7) / (i + j - 7)
                )
        return Q

    def _derivative_vector(self, order, T):
        return np.array([
            np.prod(range(i - order + 1, i + 1)) * T ** (i - order)
            if i >= order else 0 for i in range(8)
        ])

    def _compute_axis(self, axis_points):
        n = self.segments
        Q_total = np.zeros((8 * n, 8 * n))
        A_list = []
        b_list = []

        for i in range(n):
            t0 = 0
            t1 = self.times[i]
            row_start = np.zeros(8 * n)
            row_end = np.zeros(8 * n)
            row_start[i * 8:(i + 1) * 8] = self._derivative_vector(0, t0)
            row_end[i * 8:(i + 1) * 8] = self._derivative_vector(0, t1)
            A_list.append(row_start)
            b_list.append(axis_points[i])
            A_list.append(row_end)
            b_list.append(axis_points[i + 1])
            Q_total[i * 8:(i + 1) * 8, i * 8:(i + 1) * 8] = self._Q_matrix(t1)

        for i in range(n - 1):
            T = self.times[i]
            for order in range(1, 4):
                row = np.zeros(8 * n)
                row[i * 8:(i + 1) * 8] = self._derivative_vector(order, T)
                row[(i + 1) * 8:(i + 2) * 8] = -self._derivative_vector(order, 0)
                A_list.append(row)
                b_list.append(0)

        for order in range(1, 3):
            row_start = np.zeros(8 * n)
            row_start[0:8] = self._derivative_vector(order, 0)

            if axis_points is self._axis_z and order == 1:
                A_list.append(row_start)
                b_list.append(self.vin)  # Initial vz = 0.5
            elif axis_points is self._axis_z and order == 2:
                A_list.append(row_start)
                b_list.append(self.ain)  # Initial az = 2.0
            else:
                A_list.append(row_start)
                b_list.append(0)

            row_end = np.zeros(8 * n)
            row_end[-8:] = self._derivative_vector(order, self.times[-1])
            A_list.append(row_end)
            b_list.append(0)


        A = np.vstack(A_list)
        b = np.array(b_list)

        def cost(c):
            return 0.5 * c @ Q_total @ c

        constraints = [{'type': 'eq', 'fun': lambda c: A @ c - b}]

        if self.vmax is not None:
            def vel_constraint(c):
                c = c.reshape(n, 8)
                for i in range(n):
                    t_samples = np.linspace(0, self.times[i], 10)
                    for t in t_samples:
                        dT = self._derivative_vector(1, t)
                        v = c[i] @ dT
                        if abs(v) > self.vmax:
                            return self.vmax - abs(v)
                return 1.0
            constraints.append({'type': 'ineq', 'fun': vel_constraint})

        if self.amax is not None:
            def acc_constraint(c):
                c = c.reshape(n, 8)
                for i in range(n):
                    t_samples = np.linspace(0, self.times[i], 10)
                    for t in t_samples:
                        ddT = self._derivative_vector(2, t)
                        a = c[i] @ ddT
                        if abs(a) > self.amax:
                            return self.amax - abs(a)
                return 1.0
            constraints.append({'type': 'ineq', 'fun': acc_constraint})

        result = minimize(cost, np.zeros(8 * n), constraints=constraints)
        return result.x.reshape(n, 8)

    def _compute_all_axes(self):
        self._axis_x = [wp[0] for wp in self.waypoints]
        self._axis_y = [wp[1] for wp in self.waypoints]
        self._axis_z = [wp[2] for wp in self.waypoints]

        coeffs_x = self._compute_axis(self._axis_x)
        coeffs_y = self._compute_axis(self._axis_y)
        coeffs_z = self._compute_axis(self._axis_z)

        return np.array([coeffs_x, coeffs_y, coeffs_z])


    def _compute_yaw_poly(self):
        yaws = [wp[3] for wp in self.waypoints]
        times_cum = np.hstack(([0], np.cumsum(self.times)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", np.RankWarning)
            return np.polyfit(times_cum, yaws, deg=5)

    def evaluate(self, t):
        if t <= 0:
            seg = 0
            tau = 0
        elif t >= sum(self.times):
            seg = self.segments - 1
            tau = self.times[seg]
        else:
            cum_times = np.cumsum(self.times)
            seg = np.searchsorted(cum_times, t)
            tau = t - (cum_times[seg - 1] if seg > 0 else 0)

        T_vec = np.array([tau ** i for i in range(8)])
        dT_vec = np.array([i * tau ** (i - 1) if i >= 1 else 0 for i in range(8)])
        ddT_vec = np.array([i * (i - 1) * tau ** (i - 2) if i >= 2 else 0 for i in range(8)])

        pos = self.coeffs[:, seg, :] @ T_vec
        vel = self.coeffs[:, seg, :] @ dT_vec
        acc = self.coeffs[:, seg, :] @ ddT_vec
        yaw = np.arctan2(vel[1], vel[0])  # ← aligns with trajectory direction

        return {"pos": pos, "vel": vel, "acc": acc, "yaw": yaw}


    def sample(self, dt=0.01):
        ts = np.arange(0, sum(self.times) + dt, dt)
        pos, vel, acc, yaw = [], [], [], []
        for t in ts:
            res = self.evaluate(t)
            pos.append(res["pos"])
            vel.append(res["vel"])
            acc.append(res["acc"])
            yaw.append(res["yaw"])
        return ts, np.array(pos), np.array(vel), np.array(acc), np.array(yaw)

    def plot_snapshot_with_trajectory(self, dt=0.01, dim = 10):
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        if self.file_path is not None:
            # JSON mode
            with open(self.file_path, "r") as f:
                data = json.load(f)

            ax.scatter(*data['drone']['position'], color='blue', s=50, label='Drone Start')

            for gate in data['gates']:
                pos = gate['position']
                orient = gate['orientation']
                ax.scatter(*pos, color='red', s=50)
                self._plot_circle(ax, pos, orient)
        else:
            # Waypoint mode
            wp_np = np.array(self.waypoints)
            ax.scatter(*wp_np[0, :3], color='blue', s=50, label='Drone Start')
            for gate_wp in wp_np[1:]:
                pos = gate_wp[:3]
                yaw = np.degrees(gate_wp[3])
                orient = [0, 0, yaw]
                ax.scatter(*pos, color='red', s=50)
                self._plot_circle(ax, pos, orient)

        # Trajectory
        ts, pos, _, _, yaws = self.sample(dt)
        ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], color='green', linewidth=2, label='Trajectory')

        # Draw yaw direction arrows every ~10 points
        for i in range(0, len(ts), dim):
            x, y, z = pos[i]
            yaw = yaws[i]
            arrow_scale = 1 
            dx = arrow_scale * np.cos(yaw)
            dy = arrow_scale * np.sin(yaw)
            ax.quiver(x, y, z, dx, dy, 0, color='black', length=0.2, normalize=False)

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.set_title("Minimum Snap with Yaw Arrows")
        ax.legend()
        ax.grid(True)
        ax.view_init(elev=25, azim=135)
        plt.tight_layout()
        plt.show()



    def _plot_circle(self, ax, center, orientation, radius=0.5, resolution=100):
        x, y, z = center
        pitch, roll, yaw = np.radians(orientation)
        theta = np.linspace(0, 2 * np.pi, resolution)
        circle_pts = np.vstack((np.zeros_like(theta), radius * np.cos(theta), radius * np.sin(theta)))
        Rx = np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
        Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        R = Rz @ Ry @ Rx
        circle_world = R @ circle_pts + np.array([[x], [y], [z]])
        ax.plot(circle_world[0], circle_world[1], circle_world[2], color='orange', linewidth=2)

    def plot_velocity_acceleration(self, dt=0.01):
        ts, _, vel, acc, _ = self.sample(dt)

        fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

        axs[0].plot(ts, vel[:, 0], label='vx')
        axs[0].plot(ts, vel[:, 1], label='vy')
        axs[0].plot(ts, vel[:, 2], label='vz')
        axs[0].set_ylabel("Velocity (m/s)")
        axs[0].legend()
        axs[0].grid(True)

        axs[1].plot(ts, acc[:, 0], label='ax')
        axs[1].plot(ts, acc[:, 1], label='ay')
        axs[1].plot(ts, acc[:, 2], label='az')
        axs[1].set_ylabel("Acceleration (m/s²)")
        axs[1].set_xlabel("Time (s)")
        axs[1].legend()
        axs[1].grid(True)

        plt.suptitle("Velocity and Acceleration over Time")
        plt.tight_layout()
        plt.show()


