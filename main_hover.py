import numpy as np
import matplotlib.pyplot as plt
from vicon import ViconObjectTracker
from drone import CrazyflieController
from controllers import MPCController, YawPIDController, PIDController
from trajectory_global import MinimumSnapTrajectory
import cflib.crtp
import threading
import time
from kalman import Kalman1DVelocity
from ctypes import c_double
from logger import Logger
from collections import deque
import pandas as pd
import yaml

logger = Logger()
cflib.crtp.init_drivers()


with open("drone_params.yaml", "r") as f:
    params = yaml.safe_load(f)

cfg = params["crazyflie_controller"]


VICON_IP = cfg["vicon"]["ip"]
DRONE = cfg["vicon"]["subject_name"]
URI = cfg["crazyflie"]["uri"]

TOTAL_TIME = cfg["crazyflie"]["sim_time"]
HORIZON = 20
VELOCITY_MAX = cfg["max_velocity"]
ACC_MAX = cfg["max_acceleration"]
KALMAN_POS_STD = cfg["kalman"]["position_stddev"]
KALMAN_VEL_STD = cfg["kalman"]["velocity_stddev"]
ACC_Z_INITIAL = cfg["state"]["acc_z_init"]
VEC_Z_INITIAL = cfg["state"]["vec_z_init"]


kf_x = Kalman1DVelocity(dt=cfg["kalman"]["timestep"], process_var=5, meas_var=0.01)
kf_y = Kalman1DVelocity(dt=cfg["kalman"]["timestep"], process_var=5, meas_var=0.01)
kf_z = Kalman1DVelocity(dt=cfg["kalman"]["timestep"], process_var=5, meas_var=0.01)
kf_roll = Kalman1DVelocity(dt=cfg["kalman"]["timestep"], process_var=5, meas_var=0.01)
kf_pitch = Kalman1DVelocity(dt=cfg["kalman"]["timestep"], process_var=5, meas_var=0.01)
kf_yaw = Kalman1DVelocity(dt=cfg["kalman"]["timestep"], process_var=5, meas_var=0.01)



ref_state = {}
ref_lock = threading.Lock()

drone_pose = {"pose": None}
pose_lock = threading.Lock()

desired_yaw = c_double(0.0)
rate_cmd_yaw = c_double(0.0)
yaw_lock = threading.Lock()

x_des = c_double(0.0)
y_des = c_double(0.0)
z_des = c_double(1.0) # Default setpoint
ref_pose_lock = threading.Lock()

accel_cmd_log = {"accel": None, "roll_cmd": None, "pitch_cmd": None}
accel_lock = threading.Lock()

desired_accel = {"ax": 0.0, "ay": 0.0, "az": 0.0}
accel_input_lock = threading.Lock()

yaw_pid = YawPIDController(kp=cfg["yaw_pid"]["kp"], ki=cfg["yaw_pid"]["ki"], kd=cfg["yaw_pid"]["kd"])

pid_x = PIDController(kp =cfg["pid"]["kp_xy"], ki =cfg["pid"]["ki_xy"], kd =cfg["pid"]["kd_xy"], setpoint=0.0)
pid_y = PIDController(kp =cfg["pid"]["kp_xy"], ki =cfg["pid"]["ki_xy"], kd =cfg["pid"]["kd_xy"], setpoint=0.0)
pid_z = PIDController(kp =cfg["pid"]["kp_z"], ki =cfg["pid"]["ki_z"], kd =cfg["pid"]["kd_z"], setpoint=0.5)


BUFFER_SIZE = cfg["crazyflie"]["buffer_size"]
pose_buffer = deque(maxlen=BUFFER_SIZE)
accel_buffer = deque(maxlen=BUFFER_SIZE)
yaw_buffer = deque(maxlen=BUFFER_SIZE)

# --- New data stores for plotting ---
z_log = []
az_log = []
time_log = []
log_lock = threading.Lock()

def vicon_pose_thread(tracker, stop_event,rate):
    while not stop_event.is_set():
        pose = tracker.get_pose()
        if pose:
            x, y, z, roll, pitch, yaw = pose
            x_f, vx = kf_x.update(x)
            y_f, vy = kf_y.update(y)
            z_f, vz = kf_z.update(z)
            roll_f, vroll = kf_roll.update(np.radians(roll))
            pitch_f, vpitch = kf_pitch.update(np.radians(pitch))
            yaw_f, vyaw = kf_yaw.update(np.radians(yaw))

            filtered_pose = {
                "position": (x_f, y_f, z_f),
                "orientation": (roll_f, pitch_f, yaw_f),
                "velocity": (vx, vy, vz),
                "angular_velocity": (vroll, vpitch, vyaw)
            }

            with pose_lock:
                drone_pose["pose"] = filtered_pose
                pose_buffer.append(filtered_pose)

        time.sleep(rate)


def hover_pid(cf, stop_event, rate):
    start_time = time.time() # Start timer for plotting
    yaw_pid_active = False
    while not stop_event.is_set():
        with pose_lock:
            pose = drone_pose.get("pose", None)
        if pose:
            # Note: The orientation from your kalman filter is already in radians
            roll, pitch, yaw_current_rad = pose["orientation"]
            curr_x_pos, curr_y_pos, curr_z_pos = pose["position"]

            with yaw_lock:
                yaw_des_rad = desired_yaw.value
            
            yaw_rate = 0.0
            if time.time() > start_time + 10:
                if not yaw_pid_active:
                    yaw_pid.reset()
                    yaw_pid_active = True
                yaw_rate = yaw_pid.compute_yaw_rate(yaw_des_rad, yaw_current_rad)
            with ref_pose_lock:
                x_d = x_des.value
                y_d = y_des.value
                z_d = z_des.value
            ax = pid_x.update(x_d, curr_x_pos)
            ay = pid_y.update(y_d, curr_y_pos)
            az = pid_z.update(z_d, curr_z_pos)

            MAX_ACCEL_Z = 7.0
            ax = np.clip(ax, -MAX_ACCEL_Z, MAX_ACCEL_Z)
            ay = np.clip(ay, -MAX_ACCEL_Z, MAX_ACCEL_Z)
            az = np.clip(az, -MAX_ACCEL_Z, MAX_ACCEL_Z)


            MAX_YAW_RATE = 200

            yaw_rate = np.clip(yaw_rate, -MAX_YAW_RATE, MAX_YAW_RATE)

            # --- Log data for plotting ---
            with log_lock:
                current_time = time.time() - start_time
                time_log.append(current_time)
                z_log.append(yaw_current_rad * 360/3.14)  # Convert to degrees for easier interpretation
                az_log.append(-yaw_rate)

            # Send the final command
            cf.send_acceleration_command(-ax,-ay,az, roll, pitch, yaw_current_rad, 0)

        time.sleep(rate)


def main():
    print("[INFO] Starting Crazyflie controller...")
    
    stop_event = threading.Event()


    cf = CrazyflieController(uri=URI, logger=logger, CF_MASS = cfg["mass"], HOVER_THRUST=cfg["HOVER_THRUST_CF"], K_THRUST=cfg["K_THRUST"])
    print('[INFO] Connecting to Crazyflie...')
    cf.connect()
    print('[INFO] Crazyflie connected.')

    print("[INFO] Warming up motors...")
    for _ in range(100):
        cf.send_setpoint(0, 0, 0, 0)
        time.sleep(0.01)
    print("[INFO] Warmup complete.")


    tracker = ViconObjectTracker(VICON_IP, DRONE)
    #vicon_thread = threading.Thread(target=vicon_pose_thread, args=(tracker , stop_event, cfg["vicon"]["timestep"]), daemon=True)
    #vicon_thread.start()

    while drone_pose["pose"] is None:
        print("[INFO] Waiting for Vicon pose...")
        time.sleep(0.05)

    time.sleep(1)  # Additional wait to ensure stable readings

    if cfg["crazyflie"]["mode"] == "hover":
        # Set the desired hover position from the config

        threads = [
                   threading.Thread(target=hover_pid, args=(cf, stop_event,cfg["pid"]["timestep"]), daemon=True),
        ]
    else:
        # Placeholder for your trajectory mode
        print(f"[WARNING] Mode '{cfg['crazyflie']['mode']}' is not fully implemented with plotting.")
        threads = []


    for t in threads:
        t.start()


    time.sleep(TOTAL_TIME)
    stop_event.set()

    print("[INFO] Stopping threads...")
    for t in threads:
        t.join()
    vicon_thread.join()

    cf.stop()
    print("[INFO] All threads stopped. Crazyflie disconnected.")

    # --- PLOTTING SECTION ---
    print("[INFO] Generating plots...")
    plt.figure(figsize=(12, 10))
    plt.suptitle("PID Controller Analysis", fontsize=16)

    # Plot Z position
    plt.subplot(2, 1, 1)
    plt.plot(time_log, z_log, label='x Position (m)', color='b')
    # Draw a line for the setpoint
    with ref_pose_lock:
        plt.axhline(y=z_des.value, color='r', linestyle='--', label=f'Setpoint ({z_des.value}m)')
    plt.title('Altitude vs. Time')
    plt.ylabel('x Position (m)')
    plt.grid(True)
    plt.legend()

    # Plot commanded Z acceleration
    plt.subplot(2, 1, 2)
    plt.plot(time_log, az_log, label='Commanded az (m/s^2)', color='g')
    plt.title('Commanded Vertical Acceleration vs. Time')
    plt.ylabel('ax (m/s^2)')
    plt.xlabel('Time (s)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


if __name__ == '__main__':
    main()


