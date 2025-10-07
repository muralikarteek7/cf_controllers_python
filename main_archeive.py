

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
HORIZON = 10
VELOCITY_MAX = cfg["max_velocity"]
ACC_MAX = cfg["max_acceleration"]
KALMAN_POS_STD = cfg["kalman"]["position_stddev"]
KALMAN_VEL_STD = cfg["kalman"]["velocity_stddev"]
ACC_Z_INITIAL = cfg["state"]["acc_z_init"] 
VEC_Z_INITIAL = cfg["state"]["vec_z_init"]


kf_x = Kalman1DVelocity(dt=cfg["kalman"]["timestep"], process_var=5, meas_var=0.01)
kf_y = Kalman1DVelocity(dt=cfg["kalman"]["timestep"], process_var=5, meas_var=0.01)
kf_z = Kalman1DVelocity(dt=cfg["kalman"]["timestep"], process_var=5, meas_var=0.01)
kf_roll = Kalman1DVelocity(dt=cfg["kalman"]["timestep"])
kf_pitch = Kalman1DVelocity(dt=cfg["kalman"]["timestep"])
kf_yaw = Kalman1DVelocity(dt=cfg["kalman"]["timestep"])



ref_state = {}
ref_lock = threading.Lock()

drone_pose = {"pose": None}
pose_lock = threading.Lock()

desired_yaw = c_double(0.0)
rate_cmd_yaw = c_double(0.0)
yaw_lock = threading.Lock()

x_des = c_double(0.0)
y_des = c_double(0.0)
z_des = c_double(1)
ref_pose_lock = threading.Lock()

accel_cmd_log = {"accel": None, "roll_cmd": None, "pitch_cmd": None}
accel_lock = threading.Lock()

desired_accel = {"ax": 0.0, "ay": 0.0, "az": 0.0}
accel_input_lock = threading.Lock()

yaw_pid = YawPIDController(kp=cfg["yaw_pid"]["kp"], ki=cfg["yaw_pid"]["ki"], kd=cfg["yaw_pid"]["kd"])
#mpc = MPCController(horizon=HORIZON, dt=DT2, vmax=VELOCITY_MAX, amax=ACC_MAX, ainitial = [ACC_X_INITIAL, 0, ACC_Z_INITIAL])


pid_x = PIDController(kp =cfg["pid"]["kp_xy"], ki =cfg["pid"]["ki_xy"], kd =cfg["pid"]["kd_xy"], setpoint=0.0)
pid_y = PIDController(kp =cfg["pid"]["kp_xy"], ki =cfg["pid"]["ki_xy"], kd =cfg["pid"]["kd_xy"], setpoint=0.0)
pid_z = PIDController(kp =cfg["pid"]["kp_z"], ki =cfg["pid"]["ki_z"], kd =cfg["pid"]["kd_z"], setpoint=0.5)


BUFFER_SIZE = cfg["crazyflie"]["buffer_size"]
pose_buffer = deque(maxlen=BUFFER_SIZE)
accel_buffer = deque(maxlen=BUFFER_SIZE)
yaw_buffer = deque(maxlen=BUFFER_SIZE)


cf_iroll = 0
cf_ipitch = 0
cf_iyaw = 0




def wrap_angle_deg(angle):
    """
    Wrap angle to [-180, 180] degrees.
    """
    return ((angle + 180) % 360) - 180


def ref_update_loop(stop_event, traj, dt):
    t0 = time.time()
    while not stop_event.is_set():
        sim_time = time.time() - t0
        horizon_states = []

        for i in range(HORIZON + 1):
            t_eval = sim_time + i * DT1
            snapshot = traj.evaluate(t_eval)
            pos = snapshot["pos"]
            vel = snapshot["vel"]
            horizon_states.append(np.concatenate([pos, vel]))

        horizon_array = np.stack(horizon_states)  # shape: (HORIZON+1, 6)

        with ref_lock:
            ref_state["horizon"] = horizon_array

        time.sleep(dt)




def vicon_pose_thread(tracker, cf, stop_event,rate):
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
                #print(drone_pose)
                pose_buffer.append(filtered_pose)
                #cf.send_extpose(x, y, z, roll, pitch, yaw)

        time.sleep(rate)


def mpc_loop(stop_event, rate):
    while not stop_event.is_set():
        with ref_lock:
            ref_horizon = ref_state.get("horizon")

        with pose_lock:
            pose = drone_pose.get("pose", None)

        if pose and ref_horizon is not None:
            x_sim = np.concatenate([pose["position"], pose["velocity"]])  # shape: (6,)
            acc_cmd = mpc.solve(x_sim, ref_horizon)  # ref_horizon is (N+1, 6)

            with accel_input_lock:
                desired_accel["ax"], desired_accel["ay"], desired_accel["az"] = acc_cmd

        time.sleep(rate)




def hover_pid(cf, stop_event, rate):
    while not stop_event.is_set():
        with pose_lock:
            pose = drone_pose.get("pose", None)
        if pose:
            yaw_current_rad = np.radians(pose["orientation"][2])
            curr_x_pos = pose["position"][0]
            curr_y_pos = pose["position"][1]
            curr_z_pos = pose["position"][2]
            #print(curr_x_pos, curr_y_pos, curr_z_pos)
            roll, pitch, yaw = pose["orientation"]
            with yaw_lock:
                yaw_des_rad = desired_yaw.value
            yaw_rate = yaw_pid.compute_yaw_rate(yaw_des_rad, yaw_current_rad)
            with ref_pose_lock:
                x_d = x_des.value
                y_d = y_des.value
                z_d = z_des.value
            ax = pid_x.update(x_d, curr_x_pos)
            ay = pid_y.update(y_d, curr_y_pos)
            az = pid_z.update(z_d, curr_z_pos)

            MAX_ACCEL_Z = 7.0  # m/s²
            az = np.clip(az, -MAX_ACCEL_Z, MAX_ACCEL_Z)

            print(curr_z_pos,az)

            #print(x_d, curr_x_pos, ax, y_d, curr_y_pos, ay, z_d, curr_z_pos, az)
            #cf.send_acceleration_command(0,0,az, roll, pitch, yaw, yaw_rate)
            cf.send_acceleration_command(-ax,-ay,az, roll, pitch, yaw, yaw_rate)
            #cf.send_acceleration_command(1,0,2, roll, pitch, yaw,0)

        time.sleep(rate)


def yaw_loop(stop_event,rate):
    while not stop_event.is_set():
        with pose_lock:
            pose = drone_pose.get("pose", None)
        if pose:
            yaw_current_rad = np.radians(pose["orientation"][2])
            with yaw_lock:
                yaw_des_rad = desired_yaw.value
            yaw_rate = yaw_pid.compute_yaw_rate(yaw_des_rad, yaw_current_rad)
            with yaw_lock:
                rate_cmd_yaw.value = yaw_rate
            yaw_buffer.append({"desired": np.degrees(yaw_des_rad), "current": np.degrees(yaw_current_rad), "rate": np.degrees(yaw_rate)})
        time.sleep(rate)


def control_loop(cf, stop_event, rate):
    while not stop_event.is_set():
        with pose_lock:
            pose = drone_pose.get("pose", None)
        if pose:
            roll, pitch, yaw = pose["orientation"]
            with accel_input_lock:
                ax, ay, az = desired_accel["ax"], desired_accel["ay"], desired_accel["az"]
            with yaw_lock:
                yaw_rate = np.radians(rate_cmd_yaw.value)

            if(ax == 0 and ay == 0 and az == 0):
                result = send_acceleration_command_rpy(cf, 0,0,0,0,0,0,0)
            else:
                result = send_acceleration_command_rpy(cf, ax, ay, az, roll, pitch, yaw, 0)
            with accel_lock:
                accel_cmd_log["accel"] = result["a_body"]
                accel_cmd_log["roll_cmd"] = result["roll_deg"]
                accel_cmd_log["pitch_cmd"] = result["pitch_deg"]
            accel_buffer.append(result)
        time.sleep(rate)


def logging_thread(stop_event,rate):
    while not stop_event.is_set():
        log_entry = {"time": time.time()}
        with pose_lock:
            pose = drone_pose.get("pose", None)
            if pose:
                pos = pose["position"]
                vel = pose["velocity"]
                ori = pose["orientation"]
                ang_vel = pose["angular_velocity"]
                log_entry.update({
                    "x": pos[0], "y": pos[1], "z": pos[2],
                    "vx": vel[0], "vy": vel[1], "vz": vel[2],
                    "roll": ori[0], "pitch": ori[1], "yaw": ori[2],
                    "vroll": ang_vel[0], "vpitch": ang_vel[1], "vyaw": ang_vel[2],
                })
        with accel_lock:
            if accel_cmd_log["accel"] is not None:
                acc = accel_cmd_log["accel"]
                log_entry.update({
                    "ax_body": acc[0], "ay_body": acc[1], "az_body": acc[2],
                    "roll_cmd": accel_cmd_log["roll_cmd"], "pitch_cmd": accel_cmd_log["pitch_cmd"]
                })
        with accel_input_lock:
            log_entry.update({
                "ax_world_des": desired_accel["ax"],
                "ay_world_des": desired_accel["ay"],
                "az_world_des": desired_accel["az"]
            })
        logger.log_dict(log_entry)
        time.sleep(rate)

"""
def get_pose(tracker):
    while True:
        pose = tracker.get_pose()
        if pose:
            return pose
        time.sleep(0.1)

"""



def main():

    print
    tracker = ViconObjectTracker(VICON_IP, DRONE)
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

    state = cf.get_state()
    cf_iroll = state.get("stabilizer.roll", 0.0)
    cf_ipitch = state.get("stabilizer.pitch", 0.0)
    cf_iyaw = state.get("stabilizer.yaw", 0.0)
    pose =  tracker.get_pose()




    vicon_thread = threading.Thread(target=vicon_pose_thread, args=(tracker, cf , stop_event, cfg["vicon"]["timestep"]), daemon=True)
    vicon_thread.start()

    while drone_pose["pose"] is None:
        print("[INFO] Waiting for Vicon pose...")
        time.sleep(0.05)

    

    
    

    with accel_input_lock:
        desired_accel["ax"] = 0
        desired_accel["ay"] = 0
        desired_accel["az"] = 2
    
    
    if cfg["crazyflie"]["mode"] == "hover":
        threads = [
                   threading.Thread(target=hover_pid, args=(cf, stop_event,cfg["pid"]["timestep"]), daemon=True),
        ]

    elif cfg["crazyflie"]["mode"] == "trajectory":

        threads = [
            threading.Thread(target=yaw_loop, args=(stop_event,), daemon=True),
            threading.Thread(target=control_loop, args=(cf, stop_event), daemon=True),
            threading.Thread(target=logging_thread, args=(stop_event,), daemon=True),
            threading.Thread(target=mpc_loop, args=(stop_event,), daemon=True),
            threading.Thread(target=ref_update_loop, args=(stop_event, traj, DT2), daemon=True),
            
        ]

    for t in threads:
        t.start()


    time.sleep(TOTAL_TIME)
    stop_event.set()
    for t in threads:
        t.join()
    vicon_thread.join()

    cf.stop()
    #logger.save_csv("flight_log.csv")

    print("[INFO] All threads stopped. Crazyflie disconnected.")

if __name__ == '__main__':
    main()

