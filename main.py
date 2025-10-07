import numpy as np
import matplotlib.pyplot as plt
from vicon import ViconObjectTracker
from drone import CrazyflieController
from controllers import MPCController, YawPIDController, PIDController
from min_snap import MinSnapPlanner, visualize_trajectory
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
NUM_GATES = cfg["num_gates"]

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

accel_cmd = {"ax": 0.0, "ay": 0.0, "az": 0.0, "yaw_rate": 0.0}
accel_lock = threading.Lock()

yaw_rate = {}
yaw_lock = threading.Lock()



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

def vicon_pose_thread(tracker , stop_event,rate):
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


def trajectory_thread(planner, stop_event, rate):
    start_time = time.time()
    speed_factor = 2.0  # Or any other factor you want
    
    while not stop_event.is_set():
        # Scale the current time by the speed factor
        current_time = speed_factor * (time.time() - start_time)
        
        # Check if the trajectory is finished
        if current_time > planner.cumulative_times[-1]:
            stop_event.set()
            print("[INFO] Trajectory finished. Exiting trajectory thread.")
            break
            
            
        state = planner.evaluate(current_time)
        
        if state:
            with ref_lock:
                ref_state['x'] = state['pos'][0]
                ref_state['y'] = state['pos'][1]
                ref_state['z'] = state['pos'][2]
                ref_state['roll'] = 0.0
                ref_state['pitch'] = 0.0
                ref_state['yaw'] = state['yaw']
        
        time.sleep(rate)

def hover_pid(stop_event, rate):
    start_time = time.time() # Start timer for plotting
    yaw_pid_active = False
    while not stop_event.is_set():
        with pose_lock:
            pose = drone_pose.get("pose", None)

        if pose:
            curr_x_pos, curr_y_pos, curr_z_pos = pose["position"]

            with ref_lock:
                x_d = ref_state.get('x')
                y_d = ref_state.get('y')
                z_d = ref_state.get('z')
                #yaw_des_rad = ref_state.get('yaw')
            


            ax = pid_x.update(x_d, curr_x_pos)
            ay = pid_y.update(y_d, curr_y_pos)
            az = pid_z.update(z_d, curr_z_pos)

            MAX_ACCEL_Z = 7.0
            ax = np.clip(ax, -MAX_ACCEL_Z, MAX_ACCEL_Z)
            ay = np.clip(ay, -MAX_ACCEL_Z, MAX_ACCEL_Z)
            az = np.clip(az, -MAX_ACCEL_Z, MAX_ACCEL_Z)


            with accel_lock:
                accel_cmd["ax"] = ax 
                accel_cmd["ay"] = ay
                accel_cmd["az"] = az

            #cf.send_acceleration_command(-ax,-ay,az, roll, pitch, yaw_current_rad,0)

        time.sleep(rate)

def yaw_pid(stop_event, rate):
    while not stop_event.is_set():
        with pose_lock:
            pose = drone_pose.get("pose", None)
        if pose:
            _, _, yaw_current_rad = pose["orientation"]
            with ref_lock:
                yaw_des_rad = ref_state.get('yaw')
            
            yaw_rate = yaw_pid.compute_yaw_rate(yaw_des_rad, yaw_current_rad)
            MAX_YAW_RATE = 200
            yaw_rate = np.clip(yaw_rate, -MAX_YAW_RATE, MAX_YAW_RATE)

            with yaw_lock:
                yaw_rate["yaw_rate"] = yaw_rate

        time.sleep(rate)



def control_loop(cf, stop_event, rate):

    with pose_lock:
        pose = drone_pose.get("pose", None)
    if pose:
        roll, pitch, yaw = pose["orientation"]
        with accel_lock:
            ax = accel_cmd["ax"]
            ay = accel_cmd["ay"]
            az = accel_cmd["az"]
            #with yaw_lock:
            #    yaw_rate = yaw_rate.get("yaw_rate", 0.0)
        cf.send_acceleration_command(-ax, -ay, az, roll, pitch, yaw, 0)
    time.sleep(rate)




def get_pose(tracker):
    while True:
        pose = tracker.get_pose()
        if pose:
            return pose
        time.sleep(0.1)

def main():
    print("[INFO] Starting Crazyflie controller...")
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

    vicon_thread = threading.Thread(target=vicon_pose_thread, args=(tracker , stop_event, cfg["vicon"]["timestep"]), daemon=True)
    vicon_thread.start()

    while drone_pose["pose"] is None:
        print("[INFO] Waiting for Vicon pose...")
        time.sleep(0.05)

    time.sleep(1) 

    print("got drone pose")
    waypoints = []
    if cfg["crazyflie"]["mode"] == "trajectory": 
        gates = [ViconObjectTracker(VICON_IP, f"gate{i+1}") for i in range(NUM_GATES)]
        print("[INFO] Waiting for valid poses...")
        gate_poses = [get_pose(g) for g in gates]
        print("[INFO] Got all poses.")
    
        
        with pose_lock:
            pose = drone_pose.get("pose", None)
            if pose:
                # Note: The orientation from your kalman filter is already in radians
                roll, pitch, yaw_current_rad = pose["orientation"]
                curr_x_pos, curr_y_pos, curr_z_pos = pose["position"]
                waypoints = [[curr_x_pos, curr_y_pos, curr_z_pos+0.5 , roll, pitch, yaw_current_rad]]
                itr = cfg["iterations"]
                for i in range(itr):
                    for g in gate_poses:
                        waypoints.append([*g[:3],np.radians(g[3]), np.radians(g[4]), np.radians(g[5])])
                waypoints.append([curr_x_pos, curr_y_pos, curr_z_pos , roll, pitch, yaw_current_rad])

    time.sleep(1)  # Additional wait to ensure stable readings
    threads = [] 

    plantime = 0
    if cfg["crazyflie"]["mode"] == "hover":
        # Set the desired hover position from the config
        threads.append(
            threading.Thread(target=hover_pid, args=( stop_event,cfg["pid"]["timestep"]), daemon=True)
        )
        threads.append(
        threading.Thread(target=hover_pid, args=(cf, stop_event, cfg["pid"]["timestep"]), daemon=True)
        )

    elif cfg["crazyflie"]["mode"] == "trajectory":
        planner =  MinSnapPlanner()
        success = planner.plan(waypoints=waypoints, avg_velocity=cfg["trajectory"]["avg_velocity"])
        if not success:
            print("[ERROR] Trajectory planning failed. Exiting.")
            cf.stop()
            return
        
        visualize_trajectory(planner, waypoints)
        plantime = planner.cumulative_times[-1]
        print("total time of the trajectory ", plantime)
        print(f"[WARNING] Mode '{cfg['crazyflie']['mode']}' is not fully implemented with plotting.")
        with ref_lock:
            ref_state['x'] = waypoints[0][0]
            ref_state['y'] = waypoints[0][1]
            ref_state['z'] = waypoints[0][2]
            ref_state['roll'] = waypoints[0][3]
            ref_state['pitch'] = waypoints[0][4]
            ref_state['yaw'] = waypoints[0][5]
        
        # Start the PID thread first
        pid_thread = threading.Thread(target=hover_pid, args=(stop_event, cfg["pid"]["timestep"]), daemon=True)
        pid_thread.start()

        control_thread = threading.Thread(target=control_loop, args=(cf, stop_event, cfg["pid"]["timestep"]), daemon=True)
        control_thread.start()
        
        print("[INFO] Waiting 5 seconds for drone to stabilize at starting waypoint...")
        time.sleep(5)
        print("[INFO] Starting trajectory following.")
        
        # Now start the trajectory thread
        trajectory_thread_instance = threading.Thread(target=trajectory_thread, args=(planner, stop_event, cfg["pid"]["timestep"]), daemon=True)
        trajectory_thread_instance.start()
        
        threads = [pid_thread, control_thread, trajectory_thread_instance]

    # This part should be outside the if/elif block
    try:
        while not stop_event.is_set():
            time.sleep(plantime)
    except KeyboardInterrupt:
        print("[INFO] Keyboard interrupt detected. Stopping threads...")
        stop_event.set()

    print("[INFO] Stopping threads...")
    for t in threads:
        t.join()
    vicon_thread.join()

    cf.stop()
    print("[INFO] All threads stopped. Crazyflie disconnected.")





if __name__ == '__main__':
    main()


