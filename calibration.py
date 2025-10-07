import numpy as np
import matplotlib.pyplot as plt
import threading
import time
import cflib.crtp
import yaml
from vicon import ViconObjectTracker
from drone import CrazyflieController
from kalman import Kalman1DVelocity
from scipy.spatial.transform import Rotation as R

# Init drivers globally
cflib.crtp.init_drivers()

with open("drone_params.yaml", "r") as f:
    params = yaml.safe_load(f)

cfg = params["crazyflie_controller"]
VICON_IP = cfg["vicon"]["ip"]
DRONE = cfg["vicon"]["subject_name"]
URI = cfg["crazyflie"]["uri"]
TOTAL_TIME = 100

vicon_data = {"pose": None}
cf_data = {"attitude": None}
stop_event = threading.Event()
data_lock = threading.Lock()

def vicon_pose_thread(cf,tracker, stop_event, rate, kf_x, kf_y, kf_z, kf_roll, kf_pitch, kf_yaw):
    while not stop_event.is_set():
        pose = tracker.get_pose()
        if pose:
            x_raw, y_raw, z_raw, roll_deg_raw, pitch_deg_raw, yaw_deg_raw = pose
            
            # Filter Vicon data (no offsets are applied here)
            x_f, _ = kf_x.update(x_raw)
            y_f, _ = kf_y.update(y_raw)
            z_f, _ = kf_z.update(z_raw)
            roll_f_rad, _ = kf_roll.update(np.radians(roll_deg_raw))
            # NOTE: Your original code inverted pitch here. We'll keep that convention
            # as it likely matches your Crazyflie's internal frame.
            pitch_f_rad, _ = kf_pitch.update(-np.radians(pitch_deg_raw))
            yaw_f_rad, _ = kf_yaw.update(np.radians(yaw_deg_raw))
            #cf.send_extpose(x_f, y_f, z_f, roll_f_rad, pitch_f_rad, yaw_f_rad)

            with data_lock:
                vicon_data["pose"] = {
                    "position": (x_f, y_f, z_f),
                    "orientation": (roll_f_rad, pitch_f_rad, yaw_f_rad)
                }
        time.sleep(rate)

def cf_attitude_thread(cf, stop_event):
    while not stop_event.is_set():
        data = cf.get_attitude()
        with data_lock:
            cf_data["attitude"] = data
        time.sleep(0.01)

def main():
    tracker = ViconObjectTracker(VICON_IP, DRONE)
    cf = CrazyflieController(URI, CF_MASS=cfg["mass"], HOVER_THRUST=cfg["HOVER_THRUST_CF"])

    print("[INFO] Performing sensor comparison. Flight commands are disabled.")

    # Initialize Kalman filters for position and attitude
    kf_x = Kalman1DVelocity(dt=cfg["kalman"]["timestep"])
    kf_y = Kalman1DVelocity(dt=cfg["kalman"]["timestep"])
    kf_z = Kalman1DVelocity(dt=cfg["kalman"]["timestep"])
    kf_roll = Kalman1DVelocity(dt=cfg["kalman"]["timestep"])
    kf_pitch = Kalman1DVelocity(dt=cfg["kalman"]["timestep"])
    kf_yaw = Kalman1DVelocity(dt=cfg["kalman"]["timestep"])
    
     # Connect to the Crazyflie
    
    cf_attitude_t = threading.Thread(target=cf_attitude_thread, args=(cf, stop_event))
    vicon_pose_t = threading.Thread(
        target=vicon_pose_thread, 
        args=(cf, tracker, stop_event, cfg["vicon"]["timestep"], kf_x, kf_y, kf_z, kf_roll, kf_pitch, kf_yaw)
    )
    
    vicon_pose_t.start()
    with data_lock:
        if vicon_data["pose"]:
                vicon_att_rad = vicon_data["pose"]["orientation"]
                vicon_pose = vicon_data["pose"]["position"]
                print(vicon_pose[0], vicon_pose[1], vicon_pose[2], vicon_att_rad[0],vicon_att_rad[1],vicon_att_rad[2])

    cf.connect()
    cf_attitude_t.start()

    plt.ion()
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 15))
    fig.suptitle('Real-Time Attitude Comparison (Crazyflie vs. Vicon)')

    timestamps = []
    cf_rolls, cf_pitches, cf_yaws_aligned = [], [], []
    vicon_rolls, vicon_pitches, vicon_yaws = [], [], []
    
    yaw_offset = None
    start_time = time.time()
    
    while (time.time() - start_time) < TOTAL_TIME and not stop_event.is_set():
        with data_lock:
            if vicon_data["pose"] and cf_data["attitude"]:
                vicon_att_rad = vicon_data["pose"]["orientation"]
                cf_att_rad = cf_data["attitude"]

                # --- KEY CHANGE: Calculate yaw offset once to align frames ---
                if yaw_offset is None:
                    vicon_initial_yaw = vicon_att_rad[2]
                    cf_initial_yaw = cf_att_rad[2]
                    yaw_offset = vicon_initial_yaw - cf_initial_yaw
                    print(f"Yaw offset calculated: {np.degrees(yaw_offset):.2f} degrees")

                # --- KEY CHANGE: `send_extpose` is removed for a true comparison ---
                # cf.send_extpose(...) # This line is removed.

                # Align the Crazyflie's yaw for comparison
                aligned_cf_yaw_rad = cf_att_rad[2] + yaw_offset
                # Handle angle wraparound
                if aligned_cf_yaw_rad > np.pi: aligned_cf_yaw_rad -= 2 * np.pi
                if aligned_cf_yaw_rad < -np.pi: aligned_cf_yaw_rad += 2 * np.pi

                # Log data for plotting
                t = time.time() - start_time
                timestamps.append(t)
                cf_rolls.append(np.degrees(cf_att_rad[0]))
                cf_pitches.append(np.degrees(cf_att_rad[1]))
                cf_yaws_aligned.append(np.degrees(aligned_cf_yaw_rad))
                vicon_rolls.append(np.degrees(vicon_att_rad[0]))
                vicon_pitches.append(np.degrees(vicon_att_rad[1]))
                vicon_yaws.append(np.degrees(vicon_att_rad[2]))

        # Update plots
        if timestamps:
            ax1.clear(); ax2.clear(); ax3.clear()
            
            ax1.plot(timestamps, cf_rolls, label="CF Roll")
            ax1.plot(timestamps, vicon_rolls, label="Vicon Filtered Roll", linestyle="--")
            ax1.set_title("Roll Comparison"); ax1.set_ylabel("Degrees"); ax1.legend(); ax1.grid(True)
            
            ax2.plot(timestamps, cf_pitches, label="CF Pitch")
            ax2.plot(timestamps, vicon_pitches, label="Vicon Filtered Pitch", linestyle="--")
            ax2.set_title("Pitch Comparison"); ax2.set_ylabel("Degrees"); ax2.legend(); ax2.grid(True)
            
            ax3.plot(timestamps, cf_yaws_aligned, label="CF Aligned Yaw")
            ax3.plot(timestamps, vicon_yaws, label="Vicon Filtered Yaw", linestyle="--")
            ax3.set_title("Yaw Comparison (Aligned)"); ax3.set_ylabel("Degrees"); ax3.set_xlabel("Time (s)"); ax3.legend(); ax3.grid(True)

            plt.draw()
            plt.pause(0.05)

    stop_event.set()
    cf_attitude_t.join()
    vicon_pose_t.join()
    cf.stop()
    print("All threads stopped. Crazyflie disconnected.")
    
    plt.ioff()
    plt.show()

if __name__ == "__main__":
    main()