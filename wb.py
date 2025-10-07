import time
import numpy as np
import matplotlib.pyplot as plt
from drone import CrazyflieController
from vicon import ViconObjectTracker
import cflib.crtp
from kalman import Kalman1DVelocity

# === Configuration ===
VICON_IP = "192.168.1.2"
DRONE_NAME = "karteek_drone"
CRAZYFLIE_URI = "radio://0/80/2M"
DURATION = 6.0  # seconds
DT = 0.01       # 100 Hz
DT2 = 0.002

kf_x = Kalman1DVelocity(dt=DT2)
kf_y = Kalman1DVelocity(dt=DT2)
kf_z = Kalman1DVelocity(dt=DT2)
kf_roll = Kalman1DVelocity(dt=DT2)
kf_pitch = Kalman1DVelocity(dt=DT2)
kf_yaw = Kalman1DVelocity(dt=DT2)

def main():
    # Initialize Vicon
    vicon_tracker = ViconObjectTracker(VICON_IP, DRONE_NAME)

    # Initialize Crazyflie
    cflib.crtp.init_drivers()
    crazyflie = CrazyflieController(uri=CRAZYFLIE_URI)
    

    print("\n[INFO] Monitoring Crazyflie orientation for 6 seconds...\n")

    # Storage arrays
    times = []
    vicon_r, vicon_p, vicon_y = [], [], []
    cf_r, cf_p, cf_y = [], [], []



    t_start = time.time()


    crazyflie.connect()

    state = crazyflie.get_state()
    print(state)
    cf_iroll = state.get("stabilizer.roll", 0.0)
    cf_ipitch = state.get("stabilizer.pitch", 0.0)
    cf_iyaw = state.get("stabilizer.yaw", 0.0)
    pose =  vicon_tracker.get_pose()
    print(pose)
    roll_off = pose[3] - cf_iroll
    pitch_off = pose[4] - cf_ipitch
    yaw_off = pose[5] - cf_iyaw
    
    #crazyflie.set_initial_yaw_and_reset(np.radians(ya))

    while time.time() - t_start < 1:
        vicon_pose = vicon_tracker.get_pose()
        if vicon_pose:
                x,y,z,r,p,ya = vicon_pose
                kf_x.update(x)
                kf_y.update(y)
                kf_z.update(z)
                kf_roll.update(r-roll_off)
                kf_pitch.update(p-pitch_off)
                kf_yaw.update(ya-yaw_off)
                time.sleep(0.002)
                crazyflie.send_extpose(x, y, z, r,p,ya)
            




    t_start = time.time()

    try:
        while time.time() - t_start < DURATION:
            t_now = time.time() - t_start

            # Get Vicon orientation
            vicon_pose = vicon_tracker.get_pose()
            if vicon_pose:
                x,y,z,r,p,ya = vicon_pose
                x,_ = kf_x.update(x)
                y,_ = kf_y.update(y)
                z,_ = kf_z.update(z)
                roll_w, _  = kf_roll.update(r-roll_off)
                pitch_w, _ = kf_pitch.update(p-pitch_off)
                yaw_w, _   = kf_yaw.update(ya-yaw_off)
            else:
                roll_w, pitch_w, yaw_w = (0.0, 0.0, 0.0)

            # Get onboard orientation
            crazyflie.send_extpose(x, y, z,roll_w, pitch_w, yaw_w)
            state = crazyflie.get_state()
            roll_b = state.get("stabilizer.roll", 0.0)
            pitch_b = state.get("stabilizer.pitch", 0.0)
            yaw_b = state.get("stabilizer.yaw", 0.0)

            # Store
            times.append(t_now)
            vicon_r.append(roll_w)
            vicon_p.append(pitch_w)
            vicon_y.append(yaw_w)
            cf_r.append(roll_b)
            cf_p.append(pitch_b)
            cf_y.append(yaw_b)

            time.sleep(DT)

    finally:
        crazyflie.stop()

    # Plotting
    times = np.array(times)
    plt.figure(figsize=(12, 8))

    plt.subplot(311)
    plt.plot(times, vicon_r, label='Vicon Roll')
    plt.plot(times, cf_r, label='Crazyflie Roll')
    plt.ylabel("Roll (deg)")
    plt.legend()

    plt.subplot(312)
    plt.plot(times, vicon_p, label='Vicon Pitch')
    plt.plot(times, cf_p, label='Crazyflie Pitch')
    plt.ylabel("Pitch (deg)")
    plt.legend()

    plt.subplot(313)
    plt.plot(times, vicon_y, label='Vicon Yaw')
    plt.plot(times, cf_y, label='Crazyflie Yaw')
    plt.ylabel("Yaw (deg)")
    plt.xlabel("Time (s)")
    plt.legend()

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
