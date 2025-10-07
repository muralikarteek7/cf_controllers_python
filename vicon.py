import pyvicon_datastream as pv
from pyvicon_datastream import tools
import math

class ViconObjectTracker:
    def __init__(self, ip_address: str, object_name: str):
        self.object_name = object_name
        self.ip_address = ip_address

        # Connect to Vicon
        self.vicon_client = pv.PyViconDatastream()
        ret = self.vicon_client.connect(self.ip_address)

        if ret != pv.Result.Success:
            raise ConnectionError(f"Connection to {self.ip_address} failed")

        print(f"[Vicon] Connected to {self.ip_address} for '{object_name}'")

        # Object tracker
        print("did not crash")
        self.tracker = tools.ObjectTracker(self.ip_address)
        print("did not crash 2")

    def get_pose(self):
        try:
            pose_data = self.tracker.get_position(self.object_name)[2][0]

            x = float(pose_data[2]) / 1000.0  # mm → m
            y = float(pose_data[3]) / 1000.0
            z = float(pose_data[4]) / 1000.0

            roll  = math.degrees(float(pose_data[5]))
            pitch = math.degrees(float(pose_data[6]))
            yaw   = math.degrees(float(pose_data[7]))

            return (x, y, z, roll, pitch, yaw)

        except Exception as e:
            print(f"[Vicon] Error reading pose of '{self.object_name}': {e}")
            return None
