import time



class YawPIDController:
    def __init__(self, kp=1.0, ki=0.0, kd=0.05):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.prev_error = 0.0
        self.integral = 0.0

    def wrap_to_pi(self, angle):
        return (angle + np.pi) % (2 * np.pi) - np.pi

    def compute_yaw_rate(self, yaw_des_rad, yaw_current_rad):
        error = self.wrap_to_pi(yaw_des_rad - yaw_current_rad)
        self.integral += error
        derivative = error - self.prev_error
        self.prev_error = error

        yaw_rate = self.kp * error + self.ki * self.integral + self.kd * derivative
        return np.clip(np.degrees(yaw_rate), -200, 200)  



class PIDController:
    """A simple PID controller."""
    def __init__(self, kp, ki, kd, setpoint):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        self.integral = 0
        self.last_error = 0
        self.last_time = time.time()

    def update(self, process_variable):
        """Update the controller and return the control output."""
        current_time = time.time()
        delta_time = current_time - self.last_time

        error = self.setpoint - process_variable
        self.integral += error * delta_time
        derivative = (error - self.last_error) / delta_time

        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)

        self.last_error = error
        self.last_time = current_time
        return output

    def set_setpoint(self, setpoint):
        self.setpoint = setpoint
        self.integral = 0

class CrazyflieHoverController:
    """
    Controller to make a Crazyflie hover at a specific position and altitude.
    """
    def __init__(self, drone_mass=0.027): # Crazyflie 2.1 mass in kg
        # Desired hover position (x, y, z)
        self.hover_pos_setpoint = [0.0, 0.0, 0.5]  # 0.5 meters high
        self.drone_mass = drone_mass
        self.g = 9.81  # Acceleration due to gravity

        # PID controllers for position and altitude
        self.pid_x = PIDController(kp=0.5, ki=0.1, kd=0.2, setpoint=self.hover_pos_setpoint[0])
        self.pid_y = PIDController(kp=0.5, ki=0.1, kd=0.2, setpoint=self.hover_pos_setpoint[1])
        self.pid_z = PIDController(kp=1.5, ki=0.5, kd=0.8, setpoint=self.hover_pos_setpoint[2])
        
        # Yaw rate controller (we just need to keep it at 0)
        self.pid_yaw_rate = YawPIDController(kp=1.0, ki=0.0, kd=0.0, setpoint=0)

    def calculate_commands(self, current_pos, current_quat, current_yaw_rate):
        """
        Calculates the roll, pitch, yaw_rate and thrust_avg commands
        based on current position and orientation.
        """
        # 1. Outer loop: Position control
        # The PID controllers for X and Y output desired world accelerations.
        # These are then converted to pitch and roll commands.
        acc_x_des = self.pid_x.update(current_pos[0])
        acc_y_des = self.pid_y.update(current_pos[1])
        
        # 2. Outer loop: Altitude control
        # The Z PID controller outputs the desired acceleration to maintain altitude.
        acc_z_des = self.pid_z.update(current_pos[2])

        
        
        return acc_x_des, acc_y_des, acc_z_des

        



"""
if __name__ == '__main__':
    # This is a sample main loop. You'll need to integrate this with your
    # specific Crazyflie library's connection and data fetching methods.
    
    # 1. Initialize the controller
    controller = CrazyflieHoverController()

    # 2. Main control loop (conceptual)
    try:
        while True:
            # 3. Get current state from drone (this is a placeholder)
            # You need to get real-time position, quaternion, and yaw rate from your sensors.
            # Example: [x, y, z] in meters
            current_position = [0.1, -0.05, 0.49] 
            # Example: [x, y, z, w] quaternion
            current_orientation_quat = [0.0, 0.0, 0.0, 1.0] 
            # Example: yaw rate in deg/s
            current_yaw_rate = 0.01 

            # 4. Calculate control commands
            roll, pitch, yaw_rate, thrust = controller.calculate_commands(
                current_position, current_orientation_quat, current_yaw_rate
            )

            # 5. Send the commands to the Crazyflie
            # Your_Crazyflie_Communication_Library.send_setpoint(
            #     roll=roll, pitch=pitch, yaw_rate=yaw_rate, thrust_avg=thrust
            # )
            
            # Print for demonstration
            print(f"Roll: {roll:.2f}, Pitch: {pitch:.2f}, Yaw Rate: {yaw_rate:.2f}, Thrust: {thrust:.2f}")

            time.sleep(0.01) # 100 Hz control loop
            
    except KeyboardInterrupt:
        print("Controller stopped.")
        # Make sure to send a zero thrust command before exiting.
        # Your_Crazyflie_Communication_Library.send_setpoint(
        #     roll=0, pitch=0, yaw_rate=0, thrust_avg=0
        # )

"""
