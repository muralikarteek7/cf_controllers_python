import numpy as np


class Kalman1DVelocity:
    def __init__(self, dt, process_var=0.1, meas_var=0.01):
        self.dt = dt

        # State: [position, velocity]
        self.x = np.array([[0], [0]])

        # State covariance matrix
        self.P = np.eye(2)

        # State transition matrix
        self.F = np.array([[1, dt],
                           [0, 1]])

        # Control input matrix (none)
        self.B = np.array([[0],
                          [0]])

        # Measurement matrix: we measure position only
        self.H = np.array([[1, 0]])

        # Measurement noise covariance
        self.R = np.array([[meas_var]])

        # Process noise covariance
        q = process_var
        self.Q = np.array([[q*dt**4/4, q*dt**3/2],
                           [q*dt**3/2, q*dt**2]])

    def update(self, z):
        # Prediction
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        # Measurement update
        y = np.array([[z]]) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x += K @ y
        self.P = (np.eye(2) - K @ self.H) @ self.P

        # Return filtered position and velocity
        return self.x.flatten()

    def get_position(self):
        return self.x[0, 0]

    def get_velocity(self):
        return self.x[1, 0]



class Kalman1D:
    def __init__(self, dt, process_var, meas_var):
        self.dt = dt  # Time step
        self.A = np.array([[1, dt],
                           [0, 1]])  # State transition matrix
        self.H = np.array([[1, 0]])   # Measurement matrix

        self.Q = process_var * np.array([[dt**4/4, dt**3/2],
                                         [dt**3/2, dt**2]])  # Process noise
        self.R = np.array([[meas_var]])  # Measurement noise

        self.P = np.eye(2)  # Initial estimation covariance
        self.x = np.zeros((2, 1))  # Initial state: [position; velocity]

    def predict(self):
        self.x = self.A @ self.x
        self.P = self.A @ self.P @ self.A.T + self.Q

    def update(self, measurement):
        z = np.array([[measurement]])
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.P = (np.eye(2) - K @ self.H) @ self.P

    def filter(self, measurement):
        self.predict()
        self.update(measurement)
        return self.x[0, 0]
