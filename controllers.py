import casadi as ca
import numpy as np
import time
import math


class MPCController:
    def __init__(self, horizon=10, dt=0.01, vmax=0.7, amax=7.0, xmax=2, ymax=4, zmax=2 , ainitial = [0,0,2]):
        self.N = horizon
        self.dt = dt
        self.vmax = vmax
        self.amax = amax
        self.xmax = xmax
        self.ymax = ymax
        self.zmax = zmax
        self.prev_solution = np.zeros(self.N * 3)
        self._build_optimizer()
        self.ainitial = np.array(ainitial)  # Initial acceleration command

    def _build_optimizer(self):
        nx = 6  # [x, y, z, vx, vy, vz]
        nu = 3  # [ax, ay, az]

        x = ca.SX.sym('x', nx)
        u = ca.SX.sym('u', nu)

        # Dynamics model
        x_next = ca.vertcat(
            x[0:3] + x[3:6] * self.dt,
            x[3:6] + u * self.dt
        )
        self.dyn_func = ca.Function('dyn', [x, u], [x_next])

        # Cost weights increase it for higher penality Q[:3] penality for position and Q[3:] Penality for velocity
        Q = np.diag([40, 40, 150, 4, 4, 15])
        R = np.diag([0.1, 0.1, 0.1])

        # Symbolic optimization variables
        U_seq = [ca.SX.sym(f'u_{k}', nu) for k in range(self.N)]
        opt_vars = ca.vertcat(*U_seq)

        # Constraints
        lbx = [-self.amax] * self.N * nu
        ubx = [self.amax] * self.N * nu

        # Parameters: initial state and reference trajectory
        self.x0 = ca.SX.sym('x0', nx)
        self.x_refs = ca.SX.sym('x_refs', nx * (self.N + 1))

        # Build cost over the prediction horizon
        cost = 0
        g = []
        lbg = []
        ubg = []

        Xk = self.x0
        for k in range(self.N):
            u_k = U_seq[k]
            Xk = self.dyn_func(Xk, u_k)

            xk_ref = self.x_refs[nx * (k + 1):nx * (k + 2)]
            cost += ca.mtimes([(Xk - xk_ref).T, Q, (Xk - xk_ref)]) + ca.mtimes([u_k.T, R, u_k])

            # ||v||^2 <= vmax^2
            g.append(Xk[3]**2 + Xk[4]**2 + Xk[5]**2)
            lbg.append(0.0)
            ubg.append(self.vmax ** 2)

            # |x| <= 2
            g.append(Xk[0])
            lbg.append(-self.xmax)
            ubg.append(self.xmax)

            # |y| <= 2
            g.append(Xk[1])
            lbg.append(-self.ymax)
            ubg.append(self.ymax)

            # 0 < z < 2
            g.append(Xk[2])
            lbg.append(0.0)
            ubg.append(self.zmax)

        xN_ref = self.x_refs[nx * self.N: nx * (self.N + 1)]
        cost += ca.mtimes([(Xk - xN_ref).T, Q, (Xk - xN_ref)])


        nlp = {
            'x': opt_vars,
            'f': cost,
            'p': ca.vertcat(self.x0, self.x_refs),
            'g': ca.vertcat(*g)
        }

        opts = {"ipopt.print_level": 0, "print_time": 0}
        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

        self.nx = nx
        self.nu = nu
        self.lbx = lbx
        self.ubx = ubx
        self.lbg = lbg
        self.ubg = ubg

    def solve(self, current_state, reference_states):
        assert reference_states.shape[0] == self.N + 1
        p = np.concatenate([current_state, reference_states.flatten()])

        x0_guess = np.roll(self.prev_solution, -3)
        x0_guess[-3:] = self.ainitial  # set initial guess for az to 2.0 m/s²


        sol = self.solver(
            x0=x0_guess,
            lbx=self.lbx,
            ubx=self.ubx,
            p=p,
            lbg=self.lbg,
            ubg=self.ubg
        )

        u_opt = sol['x'].full().flatten()
        self.prev_solution = u_opt.copy()
        return u_opt[:3]




class YawPIDController:
    def __init__(self, kp=1.0, ki=0.0, kd=0.05, integrator_limit=5.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integrator_limit = integrator_limit # Limit in rad*sec
        self.prev_error = 0.0
        self.integral = 0.0
        self.last_time = time.time() # Initialize last_time

    def wrap_to_pi(self, angle):
        """Wrap angle to [-pi, pi] radians."""
        return (angle + np.pi) % (2 * np.pi) - np.pi

    def compute_yaw_rate(self, yaw_des_rad, yaw_current_rad):
        """
        Compute the yaw rate command.
        This function now calculates its own dt.
        """
        current_time = time.time()
        delta_time = current_time - self.last_time

        # Avoid division by zero on the first frame
        if delta_time == 0:
            return 0.0

        error = self.wrap_to_pi(yaw_des_rad - yaw_current_rad)

        # --- Integral with internally calculated dt and clamping ---
        self.integral += error * delta_time
        if self.integrator_limit > 0:
            self.integral = np.clip(self.integral, -self.integrator_limit, self.integrator_limit)

        # --- Derivative with internally calculated dt ---
        derivative = (error - self.prev_error) / delta_time

        self.prev_error = error
        self.last_time = current_time # Update last_time for the next iteration

        # Final PID calculation
        yaw_rate_rad = self.kp * error + self.ki * self.integral + self.kd * derivative

        # Clip the final output to a safe range in degrees/sec
        return np.clip(np.degrees(yaw_rate_rad), -200, 200)

    def reset(self):
        """Resets the integral, previous error, and timer."""
        self.integral = 0.0
        self.prev_error = 0.0
        self.last_time = time.time()



class PIDController:
    """A simple PID controller."""
    def __init__(self, kp, ki, kd, setpoint):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = 0.0
        self.integral = 0
        self.last_error = 0
        self.last_time = time.time()

    def update(self,setpoint, process_variable):
        """Update the controller and return the control output."""

        self.setpoint = setpoint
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