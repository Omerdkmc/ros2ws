import numpy as np
from crazyflie_py import Crazyswarm
import time
import csv
import threading
import rclpy

# Flocking simulation for swarm of Crazyflies. 
# Modeled after Reynolds' Boids algorithm 
# inspired paper: "Flocking Algorithm for Autonomous Flying Robots" by G. Vasarhelyi, T. Vicsek et al.


def square_boundary(center):
    # Define a rectangle with explicit corners relative to center (0,0):
    # corners: (-1.04,  1.7), (-1.04, -1.4), ( 1.7,  1.7), ( 1.7, -1.4)
    # Note: center offset is added so this works if center != (0,0).
    xmin = -2.30 + center[0]
    xmax =  2.50 + center[0]
    ymin = -2.67 + center[1]
    ymax =  2.80 + center[1]
    return xmin, xmax, ymin, ymax

def saturate(vec, vmax):
    n = np.linalg.norm(vec)
    if n > vmax and n > 1e-9:
        return vec * (vmax / n)
    return vec

def friction_term(pos_i, vel_i, pos_neighbors, vel_neighbors, friction_coeff, rmin=0.3):
    """
    Viscous alignment: sum_j  C_frict / max(d^2, rmin^2) * (v_j - v_i).
    """
    acc = np.zeros(2, dtype=float)
    for pj, vj in zip(pos_neighbors, vel_neighbors):
        dvec = pj - pos_i
        d2 = float(np.dot(dvec, dvec))
        w = friction_coeff / max(d2, rmin*rmin)
        acc += w * (vj - vel_i)
    return acc

def repulsion_term(pos_i, pos_neighbors, repulsion_coeff, interaction_radius):
    """
    Linear repulsion inside r0; zero outside.
    v_rep_ij = D * (1 - d/r0) * u_ij,    for d < r0, u_ij = (pos_i - pos_j)/d
    """
    acc = np.zeros(2, dtype=float)
    r0 = interaction_radius
    for pj in pos_neighbors:
        dvec = pos_i - pj
        d = float(np.linalg.norm(dvec))
        if d < r0 and d > 1e-4:
            acc += repulsion_coeff * (1.0 - d / r0) * (dvec / d)
    return acc

def shill_term(pos_i, center, shill_coeff, wall_buffer=0.45):
    """
    Soft wall push pointing toward center when too close to any wall.
    Uses the rectangular boundary defined above.
    """
    xmin, xmax, ymin, ymax = square_boundary(center)
    x, y = pos_i
    d_left  = x - xmin
    d_right = xmax - x
    d_down  = y - ymin
    d_up    = ymax - y
    d_wall = min(d_left, d_right, d_down, d_up)

    if d_wall >= wall_buffer:
        return np.zeros(2, dtype=float)

    # Push direction = toward center (simple and robust)
    to_center = np.array(center) - pos_i
    n = np.linalg.norm(to_center)
    if n < 1e-6:
        return np.zeros(2, dtype=float)
    u = to_center / n

    w = shill_coeff * (1.0 - d_wall / wall_buffer)  # ramps up near wall
    return w * u

def self_propulsion(vel_i, v_nominal, fallback_dir=None):
    """
    Keep a cruise speed v_nominal along current heading.
    If nearly stopped, use a gentle fallback direction (e.g., toward center-of-mass).
    """
    speed = float(np.linalg.norm(vel_i))
    if speed > 0.05:
        return v_nominal * (vel_i / speed)
    if fallback_dir is not None:
        fd = np.array(fallback_dir, dtype=float)
        n = np.linalg.norm(fd)
        if n > 1e-6:
            return 0.6 * v_nominal * (fd / n)  # smaller push if “bootstrapping”
    return np.zeros(2, dtype=float)

def dij(pos_i, pos_j):
    return np.linalg.norm(np.array(pos_i) - np.array(pos_j))


#########################################################################################################

# -----------------------------
# Main
# -----------------------------

def main():
    swarm = Crazyswarm()
    cfall = swarm.allcfs
    timeHelper = swarm.timeHelper

    HOVER_HEIGHT = 0.50
    DURATION = 120.0          # seconds of flocking control
    CTRL_HZ = 40.0           # send setpoints at 20 Hz
    dt = 1.0 / CTRL_HZ
    center = (0.0, 0.0)

    # --- Flocking params ---
    v_nominal = 0.50         # 0.15 m/s nominal cruise speed in the plane
    vmax_cmd  = 0.55         # 0.22 m/s safety clamp on commanded vx, vy
    tau_ctrl  = 0.85         # 0.85 s, 1st-order smoothing time constant for commands 
    alpha = min(1.0, dt / max(1e-3, tau_ctrl))

    friction_coeff = 0.65          # 0.65
    repulsion_coeff = 0.60           # 0.60
    shill_coeff = 0.70               # 0.40
    interaction_radius = 1.50       # 0.70
    # boundary_half_length = 1.50
    wall_buffer = 0.75              # 0.30

    # Pick your CF IDs here 
    drone_ids = [1,3,4,5,6,7]
    # drone_ids = [3,4,6]
    id2cf = {cid: cfall.crazyfliesById[cid] for cid in drone_ids}

    print("Taking off…")
    cfall.takeoff(targetHeight=HOVER_HEIGHT, duration=3.0)
    timeHelper.sleep(8.0)

    # ----------------- Logging thread -----------------
    position_logs = {cf_id: [] for cf_id in drone_ids}
    log_lock = threading.Lock()
    # Prevent concurrent calls into rclpy (cf.position()/cf.velocity()), which call rclpy.spin_once.
    cf_call_lock = threading.Lock()
    stop_logging = threading.Event()

    def log_xyv(stop_event, interval=0.1):
        while not stop_event.is_set():
            with log_lock:
                for cf_id, cf in id2cf.items():
                    try:
                        # serialize calls that invoke rclpy.spin_once
                        with cf_call_lock:
                            pos = cf.position()   # [x,y,z]
                            try:
                                vel3 = cf.velocity()  # [vx,vy,vz] if available
                                vel = vel3[:2]
                            except Exception:
                                vel = np.array([0.0, 0.0])
                        timestamp = timeHelper.time()
                        position_logs[cf_id].append([timestamp, pos[0], pos[1], vel[0], vel[1]])
                    except Exception as e:
                        print(f"[log] CF {cf_id} error: {e}")
            time.sleep(interval)

    logging_thread = threading.Thread(target=log_xyv, args=(stop_logging, 0.1), daemon=True)
    logging_thread.start()

    print("Starting flocking control…")
    t0 = timeHelper.time()

    # Keep per-agent previous commands for smoothing
    v_cmd_prev = {cid: np.zeros(2, dtype=float) for cid in drone_ids}

    try:
        while timeHelper.time() - t0 < DURATION:
            # Gather current states
            pos = {}
            vel = {}
            for cid, cf in id2cf.items():
                # serialize calls that invoke rclpy.spin_once
                with cf_call_lock:
                    p = cf.position()
                    pos[cid] = np.array([p[0], p[1]], dtype=float)
                    try:
                        v3 = cf.velocity()
                        vel[cid] = np.array([v3[0], v3[1]], dtype=float)
                    except Exception:
                        vel[cid] = np.zeros(2, dtype=float)

            # Compute commands
            for cid_i, cf_i in id2cf.items():
                pi = pos[cid_i]
                vi = vel[cid_i]

                # Neighborhood
                nbr_pos = []
                nbr_vel = []
                for cid_j, cf_j in id2cf.items():
                    if cid_j == cid_i:
                        continue
                    pj = pos[cid_j]
                    if np.linalg.norm(pj - pi) <= interaction_radius + 0.05:
                        nbr_pos.append(pj)
                        nbr_vel.append(vel[cid_j])

                # Fallback direction: weak pull toward local CoM (helps kickstart from rest)
                fallback_dir = None
                if len(nbr_pos) > 0:
                    local_com = np.mean(np.vstack([pi] + nbr_pos), axis=0)
                    fallback_dir = local_com - pi

                v_des = np.zeros(2, dtype=float)
                v_des += self_propulsion(vi, v_nominal, fallback_dir=fallback_dir)
                v_des += repulsion_term(pi, nbr_pos, repulsion_coeff, interaction_radius)
                v_des += friction_term(pi, vi, nbr_pos, nbr_vel, friction_coeff)
                v_des += shill_term(pi, center, shill_coeff, wall_buffer=wall_buffer)

                # Smooth + clamp
                v_cmd = (1.0 - alpha) * v_cmd_prev[cid_i] + alpha * v_des
                v_cmd = saturate(v_cmd, vmax=vmax_cmd)
                v_cmd_prev[cid_i] = v_cmd

                # Send command (world-frame hover velocity in XY, hold Z)
                cf_i.cmdHover(vx=float(v_cmd[0]), vy=float(v_cmd[1]),
                              z_distance=HOVER_HEIGHT, yaw_rate=0.0)

            timeHelper.sleep(dt)

    finally:
        # Stop sending setpoints so CF firmware can exit hover mode cleanly
        print("Stopping setpoints…")
        for cf in id2cf.values():
            try:
                cf.notifySetpointsStop()
            except Exception:
                pass

        # Stop logging
        stop_logging.set()
        logging_thread.join(timeout=1.0)

        # Save logs
        for cf_id, log in position_logs.items():
            filename = f"/home/swarm_lab/ros2_ws/src/crazyswarm2/swarm_trials/swarm_data/simple_flock/flock_cf{cf_id}_positions.csv"
            try:
                with open(filename, 'w', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow(["timestamp", "x", "y", "vx", "vy"])
                    writer.writerows(log)
                print(f"Saved position log for CF {cf_id} to {filename}")
            except Exception as e:
                print(f"Could not save log for CF {cf_id}: {e}")

        print("Landing…")
        cfall.land(targetHeight=0.04, duration=4.5)
        timeHelper.sleep(5.0)

if __name__ == "__main__":
    main()

