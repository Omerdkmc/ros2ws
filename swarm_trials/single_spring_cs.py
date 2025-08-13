import numpy as np
from crazyflie_py import Crazyswarm
import time
import csv

#Parameters
DT = 0.1  # saniye
HOVER_HEIGHT = 1.5
DURATION = 30
k = 0.1
b=0.0325 # damping coefficient
mass = 0.035
spring_length = 1.5
center=(2.0, 2.0)
fixed_points= [(center[0]-spring_length,center[1]),
               (center[0],center[1]-spring_length),
               (center[0],center[1]+spring_length),
               (center[0]+spring_length,center[1])]

def spring_force(position, fixed_points, spring_length, k, velocity):
    force = np.zeros(2)
    for fixed_pos in fixed_points:
        delta = np.array(fixed_pos) - np.array(position)
        distance = np.linalg.norm(delta)
        velocity = np.array(velocity)
        if distance > 1e-6:
            direction = delta / distance
            force += k * (distance - spring_length) * direction 
    force -= b * velocity  # damping force
    return force

def reset_kalman_filter(cfall, timeHelper):
    for cf_id, cf in cfall.crazyfliesById.items():
        print('Resetting Kalman filter for CF', cf_id)
        cf.setParam('kalman.resetEstimation', 1)
        timeHelper.sleep(2.0)
        cf.setParam('kalman.resetEstimation', 0)
        timeHelper.sleep(1.5)
        print('Kalman filter reset for CF', cf_id)

def main():
    swarm=Crazyswarm()
    timeHelper = swarm.timeHelper
    print("Resetting Kalman filter...")

    cf=swarm.allcfs.crazyflies[0]
    reset_kalman_filter(swarm.allcfs, timeHelper)
    
    timeHelper.sleep(2)
    print("Taking off...")
    cf.takeoff(targetHeight=HOVER_HEIGHT, duration=3)
    timeHelper.sleep(5)
    print("Moving to initial position...")
    cf.goTo([3.0,2.0,1.5],0,3)
    timeHelper.sleep(5)
    print("Starting spring simulation.")

    data = [] 
    t0=time.time()
    while time.time()-t0 < DURATION:

        now = time.time() - t0

        position=cf.position()[:2]  # x, y coordinates
        velocity=cf.velocity()[:2]  # x, y velocity
        force = spring_force(position, fixed_points, spring_length, k, velocity)
        acceleration = force / mass
        velocity += acceleration * DT

        # cf.cmdVelocityWorld([velocity[0],velocity[1],0], 0)
        data.append([now, position[0], position[1], force[0], force[1], velocity[0], velocity[1]])

        cf.cmdHover(vx=velocity[0], vy=velocity[1], z_distance=HOVER_HEIGHT, yaw_rate=0.0)
        timeHelper.sleep(DT)

    cf.notifySetpointsStop()
    cf.goTo([2.0,2.0,1.5],0,3)
    timeHelper.sleep(5.0)
    print("Landing...")
    cf.land(targetHeight=0.04, duration=3.5)
    timeHelper.sleep(3.5)

    # Saving into CSV
    print("Saving data to CSV...")
    with open('/home/swarm_lab/ros2_ws/src/crazyswarm2/swarm_trials/swarm_data/spring_simulation_log.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['time', 'x', 'y', 'force_x', 'force_y', 'vel_x', 'vel_y'])
        writer.writerows(data)

if __name__ == "__main__":
    main()