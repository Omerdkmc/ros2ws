import time
import rclpy
from crazyflie_py import Crazyswarm

### TEST CODE FOR HOVERING WITH VELOCITY COMMANDS AND NOTIFYSETPOINTSSTOP###

HOVER_Z = 1.5
HOVER_TIME = 4.0

def main():
    swarm = Crazyswarm()
    timeHelper = swarm.timeHelper

    # Takeoff all CFs
    swarm.allcfs.takeoff(targetHeight=HOVER_Z, duration=2.5)
    timeHelper.sleep(3.0)

    # Send hover setpoint using the new method
    for _ in range(int(HOVER_TIME * 20)):  # 20 Hz
        for cf in swarm.allcfs.crazyflies:
            cf.cmdHover(vx=0.5, vy=0.5, z_distance=HOVER_Z, yaw_rate=0.0)
        timeHelper.sleep(0.05)
    cf.notifySetpointsStop()
    # Land all CFs
    swarm.allcfs.land(targetHeight=0.04, duration=2.5)
    timeHelper.sleep(3.0)

    rclpy.shutdown()

if __name__ == "__main__":
    main()