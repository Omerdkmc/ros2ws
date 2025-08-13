from crazyflie_py import Crazyswarm
swarm = Crazyswarm()
timeHelper = swarm.timeHelper
swarm.allcfs.land(targetHeight=0.04, duration=3.5)
timeHelper.sleep(2.5)