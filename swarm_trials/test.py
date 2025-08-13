from crazyflie_py import Crazyswarm

swarm=Crazyswarm()
allcfs=swarm.allcfs
timeHelper=swarm.timeHelper

allcfs.takeoff(targetHeight=1.5, duration=3.5)
timeHelper.sleep(10)
allcfs.land(targetHeight=0.04, duration=3.5)
timeHelper.sleep(5)
