from crazyflie_py import Crazyswarm


TAKEOFF_DURATION = 2.5
HOVER_DURATION = 5


def main():
    swarm = Crazyswarm()
    timeHelper = swarm.timeHelper


    cfall = swarm.allcfs
    for cf_id, cf in cfall.crazyfliesById.items():
        print('Resetting Kalman filter for CF', cf_id)
        cf.setParam('kalman.resetEstimation', 1)
        timeHelper.sleep(2.0)
        cf.setParam('kalman.resetEstimation', 0)
        timeHelper.sleep(1.5)
        print('Kalman filter reset for CF', cf_id)

        
 
    
    
    # sequence = {5:[cfall.crazyfliesById[5].initialPosition, cfall.crazyfliesById[6].initialPosition, cfall.crazyfliesById[7].initialPosition, cfall.crazyfliesById[8].initialPosition, cfall.crazyfliesById[5].initialPosition],
    #             6:[cfall.crazyfliesById[6].initialPosition, cfall.crazyfliesById[7].initialPosition, cfall.crazyfliesById[8].initialPosition, cfall.crazyfliesById[5].initialPosition, cfall.crazyfliesById[6].initialPosition],
    #             7:[cfall.crazyfliesById[7].initialPosition, cfall.crazyfliesById[8].initialPosition, cfall.crazyfliesById[5].initialPosition, cfall.crazyfliesById[6].initialPosition, cfall.crazyfliesById[7].initialPosition],
    #             8:[cfall.crazyfliesById[8].initialPosition, cfall.crazyfliesById[5].initialPosition, cfall.crazyfliesById[6].initialPosition, cfall.crazyfliesById[7].initialPosition, cfall.crazyfliesById[8].initialPosition]}
    

    sequence = {4:[[1.0,1.0,1.5], [3.0,1.0,1.5], [3.0,3.0,1.5], [1.0,3.0,1.5], [1.0,1.0,1.5]]}
                # 3:[[3.0,3.0,1.5], [1.0,3.0,1.5], [1.0,1.0,1.5], [3.0,1.0,1.5], [3.0,3.0,1.5]],}
    

    print("Taking off...")
    cfall.takeoff(targetHeight=1.5, duration=TAKEOFF_DURATION)
    print("Hovering...")
    timeHelper.sleep(TAKEOFF_DURATION + HOVER_DURATION)

    for _ in range(3): # Loop for more iterations of square motion
        for i in range(len(sequence[4])):
            for cf_id, cf in cfall.crazyfliesById.items():
                pos = sequence[cf_id][i]
                cf.goTo(pos, 0, 1.5)
                print(f"Moving CF {cf_id} to position {pos}")
            timeHelper.sleep(5.0)


    print("Landing...")
    cfall.land(targetHeight=0.04, duration=3.5)
    timeHelper.sleep(TAKEOFF_DURATION)


if __name__ == '__main__':
    main()
