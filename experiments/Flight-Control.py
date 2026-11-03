# Imports
import airsim
import time

def main():
    # Connect to AirSim
    air_client = airsim.MultirotorClient(port=41451)
    air_client.confirmConnection()
    print("Connected to Carla-Air!")
    
# Reset the drone to its initial state
    air_client.reset()
    print("Drone State: init")
    
    # Wait for state to reset fully
    time.sleep(6.5) 
    
    # Enable API Control
    air_client.enableApiControl(True)
    air_client.armDisarm(True)
    print("API control enabled and drone armed.")
    
    
    # Drone Takeoff
    air_client.takeoffAsync().join()
    print("Drone has taken off.")
    
    # Drone stablization
    time.sleep(3)
    
    # Drone Movement
    air_client.moveToPositionAsync(5, 0, -1, 3).join()  # Move along +X
    air_client.moveToPositionAsync(5, 5, -1, 3).join()  # Move along +Y
    air_client.moveToPositionAsync(0, 5, -1, 3).join()  # Move along -X
    air_client.moveToPositionAsync(0, 0, -1, 3).join()  # Move along -Y
    print("Route Complete!")
if __name__ == "__main__":
    main()