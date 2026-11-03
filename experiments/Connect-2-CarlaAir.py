#!/usr/bin/env python3
"""
hello_carla_air.py - First CARLA-Air script
"""

import carla
import airsim

def main():
    # ════════════════════════════════════════════════════════
    # Connect to CARLA
    # ════════════════════════════════════════════════════════
    print("Connecting to CARLA...")
    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)

    world = client.get_world()
    map_name = world.get_map().name.split("/")[-1]

    print(f"  CARLA connected!")
    print(f"  Current map: {map_name}")
    print(f"  Available blueprints: {len(world.get_blueprint_library())}")

    # ════════════════════════════════════════════════════════
    # Connect to AirSim
    # ════════════════════════════════════════════════════════
    print("\nConnecting to AirSim...")
    air_client = airsim.MultirotorClient(port=41451)
    air_client.confirmConnection()

    state = air_client.getMultirotorState()
    pos = state.kinematics_estimated.position

    print(f"  AirSim connected!")
    print(f"  Drone position: ({pos.x_val:.1f}, {pos.y_val:.1f}, {pos.z_val:.1f})")

    # ════════════════════════════════════════════════════════
    # Summary
    # ════════════════════════════════════════════════════════
    print("\n" + "=" * 40)
    print("CARLA-Air is ready!")
    print("  CARLA: localhost:2000")
    print("  AirSim: localhost:41451")
    print("=" * 40)

if __name__ == "__main__":
    main()
