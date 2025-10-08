# Section 2 Code Explanation

This document explains the code found in `section2.py`, which is designed to plan and execute robot trajectories in a simulated environment using the PyBullet physics engine.

## Imports

```python
import pybullet as p
import pybullet_data
import pybullet_planning as pp
from Franka_pybullet_env import RobotEnvironment
import numpy as np
from icecream import ic
from pybullet_planning.motion_planners.rrt_connect import birrt
import time
```

The code imports necessary libraries and modules, including PyBullet for physics simulation, NumPy for numerical operations, and `birrt` from `pybullet_planning` for motion planning.

## Obstacle Configuration

The obstacle configuration is defined as a numpy array. The configuration for each obstacle includes its position, orientation (as quaternions), and size.

## Planning Functions

### `plan_no_col`

```python
def plan_no_col(env, start_config, goal_config):
    sample_fn = env.get_sample_fn()
    def collision_fn(q): return False
    def distance_fn(q1, q2): return np.linalg.norm(np.array(q1) - np.array(q2))

    path = birrt(start_config, goal_config,
                 distance_fn=distance_fn,
                 sample_fn=sample_fn,
                 extend_fn=env.motion_interp,
                 collision_fn=collision_fn,
                 max_iterations=10000,
                 max_time=30)
    return path
```

This function plans a path without considering collisions. It uses the `birrt` algorithm to find a path from `start_config` to `goal_config`.

### `plan_col`

```python
def plan_col(env, start_config, goal_config):
    sample_fn = env.get_sample_fn()
    joints = env.joints
    robot_id = int(env.manipulator)
    collision_fn = env.get_collision_fn(env.manipulator, env.joints, env, env.obs_ids)

    def distance_fn(q1, q2): return np.linalg.norm(np.array(q1) - np.array(q2))
    path = birrt(start_config, goal_config,
                 distance_fn=distance_fn,
                 sample_fn=sample_fn,
                 extend_fn=env.motion_interp,
                 collision_fn=collision_fn,
                 max_iterations=10000,
                 max_time=30,
                 verbose=True)
    return path
```

This function plans a path considering collisions. It also uses the `birrt` algorithm but includes a collision function to avoid obstacles.

## Execution Function

```python
def execute(env, trajectory, draw=False):
    start_time = time.time()
    ic(trajectory.shape[0])
    traj = []
    for i in range(trajectory.shape[0]):
        target_joints = trajectory[i, :7]
        for j, joint_ind in enumerate(env.joints):
            p.resetJointState(env.manipulator, joint_ind, target_joints[j], physicsClientId=env.client_id._client)
        ee_pose = env.get_end_effector_pose()
        traj.append(ee_pose)
        if draw:
            sphere_config = ee_pose.tolist()
            sphere_config.append(0.01)
            env.spawn_spheres(np.array([sphere_config]), color="red")
        time.sleep(0.005)
    end_time = time.time()
    execution_time = end_time - start_time
    print(f"Execution time: {execution_time:.2f} seconds")
    return traj
```

This function executes the planned trajectory by setting the joint states of the robot and optionally drawing the end-effector path.

## Environment Setup

```python
env = RobotEnvironment(gui=True, base_position=(0, 0, 0))
env.draw_coordinate_system(env.base_position)
```

The environment is initialized with a GUI and a base position. The coordinate system is drawn for reference.

## Path Interpolation

```python
def interpolate_path(path, num_points=100):
    ...
```

This function interpolates the trajectory to have a fixed number of waypoints.

## Obstacle Management

### `update_objects`

```python
def update_objects(traj):
    ...
```

This function updates the environment with new obstacles based on the trajectory. The obstacles are generated such that they obstruct the previous trajectory, forcing RRT to plan or solve for another one

### `shuffle_obstacles`

```python
def shuffle_obstacles():
    ...
```
In case an unsolvable environment is generated,
this function shuffles the existing obstacles by randomly changing their positions.

## Main Execution Loop

```python
def run():
    ...
```

This function runs the main loop, planning and executing the trajectory, updating obstacles, and handling collisions.

```python
while True:
    run()
```

The main loop continuously runs the `run` function to plan and execute trajectories.


