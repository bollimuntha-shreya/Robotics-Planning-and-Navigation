import pybullet as p
import pybullet_data
import pybullet_planning as pp
from Franka_pybullet_env import RobotEnvironment
import numpy as np
from icecream import ic
from pybullet_planning.motion_planners.rrt_connect import birrt
import time


# env = RobotEnvironment(gui = True, timestep = 1/480, manipulator = True, base_position=(0, 0, 0), benchmarking = False)


''' 
Your obstacle config will be a numpy array of the form (n x dims_per_object ) where n is the number of obstacles of that shape

only the obstacles spawned through spawn_collision_<shape> will be considerd for collision checking

the config for each obstacle will be of the form (position orientation_quaternions sizes)  

For example, for a cuboid it will be of length 3+4+3 = 10     (X, Y, Z, x, y, z, w, lx, ly, lz)   where X Y Z is the position and x y x w are the quaternions.

'''

# Define obstacle configurations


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


def plan_col(env, start_config, goal_config):
    sample_fn = env.get_sample_fn()
    joints = env.joints
    robot_id = int(env.manipulator)
    collision_fn = env.get_collision_fn(
        env.manipulator, env.joints, env, env.obs_ids)

    def distance_fn(q1, q2): return np.linalg.norm(np.array(q1) - np.array(q2))
    path = birrt(start_config,
                 goal_config,
                 distance_fn=distance_fn,
                 sample_fn=sample_fn,
                 extend_fn=env.motion_interp,
                 collision_fn=collision_fn,
                 max_iterations=10000,
                 max_time=30,
                 verbose=True)
    return path


def execute(env, trajectory, draw=False):
    start_time = time.time()
    ic(trajectory.shape[0])
    traj = []
    for i in range(trajectory.shape[0]):
        target_joints = trajectory[i, :7]
        for j, joint_ind in enumerate(env.joints):
            p.resetJointState(env.manipulator, joint_ind,
                              target_joints[j], physicsClientId=env.client_id._client)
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


env = RobotEnvironment(gui=True, base_position=(0, 0, 0))
env.draw_coordinate_system(env.base_position)

cuboid_config = np.array([])

env.spawn_collision_cuboids(cuboid_config, color="blue")
# start_config = env.get_joint_positions()
start_config = np.array([
    1.891843767250652,
    -1.411593783695663,
    1.934826318443548,
    -2.8402740185693887,
    2.639493108708522,
    0.4708419290782855,
    1.8397184234599901
], dtype=np.float64)
collision_fn = env.get_collision_fn(
    env.manipulator, env.joints, env, env.obs_ids)



# while True:
#     if collision_fn(start_config):
#         sample_func = env.get_sample_fn()
#         start_config = sample_func()
#         ic(start_config)
#     else:
#         ic("correct")
#         ic(start_config)
#         break

goal_config = env.joint_upper_limits

ic(env.get_end_effector_pose())
final_pose = [0.1,0.1,0.1,0,0,0,1]
# jpos = env.inverse_kinematics(final_pose)
# ic(jpos)

# while collision_fn(goal_config):
#     sample_func = env.get_sample_fn()
#     goal_config = sample_func()
#     ic(goal_config)

from scipy.interpolate import interp1d
import time

def interpolate_path(path, num_points=100):
    """Interpolates the trajectory to have a fixed number of waypoints."""
    path = np.array(path)  # Convert to numpy array if not already
    num_waypoints, num_joints = path.shape

    if num_waypoints < 2:
        return path  # Not enough points to interpolate, return as is

    old_indices = np.linspace(0, 1, num_waypoints)
    new_indices = np.linspace(0, 1, num_points)

    interpolated_path = np.zeros((num_points, num_joints))

    for j in range(num_joints):  # Interpolating each joint angle separately
        interp_func = interp1d(old_indices, path[:, j], kind='linear', fill_value="extrapolate")
        interpolated_path[:, j] = interp_func(new_indices)

    return interpolated_path

def interpolate_pathV2(path,num_points=100):
    if len(path) < num_points/10:
        for i in range(len(path)-1):
            q1 = path[i]
            q2 = path[i+1]
            path_segment = env.motion_interp(q1,q2)
            path = np.insert(path,i+1,path_segment,axis=0)
        return path
    else:
        return path

def update_objects(traj,OBTRUCT=False):
    if OBTRUCT:
        if len(traj) > 0:
            for _ in range(4):
                index = np.random.randint(0, len(traj))
                position = traj[index][:3] + np.random.uniform(-0.1, 0.1, size=3)
                orientation = [0, 0, 0, 1]
                size = [0.1, 0.1, 0.1]
                cuboid_config = np.array([np.concatenate([position, orientation, size])])
                env.spawn_collision_cuboids(cuboid_config, color="blue")
    else:
        cuboid_config = np.random.uniform(low=[-0.5, -0.5, 0, 0, 0, 0, 1, 0.05, 0.05, 0.05], 
                          high=[0.5, 0.5, 1, 0, 0, 0, 1, 0.1, 0.1, 0.1], 
                          size=(4, 10))
        env.spawn_collision_cuboids(cuboid_config, color="blue")

def spawn_trajectory(traj):
    sphere_config = []
    for i in range(len(traj)):
        if i % 1 == 0:
            sphere_config.append(
                [traj[i][0], traj[i][1], traj[i][2], 0, 0, 0, 1, 0.01]
            )
    env.spawn_spheres(np.array(sphere_config), color="red")

def shuffle_obstacles():
    """Shuffles the existing obstacles by randomly changing their positions."""
    if len(env.obs_ids) == 0:
        return  # No obstacles to shuffle

    new_cuboid_config = []
    for obs_id in env.obs_ids:
        # Get current obstacle pose
        pos, orn = p.getBasePositionAndOrientation(obs_id, physicsClientId=env.client_id._client)

        # Shuffle position slightly while keeping the same size and orientation
        new_x = pos[0] + np.random.uniform(-0.2, 0.2)  # Slight random shift
        new_y = pos[1] + np.random.uniform(-0.2, 0.2)
        new_z = pos[2]  # Keep height same
        size = [0.1,0.1,0.1]  # Assuming obstacle sizes are stored

        new_cuboid_config.append([new_x, new_y, new_z, *orn, *size])

    env.clear_obstacles()
    time.sleep(1)  # Wait for the obstacles
    env.spawn_collision_cuboids(np.array(new_cuboid_config), color="blue")

def run():
    traj = []
    USE_COLLISION_CHECKING = True
    if USE_COLLISION_CHECKING:
        path = plan_col(env, start_config, goal_config)
    else:
        path = plan_no_col(env, start_config, goal_config)
    if path is not None and len(path) > 0:
        path = np.array(path)[:, :7]
        path_new = interpolate_path(path)
        traj = execute(env, path_new, draw=True)
    else:
        print("No valid path found!")
        shuffle_obstacles()
        return
    env.clear_obstacles()
    env.move_joints(start_config, timeout=100, speed=2)
    update_objects(traj)
    # time.sleep(3)


while True:
    run()


''' 
The goal of this part is to create a scene with some objects (the env has already been initialzed you simply need to do env.spawn_collision_<shape> 
with your choice of obstacle config) and plan a trajectory using any search based planning algorithm like RRT.


Task 1:  You may use any exisiting implementation, say from pybullet planning for the entire algorithm


Task 2 (Bonus): You need to write your own Sample function (and extend function for added bonus) and ensure that 
your sampled joint configurations are withing the robotics joint limits (defined in the URDF) in your env.manipulator.joint_lower_limits and upper limits

'''
