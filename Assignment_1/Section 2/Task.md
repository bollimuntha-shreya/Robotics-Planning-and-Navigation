# Section 2

TARS have successfully naviagated the harsh environments of that planet and reached the crew's base station. Now you are tasked with ensuring that your 7-dof Franka Panda Arm is able to successfully assist you with some manipulation tasks, while not disrupting any of the cluttered obstacles in the scene.

> Do not get overwhelmed by the provided Robot environment file, it may have multiple functions that you might not require, only use the functions that you feel is actually required for the task.

```text
The goal of this part is to create a scene with some objects (the env has already been initialzed you simply need to do env.spawn_collision_<shape> 
with your choice of obstacle configurations) and plan a trajectory using any search based planning algorithm like RRT.
```

## Task 1

  You may use any exisiting implementation, say from pybullet planning for the entire algorithm

## Task 2

 You need to write your own Sample function (and extend function for added bonus) and ensure that your sampled joint configurations are withing the robotics joint limits (defined in the URDF) in your env.manipulator.joint_lower_limits and upper limits

> For both the tasks, you are required to show a video of the manipulator following the final trajectory.
It is recomended that you record your screen for getting the video.
