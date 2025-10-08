import pybullet as p
import pybullet_utils.bullet_client as bc
import pybullet_data
import pybullet_planning as pp
import numpy as np
import time
import re
import os
import torch


class RobotEnvironment:

    def __init__(self, gui = True, timestep = 1/480, manipulator = True, base_position = (0,0,0), benchmarking = False):

        self.n = 50
        self.c = 7

        self.points_list = []
        
        self.client_id = bc.BulletClient(p.GUI if gui else p.DIRECT)            # Initialize the bullet client
        self.client_id.setAdditionalSearchPath(pybullet_data.getDataPath())     # Add pybullet's data package to path
        self.client_id.setTimeStep(timestep)                                    # Set simulation timestep
        self.client_id.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0)        # Disable Shadows
        self.client_id.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)            # Disable Frame Axes

        self.timestep = timestep
        self.benchmarking = benchmarking
        self.num_collisions = 0
        p.setAdditionalSearchPath(pybullet_data.getDataPath())      # Add pybullet's data package to path   

        self.colors = {'black': np.array([0., 0., 0.]) / 255.0,
                       'blue': np.array([20, 30, 255]) / 255.0,  # blue
                       'green': np.array([0, 255, 0]) / 255.0,  # green
                       'dark_blue': np.array([78, 121, 167]) / 255.0,
                       'dark_green': np.array([89, 161, 79]) / 255.0,
                       'brown': np.array([156, 117, 95]) / 255.0,  # brown
                       'orange': np.array([242, 142, 43]) / 255.0,  # orange
                       'yellow': np.array([237, 201, 72]) / 255.0,  # yellow
                       'gray': np.array([186, 176, 172]) / 255.0,  # gray
                       'red': np.array([255, 0, 0]) / 255.0,  # red
                       'purple': np.array([176, 122, 161]) / 255.0,  # purple
                       'cyan': np.array([118, 183, 178]) / 255.0,  # cyan
                       'light_cyan': np.array([0, 255, 255]) / 255.0,
                       'light_pink': np.array([255, 105, 180]) / 255.0,
                       'pink': np.array([255, 157, 167]) / 255.0}  # pink
                       
        
        target = self.client_id.getDebugVisualizerCamera()[11]          # Get cartesian coordinates of the camera's focus
        self.client_id.resetDebugVisualizerCamera(                      # Reset initial camera position
            cameraDistance=1.5,
            cameraYaw=90,
            cameraPitch=-25,
            cameraTargetPosition=target,
        )
        
        p.resetSimulation()                             
        self.client_id.setGravity(0, 0, -9.8)           # Set Gravity

        self.plane = self.client_id.loadURDF("plane.urdf", basePosition=(0, 0, 0), useFixedBase=True)   # Load a floor
        
        self.client_id.changeDynamics(                  # Set physical properties of the floor
            self.plane,
            -1,
            lateralFriction=1.1,
            restitution=0.5,
            linearDamping=0.5,
            angularDamping=0.5,
        )

        self.base_position = base_position
        if manipulator:
            self.initialize_manipulator(base_position=self.base_position)

        self.obs_ids = []

    def initialize_manipulator(self, base_position, urdf_file = "franka_panda/panda.urdf"):

        self.manipulator = self.client_id.loadURDF(urdf_file, basePosition = base_position, useFixedBase = True)
        self.joints = []

        for i in range(self.client_id.getNumJoints(self.manipulator)):

            info = self.client_id.getJointInfo(self.manipulator, i)

            joint_id = info[0]
            joint_name = info[1].decode("utf-8")
            joint_type = info[2]

            if joint_name == "panda_grasptarget_hand":
                self.end_effector = joint_id

            if joint_type == self.client_id.JOINT_REVOLUTE:
                self.joints.append(joint_id)

        self.joint_lower_limits = np.array([-166*(np.pi/180), 
                                           -101*(np.pi/180), 
                                           -166*(np.pi/180), 
                                           -176*(np.pi/180),
                                           -166*(np.pi/180),
                                           -1*(np.pi/180),
                                           -166*(np.pi/180)])
        
        self.joint_upper_limits = np.array([166*(np.pi/180), 
                                           101*(np.pi/180), 
                                           166*(np.pi/180), 
                                           -4*(np.pi/180),
                                           166*(np.pi/180),
                                           215*(np.pi/180),
                                           166*(np.pi/180)])
        
        links_folder_path = '/franka_panda/meshes/collision/'
        links_folder_path = os.path.dirname(os.path.abspath(__file__)) + links_folder_path
        try:
            link_file_names = os.listdir(links_folder_path)
        except OSError as e:
            print(f"Error reading files in folder: {e}")
       
        self.link_meshes = {}
        self.link_dimensions = {}
        self.link_centers = {}

        self.link_index_to_name = ['link0', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7',
                                   'hand', 'finger', 'finger', 'finger', 'finger']

        for file_name in link_file_names:

            if file_name[-4:] == ".obj":
                vertices = []
                link_name = file_name[:-4]
                with open(links_folder_path + file_name, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith('v '):
                            vertex = re.split(r'\s+', line)[1:4]
                            vertex = np.array([float(coord) for coord in vertex])
                            vertices.append(vertex)
                self.link_meshes[link_name] = np.array(vertices)
                max_point = np.max(self.link_meshes[link_name], axis = 0)
                min_point = np.min(self.link_meshes[link_name], axis = 0)
                self.link_dimensions[link_name] = max_point - min_point
                self.link_centers[link_name] = self.link_dimensions[link_name]/2 + min_point
    
    
    
    def spawn_cuboids(self, cuboid_config, color):

        for i in range(cuboid_config.shape[0]):
            
            vuid = self.client_id.createVisualShape(p.GEOM_BOX, 
                                        halfExtents = cuboid_config[i, 7:]/2,
                                        rgbaColor = np.hstack([self.colors[color], np.array([1.0])]))

            obs_id = self.client_id.createMultiBody(baseVisualShapeIndex = vuid, 
                                                basePosition = cuboid_config[i, :3], 
                                                baseOrientation = cuboid_config[i, 3:7])
            
            self.obs_ids.append(obs_id)

    def spawn_cylinders(self, cylinder_config, color):

        for i in range(cylinder_config.shape[0]):
            
            vuid = self.client_id.createVisualShape(p.GEOM_CYLINDER, 
                                        radius = cylinder_config[i, 7],
                                        length = cylinder_config[i, 8],
                                        rgbaColor = np.hstack([self.colors[color], np.array([1.0])]))

            obs_id = self.client_id.createMultiBody(baseVisualShapeIndex = vuid, 
                                                basePosition = cylinder_config[i, :3], 
                                                baseOrientation = cylinder_config[i, 3:7])
            
            self.obs_ids.append(obs_id)

    def spawn_spheres(self, sphere_config, color):

        for i in range(sphere_config.shape[0]):
            
            vuid = self.client_id.createVisualShape(p.GEOM_SPHERE, 
                                        radius = sphere_config[i, 7],
                                        rgbaColor = np.hstack([self.colors[color], np.array([1.0])]))

            obs_id = self.client_id.createMultiBody(baseVisualShapeIndex = vuid, 
                                                basePosition = sphere_config[i, :3], 
                                                baseOrientation = sphere_config[i, 3:7])
            
            self.obs_ids.append(obs_id)
    
    def spawn_collision_cuboids(self, cuboid_config, color = None, grasp = False):

        if grasp == True:
            baseMass = 0.001
            # color = random.choice(["blue","red","green","black"])
            color = 'black'
        else:
            baseMass = 0.
            if not color:
                color = 'yellow'

        for i in range(cuboid_config.shape[0]):
            
            cuid = self.client_id.createCollisionShape(p.GEOM_BOX, 
                                                       halfExtents = cuboid_config[i, 7:]/2)
            
            vuid = self.client_id.createVisualShape(p.GEOM_BOX, 
                                                    halfExtents = cuboid_config[i, 7:]/2,
                                                    rgbaColor = np.hstack([self.colors[color], np.array([1.0])]))

            obs_id = self.client_id.createMultiBody(baseMass = baseMass,
                                                    baseCollisionShapeIndex = cuid,
                                                    baseVisualShapeIndex = vuid, 
                                                    basePosition = cuboid_config[i, :3], 
                                                    baseOrientation = cuboid_config[i, 3:7])
            
            self.obs_ids.append(obs_id)

    def spawn_collision_cylinders(self, cylinder_config, color = None, grasp = False):

        if grasp == True:
            baseMass = 0.001
            color = 'green'
        else:
            baseMass = 0.
            color = 'yellow'

        for i in range(cylinder_config.shape[0]):
            
            cuid = self.client_id.createCollisionShape(p.GEOM_CYLINDER, 
                                                       radius = cylinder_config[i, 7],
                                                       height = cylinder_config[i, 8])                                                   
            
            vuid = self.client_id.createVisualShape(p.GEOM_CYLINDER, 
                                                    radius = cylinder_config[i, 7],
                                                    length = cylinder_config[i, 8],
                                                    rgbaColor = np.hstack([self.colors[color], np.array([1.0])]))

            obs_id = self.client_id.createMultiBody(baseMass = baseMass,
                                                    baseCollisionShapeIndex = cuid, 
                                                    baseVisualShapeIndex = vuid, 
                                                    basePosition = cylinder_config[i, :3], 
                                                    baseOrientation = cylinder_config[i, 3:7])
            
            self.obs_ids.append(obs_id)

    def spawn_collision_spheres(self, sphere_config, color = None, grasp = False):

        if grasp == True:
            baseMass = 0.001
            color = 'red'
        else:
            baseMass = 0.
            color = 'yellow'
        
        for i in range(sphere_config.shape[0]):
            
            cuid = self.client_id.createCollisionShape(p.GEOM_SPHERE, 
                                                       radius = sphere_config[i, 7])                                                   
            
            vuid = self.client_id.createVisualShape(p.GEOM_SPHERE, 
                                                    radius = sphere_config[i, 7],
                                                    rgbaColor = np.hstack([self.colors[color], np.array([1.0])]))

            obs_id = self.client_id.createMultiBody(baseMass = baseMass,
                                                    baseCollisionShapeIndex = cuid, 
                                                    baseVisualShapeIndex = vuid, 
                                                    basePosition = sphere_config[i, :3], 
                                                    baseOrientation = sphere_config[i, 3:7])
            
            self.obs_ids.append(obs_id)
    
    def clear_obstacles(self):

        for id in self.obs_ids:
            self.client_id.removeBody(id)
        self.obs_ids = []
    
    def clip_joints(self, joints):

        return np.clip(joints, self.joint_lower_limits[np.newaxis, :, np.newaxis], self.joint_upper_limits[np.newaxis, :, np.newaxis])
    
    def draw_link_bounding_boxes(self):

        self.link_poses = []
        self.link_bounding_vertices = []
        
        self.link_bounding_objs = []

        for link_index in range(0, 11):     # The 12th link (i.e. 11th index) is the grasp target and is not needed   
                
            if link_index not in [8, 9]:    

                link_name = self.link_index_to_name[link_index+1]

                l, b, h = self.link_dimensions[link_name][0], self.link_dimensions[link_name][1], self.link_dimensions[link_name][2]

                if link_index == 7:
                    frame_pos, _ = self.client_id.getLinkState(self.manipulator, 7)[4:6]
                    _, frame_ori = self.client_id.getLinkState(self.manipulator, 10)[4:6]
                elif link_index != -1:
                    frame_pos, frame_ori = self.client_id.getLinkState(self.manipulator, link_index)[4:6]
                else:
                    frame_pos, frame_ori = self.client_id.getBasePositionAndOrientation(self.manipulator)
                world_transform = self.pose_to_transformation(np.array([*frame_pos, *frame_ori]))

                link_dimensions = self.link_dimensions[link_name].copy()
                if link_index == 10:
                    link_dimensions[1] *= 4

                world_link_center = (world_transform @ np.vstack((np.expand_dims(self.link_centers[link_name], 1), 1)))[:-1, 0]

            vertices = np.array([[-l/2, -b/2, -h/2],
                                [ l/2, -b/2, -h/2],
                                [ l/2,  b/2, -h/2],
                                [-l/2,  b/2, -h/2],
                                [-l/2, -b/2,  h/2],
                                [ l/2, -b/2,  h/2],
                                [ l/2,  b/2,  h/2],
                                [-l/2,  b/2,  h/2]])
            vertices = vertices + np.array([self.link_centers[link_name]])
            vertices = world_transform @ np.vstack((vertices.T, np.ones(8)))
            self.link_bounding_vertices.append(vertices.T[:, :-1])

            self.link_poses.append(np.array([*world_link_center, *frame_ori]))
            
            vuid = self.client_id.createVisualShape(p.GEOM_BOX, 
                                    halfExtents = link_dimensions/2,
                                    rgbaColor = np.hstack([self.colors['red'], np.array([1.0])]))
            
            obj_id = self.client_id.createMultiBody(baseVisualShapeIndex = vuid, 
                                                    basePosition = world_link_center, 
                                                    baseOrientation = frame_ori)
            
            self.link_bounding_objs.append(obj_id)
    
    def clear_bounding_boxes(self):

        for obj_id in self.link_bounding_objs:
            self.client_id.removeBody(obj_id)
    
    def get_joint_positions(self):

        return np.array([self.client_id.getJointState(self.manipulator, i)[0] for i in self.joints])
    
    def get_joint_velocities(self):

        return np.array([self.client_id.getJointState(self.manipulator, i)[1] for i in self.joints])

    def get_tf_mat(self, i, joint_angles):
        
        dh_params = np.array([[0, 0.333, 0, joint_angles[0]],
                    [0, 0, -np.pi / 2, joint_angles[1]],
                    [0, 0.316, np.pi / 2, joint_angles[2]],
                    [0.0825, 0, np.pi / 2, joint_angles[3]],
                    [-0.0825, 0.384, -np.pi / 2, joint_angles[4]],
                    [0, 0, np.pi / 2, joint_angles[5]],
                    [0.088, 0, np.pi / 2, joint_angles[6]],
                    [0, 0.107, 0, 0],
                    [0, 0, 0, -np.pi / 4],
                    [0.0, 0.1034, 0, 0]], dtype=np.float64)
        
        a = dh_params[i][0]
        d = dh_params[i][1]
        alpha = dh_params[i][2]
        theta = dh_params[i][3]
        q = theta

        return np.array([[np.cos(q), -np.sin(q), 0, a],
                        [np.sin(q) * np.cos(alpha), np.cos(q) * np.cos(alpha), -np.sin(alpha), -np.sin(alpha) * d],
                        [np.sin(q) * np.sin(alpha), np.cos(q) * np.sin(alpha), np.cos(alpha), np.cos(alpha) * d],
                        [0, 0, 0, 1]])

    def get_tf_mat_torch(self, i, joint_angles, device="cuda", dtype=torch.float32):
        
        dh_params_0 = torch.stack([
            torch.tensor([0, 0.333, 0, 0], device=device, dtype=dtype),
            torch.tensor([0, 0, -torch.pi / 2, 0], device=device, dtype=dtype),
            torch.tensor([0, 0.316, torch.pi / 2, 0], device=device, dtype=dtype),
            torch.tensor([0.0825, 0, torch.pi / 2, 0], device=device, dtype=dtype),
            torch.tensor([-0.0825, 0.384, -torch.pi / 2, 0], device=device, dtype=dtype),
            torch.tensor([0, 0, torch.pi / 2, 0], device=device, dtype=dtype),
            torch.tensor([0.088, 0, torch.pi / 2, 0], device=device, dtype=dtype),
            torch.tensor([0, 0.107, 0, 0], device=device, dtype=dtype),
            torch.tensor([0, 0, 0, -torch.pi / 4], device=device, dtype=dtype),
            torch.tensor([0.0, 0.1034, 0, 0], device=device, dtype=dtype),
        ])  # shape: (10, 4)

        print("dh_params.shape", dh_params_0.shape)
        print("joint_angles.shape", joint_angles.shape)

        print("joint angles:", joint_angles)

        dh_params = dh_params_0.clone()
        for i in range(7):
            dh_params[i, 3] = joint_angles.squeeze(0)[i]

        a = dh_params[i][0]
        d = dh_params[i][1]
        alpha = dh_params[i][2]
        theta = dh_params[i][3]

        cos_q = torch.cos(theta)
        sin_q = torch.sin(theta)
        cos_alpha = torch.cos(alpha)
        sin_alpha = torch.sin(alpha)

        T = torch.zeros(joint_angles.shape[0], 4, 4, dtype=torch.float64, device=device)
        T[:, 0, 0] = cos_q
        T[:, 0, 1] = -sin_q
        T[:, 1, 0] = sin_q * cos_alpha
        T[:, 1, 1] = cos_q * cos_alpha
        T[:, 1, 2] = -sin_alpha
        T[:, 1, 3] = -sin_alpha * d
        T[:, 2, 0] = sin_q * sin_alpha
        T[:, 2, 1] = cos_q * sin_alpha
        T[:, 2, 2] = cos_alpha
        T[:, 2, 3] = cos_alpha * d
        T[:, 3, 3] = 1.0
        T[:, 0, 3] = a
        
        return T
        
    def draw_frame(self, transform, scale_factor = 0.2):

        unit_axes_world = np.array([[scale_factor, 0, 0], 
                                    [0, scale_factor, 0], 
                                    [0, 0, scale_factor],
                                    [1, 1, 1]])
        axis_points = ((transform @ unit_axes_world)[:3, :]).T
        axis_center = transform[:3, 3]

        l1 = self.client_id.addUserDebugLine(axis_center, axis_points[0], self.colors['red'], lineWidth = 4)
        l2 = self.client_id.addUserDebugLine(axis_center, axis_points[1], self.colors['green'], lineWidth = 4)
        l3 = self.client_id.addUserDebugLine(axis_center, axis_points[2], self.colors['blue'], lineWidth = 4)

        frame_id = [l1, l2, l3]

        return frame_id[:]
    
    def remove_frame(self, frame_id):

        for id in frame_id:
            self.client_id.removeUserDebugItem(id)
        
    def inverse_of_transform(self, matrix):

        # Extract the rotation part and translation part of the matrix
        rotation_part = matrix[:3, :3]
        translation_part = matrix[:3, 3]
        
        # Calculate the inverse of the rotation part
        inverse_rotation = np.linalg.inv(rotation_part)
        
        # Calculate the new translation by applying the inverse rotation
        inverse_translation = -inverse_rotation.dot(translation_part)
        
        # Create the inverse transformation matrix
        inverse_matrix = np.zeros_like(matrix)
        inverse_matrix[:3, :3] = inverse_rotation
        inverse_matrix[:3, 3] = inverse_translation
        inverse_matrix[3, 3] = 1.0
        
        return inverse_matrix.copy()

    def forward_kinematics(self, joint_angles):
        T_EE = np.identity(4)
        for i in range(7 + 3):
            T_EE = T_EE @ self.get_tf_mat(i, joint_angles)
        
        T_base = np.eye(4)
        base_pos , ori =  self.client_id.getBasePositionAndOrientation(self.manipulator)
        T_base[:3,3] = base_pos
        T_EE = T_base @ T_EE
        return T_EE
    
    
    
    def get_jacobian(self, joint_angles):

        T_EE = self.get_ee_tf_mat(joint_angles)

        J = np.zeros((6, 10))
        T = np.identity(4)
        for i in range(7 + 3):
            T = T @ self.get_tf_mat(i, joint_angles)

            p = T_EE[:3, 3] - T[:3, 3]
            z = T[:3, 2]

            J[:3, i] = np.cross(z, p)
            J[3:, i] = z

        return J[:, :7]
    
    def inverse_kinematics(self, point, euler_orientation = None):

        if type(euler_orientation) == type(None):
            point = self.client_id.calculateInverseKinematics(self.manipulator, self.end_effector, point)
        else:
            if len(euler_orientation) == 3:
                quat = self.client_id.getQuaternionFromEuler(euler_orientation)
            else: 
                quat = euler_orientation
            point = self.client_id.calculateInverseKinematics(self.manipulator, self.end_effector, point, quat)

        return point
    
    def get_end_effector_pose(self):

        pos, ori = self.client_id.getLinkState(self.manipulator, 11, computeForwardKinematics = 1)[:2]
        pose = np.array([*pos, *ori])

        return pose
    
    def get_end_effector_transformation(self):

        pose = self.get_end_effector_pose()        
        transform = self.pose_to_transformation(pose)

        return transform

    def pose_to_transformation(self, pose):

        pos = pose[:3]
        quat = pose[3:]

        rotation_matrix = self.quaternion_to_rotation_matrix(quat)

        transform = np.zeros((4, 4))
        transform[:3, :3] = rotation_matrix.copy()
        transform[:3, 3] = pos.copy()
        transform[3, 3] = 1

        return transform

    def euler_to_rotation_matrix(yaw, pitch, roll):
        
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                    [np.sin(yaw), np.cos(yaw), 0],
                    [0, 0, 1]])

        Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)],
                    [0, 1, 0],
                    [-np.sin(pitch), 0, np.cos(pitch)]])

        Rx = np.array([[1, 0, 0],
                    [0, np.cos(roll), -np.sin(roll)],
                    [0, np.sin(roll), np.cos(roll)]])

        R = Rz @ (Ry @ Rx)
        
        return R
    
    def quaternion_to_rotation_matrix(self, quat):
        """
        Convert a quaternion to a rotation matrix.
        
        :param q: Quaternion [w, x, y, z]
        :return: 3x3 rotation matrix
        """
        # w, x, y, z = quat
        # rotation_matrix = np.array([[1 - 2*y**2 - 2*z**2,  2*x*y - 2*z*w,        2*x*z + 2*y*w],
        #                             [2*x*y + 2*z*w,        1 - 2*x**2 - 2*z**2,  2*y*z - 2*x*w],
        #                             [2*x*z - 2*y*w,        2*y*z + 2*x*w,        1 - 2*x**2 - 2*y**2]])
        
        mat = np.array(self.client_id.getMatrixFromQuaternion(quat))
        rotation_matrix = np.reshape(mat, (3, 3))

        return rotation_matrix
        
    def rotation_matrix_to_quaternion(self, R):
        
        trace = np.trace(R)

        if trace > 0:
            S = np.sqrt(trace + 1.0) * 2
            qw = 0.25 * S
            qx = (R[2, 1] - R[1, 2]) / S
            qy = (R[0, 2] - R[2, 0]) / S
            qz = (R[1, 0] - R[0, 1]) / S
        elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
            S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            qw = (R[2, 1] - R[1, 2]) / S
            qx = 0.25 * S
            qy = (R[0, 1] + R[1, 0]) / S
            qz = (R[0, 2] + R[2, 0]) / S
        elif R[1, 1] > R[2, 2]:
            S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            qw = (R[0, 2] - R[2, 0]) / S
            qx = (R[0, 1] + R[1, 0]) / S
            qy = 0.25 * S
            qz = (R[1, 2] + R[2, 1]) / S
        else:
            S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            qw = (R[1, 0] - R[0, 1]) / S
            qx = (R[0, 2] + R[2, 0]) / S
            qy = (R[1, 2] + R[2, 1]) / S
            qz = 0.25 * S

        return np.array([qx, qy, qz, qw])
    
    def transformation_to_pose(self, T):

        pose = np.zeros((7,))
        pose[:3] = T[:3, 3]
        pose[3:] = self.rotation_matrix_to_quaternion(T[:3, :3])

        return pose.copy()
    

    
    def move_joints(self, target_joint_pos, speed = 0.01, timeout = 3):

        t0 = time.time()
        all_joints = []

        iters = 0

        # while (time.time() - t0) < timeout:
        while iters < 500:
          
            current_joint_pos = self.get_joint_positions()
            error = target_joint_pos - current_joint_pos

            if all(np.abs(error) < 1e-2):
                for _ in range(10):
                    # print("Reached")
                    self.client_id.stepSimulation()     # Give time to stop
                #     if self.benchmarking:
                #         self.check_collisions()
                #         if self.num_collisions > 0:
                #             break
                # if self.benchmarking:
                #     if self.num_collisions > 0:
                #             break
                return True, all_joints
            
            norm = np.linalg.norm(error)
            vel = error / norm if norm > 0 else 0
            next_joint_pos = current_joint_pos + vel * speed
            all_joints.append(next_joint_pos)

            self.client_id.setJointMotorControlArray(           # Move with constant velocity
                bodyIndex = self.manipulator,
                jointIndices = self.joints,
                controlMode = p.POSITION_CONTROL,
                targetPositions = next_joint_pos,
                positionGains = 0.01*np.ones(len(self.joints)),
            )

            self.client_id.stepSimulation()
            iters += 1
            # if self.benchmarking: 
            #     self.check_collisions()
            #     if self.num_collisions > 0:
            #         break

        print(f"Warning: move_joints exceeded {timeout} second timeout. Skipping.")

        return False, all_joints
    
    def go_home(self):

        for i, joint_ind in enumerate(self.joints):
            self.client_id.resetJointState(self.manipulator, joint_ind, 0)

    def check_collisions(self):

        # There are 12 links.

        # Collision Info format:
        # ((0, 0, 7, 6, -1, (0.6231421349501027, -0.20546030368880996, 0.4579269918307523), 
        #   (0.6231421349501027, -0.20546030368881, 0.45900286827236414), (-4.511815760890017e-15, 2.2559078804450087e-14, -1.0), 
        #   0.0010758764416118338, 5678.289055003103, 185.98474464217657, (0.0, 1.0, 2.2559078804450087e-14), 1407.3361669376961, 
        #   (1.0, 1.0178240730107782e-28, -4.511815760890017e-15)),)

        self.num_timesteps += 1

        for obs_id in range(len(self.obs_ids)):

            info = self.client_id.getContactPoints(self.manipulator, self.obs_ids[obs_id]) #, link_index)
            if len(info) > 0:
                self.num_collisions += 1
                break
    
    def spawn_points(self, trajectory, color = 'black'):
        """
        Expected trajectory shape is (7, num_waypoints)
        """

        points = np.zeros((trajectory.shape[1] - 2, 3))
        for i in range(1, trajectory.shape[1] - 1):
            points[i-1] = self.forward_kinematics(trajectory[:, i])[:3, 3]
        colors = np.repeat([self.colors[color]], trajectory.shape[1] - 2, axis = 0)

        self.points_id = self.client_id.addUserDebugPoints(points, colors, 15)
        self.points_list.append(self.points_id)

    def remove_all_points(self):

        for id in self.points_list:
            self.client_id.removeUserDebugItem(id)
        self.points_list = []

    
    def draw_coordinate_system(self, position: np.array, rotation_matrix: np.array = np.eye(3), length: float = 0.1, width: float = 2.0, life_time: float = 0):
        """Draws a coordinate system at a given position using the specified orientation.
        
        Args:
            position (np.array): The 3D position of the coordinate system.
            orientation (np.array): The quaternion representing the orientation of the coordinate system.
            length (float): The length of the lines. Defaults to 0.1.
            width (float): The width of the lines. Defaults to 2.0.
            life_time (float): How long the coordinate system remains before despawning.
        """
        # Convert quaternion to rotation matrix
        # rotation_matrix = p.getMatrixFromQuaternion(orientation)
        # rotation_matrix = np.array(rotation_matrix).reshape(3, 3)

        # Define directions based on rotation
        x_direction = rotation_matrix[:, 0]
        y_direction = rotation_matrix[:, 1]
        z_direction = rotation_matrix[:, 2]

        # Draw X axis (red)
        self.client_id.addUserDebugLine(position,
                        position + length * x_direction,
                        lineColorRGB=[1, 0, 0],
                        lineWidth=width,
                        lifeTime=life_time)

        # Draw Y axis (green)
        self.client_id.addUserDebugLine(position,
                        position + length * y_direction,
                        lineColorRGB=[0, 1, 0],
                        lineWidth=width,
                        lifeTime=life_time)

        # Draw Z axis (blue)
        self.client_id.addUserDebugLine(position,
                        position + length * z_direction,
                        lineColorRGB=[0, 0, 1],
                        lineWidth=width,
                        lifeTime=life_time)
        

    def get_sample_fn(env, **kwargs):
        lower_limits = env.joint_lower_limits
        upper_limits = env.joint_upper_limits
        generator = pp.interfaces.planner_interface.joint_motion_planning.interval_generator(lower_limits, upper_limits, **kwargs)
        def fn():
            return tuple(next(generator))
        return fn

    def get_collision_fn(self,body, joints,env, obstacles=[],
                        attachments=[], self_collisions=True,
                        disabled_collisions={},
                        extra_disabled_collisions={},
                        body_name_from_id=None, **kwargs):
        from pybullet_planning.interfaces.env_manager.pose_transformation import all_between
        from pybullet_planning.interfaces.robots.joint import set_joint_positions, get_custom_limits
        from pybullet_planning.interfaces.robots.link import get_self_link_pairs, get_moving_links
        from pybullet_planning.interfaces.debug_utils.debug_utils import draw_collision_diagnosis
        moving_links = frozenset(get_moving_links(body, joints))
        attached_bodies = [attachment.child for attachment in attachments]
        moving_bodies = [(body, moving_links)] + attached_bodies
        # * main body self-collision link pairs
        self_check_link_pairs = get_self_link_pairs(body, joints, disabled_collisions) if self_collisions else []
        # * main body link - attachment body pairs
        attach_check_pairs = []
        for attached in attachments:
            if attached.parent != body:
                continue
            # prune the main body link adjacent to the attachment and the ones in ignored collisions
            # TODO: prune the link that's adjacent to the attach link as well?
            # i.e. object attached to ee_tool_link, and ee geometry is attached to ee_base_link
            # TODO add attached object's link might not be BASE_LINK (i.e. actuated tool)
            # get_all_links
            at_check_links = []
            for ml in moving_links:
                if ml != attached.parent_link and \
                    ((body, ml), (attached.child, pp.interfaces.robots.BASE_LINK)) not in extra_disabled_collisions and \
                    ((attached.child, pp.interfaces.robots.BASE_LINK), (body, ml)) not in extra_disabled_collisions:
                    at_check_links.append(ml)
            attach_check_pairs.append((at_check_links, attached.child))
        # * body pairs
        check_body_pairs = list(pp.interfaces.robots.product(moving_bodies, obstacles))  # + list(combinations(moving_bodies, 2))
        check_body_link_pairs = []
        for body1, body2 in check_body_pairs:
            body1, links1 = pp.interfaces.robots.expand_links(body1)
            body2, links2 = pp.interfaces.robots.expand_links(body2)
            if body1 == body2:
                continue
            bb_link_pairs = pp.interfaces.robots.product(links1, links2)
            for bb_links in bb_link_pairs:
                bbll_pair = ((body1, bb_links[0]), (body2, bb_links[1]))
                if bbll_pair not in extra_disabled_collisions and bbll_pair[::-1] not in extra_disabled_collisions:
                    check_body_link_pairs.append(bbll_pair)
        # * joint limits
        lower_limits = env.joint_lower_limits
        upper_limits = env.joint_upper_limits

        # TODO: maybe prune the link adjacent to the robot
        def collision_fn(q, diagnosis=False):
            # * joint limit check
            if not all_between(lower_limits, q, upper_limits):
                return True
            # * set body & attachment positions
            set_joint_positions(body, joints, q)
            for attachment in attachments:
                attachment.assign()
            # * self-collision link check
            for link1, link2 in self_check_link_pairs:
                if pp.interfaces.robots.pairwise_link_collision(body, link1, body, link2):
                    if diagnosis:
                        # warnings.warn('moving body link - moving body link collision!', UserWarning)
                        cr = pp.interfaces.robots.pairwise_link_collision_info(body, link1, body, link2)
                        draw_collision_diagnosis(cr, body_name_from_id=body_name_from_id, **kwargs)
                    return True
            # * self link - attachment check
            for body_check_links, attached_body in attach_check_pairs:
                if pp.interfaces.robots.any_link_pair_collision(body, body_check_links, attached_body, **kwargs):
                    if diagnosis:
                        # warnings.warn('moving body link - attachement collision!', UserWarning)
                        cr = pp.interfaces.robots.any_link_pair_collision_info(body, body_check_links, attached_body, **kwargs)
                        draw_collision_diagnosis(cr, body_name_from_id=body_name_from_id, **kwargs)
                    return True
            # * body - body check
            for (body1, link1), (body2, link2) in check_body_link_pairs:
                if pp.interfaces.robots.pairwise_link_collision(body1, link1, body2, link2, **kwargs):
                    if diagnosis:
                        # warnings.warn('moving body - body collision!', UserWarning)
                        cr = pp.interfaces.robots.pairwise_link_collision_info(body1, link1, body2, link2)
                        draw_collision_diagnosis(cr, body_name_from_id=body_name_from_id, **kwargs)
                    return True
            return False
        return collision_fn


    def motion_interp(self, q0, q1):
        ext_fn = pp.interfaces.planner_interface.joint_motion_planning.get_extend_fn(self.manipulator,self.joints)
        traj_gen = ext_fn(q0[:7], q1[:7])

        traj = []
        for joints in traj_gen:
            traj.append(joints)
        traj = np.array(traj)
        
        return traj


    def execute_trajectory(self, trajectory):
            
        for i, joint_ind in enumerate(self.joints):
            self.client_id.resetJointState(self.manipulator, joint_ind, trajectory[i, 0])
        

        # self.client_id.setJointMotorControlArray(           # Stabilize Robot
        #         bodyIndex = self.manipulator,
        #         jointIndices = self.joints,
        #         controlMode = p.POSITION_CONTROL,
        #         targetPositions = trajectory[:, 0],
        #         positionGains = np.zeros((len(self.joints))),
        #     )
        
        _ = input("Press Enter to Execute trajectory")

        for i in range(1, trajectory.shape[-1]):

            time.sleep(0.4)

            target_joints = trajectory[:, i]


            if any(target_joints <= self.joint_lower_limits) or any(target_joints >= self.joint_upper_limits):

                print("Joint Limits Exceeded")

            col_fn = self.get_collision_fn(self.manipulator,self.joints,self,obstacles=self.obs_ids)
            if(col_fn(target_joints)):
                print("collision")
            
            # Ideally we should be using move_joints function here, but for now we can just reset the joint config to our target pose for simplicity....
            
            for i, joint_ind in enumerate(self.joints):
                self.client_id.resetJointState(self.manipulator, joint_ind, target_joints[i])