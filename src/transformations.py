from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion
import numpy as np

nusc = NuScenes(version='v1.0-mini', dataroot='../data/v1.0-mini/', verbose=True)

# LiDAR rigid body transformation (LiDAR c.s. -> ego c.s.)
lidar = nusc.calibrated_sensor[5]

lidar_T = np.array(lidar["translation"]).reshape(3, 1)
lidar_R = Quaternion(lidar["rotation"]).rotation_matrix 

lidar_rigid_body = np.concatenate((lidar_R, lidar_T), axis=1)
lidar_rigid_body = np.append(lidar_rigid_body, [[0, 0, 0, 1]], axis=0)

LIDAR_RIGID_BODY = lidar_rigid_body 

# front camera inverse rigid body transformation (ego c.s. -> camera c.s.)
camera = nusc.calibrated_sensor[6]

camera_T = np.array(camera["translation"]).reshape(3, 1)
camera_R = Quaternion(camera["rotation"]).rotation_matrix 

camera_rigid_body = np.concatenate((camera_R, camera_T), axis=1)
camera_rigid_body = np.append(camera_rigid_body, [[0, 0, 0, 1]], axis=0)
camera_rigid_body_inv = np.linalg.inv(camera_rigid_body)

CAMERA_RIGID_BODY_INV = camera_rigid_body 

# front camera calibration matrix  (camera c.s. -> sensor/pixel c.s.)
CAMERA_K = camera["camera_intrinsic"]

# combine all transformations into one
P = CAMERA_K @ CAMERA_RIGID_BODY_INV @ LIDAR_RIGID_BODY