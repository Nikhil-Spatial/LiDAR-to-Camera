from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion
from PIL import Image

import numpy as np

nusc = NuScenes(version='v1.0-mini', dataroot='../data/v1.0-mini/', verbose=True)
my_scene = nusc.scene[0]

first_sample_token = my_scene["first_sample_token"]
my_sample = nusc.get('sample', first_sample_token)

# lidar info
lidar_token = my_sample["data"]["LIDAR_TOP"]
lidar = nusc.calibrated_sensor[5]

lidar_T = np.array(lidar["translation"]).reshape(3, 1)
lidar_R = Quaternion(lidar["rotation"]).rotation_matrix 

lidar_rigid_body = np.concatenate((lidar_R, lidar_T), axis=1)
lidar_rigid_body = np.append(lidar_rigid_body, [[0, 0, 0, 1]], axis=0)

lidar_path = nusc.get_sample_data_path(lidar_token) # path to lidar file

# camera info
camera_token = my_sample["data"]["CAM_FRONT"]
camera = nusc.calibrated_sensor[6]
camera_R = Quaternion(camera["rotation"]).rotation_matrix 
camera_T = np.array(camera["translation"]).reshape(3, 1)
camera_K = np.array(camera["camera_intrinsic"])

camera_rigid_body = np.concatenate((camera_R, camera_T), axis=1)
camera_rigid_body = np.append(camera_rigid_body, [[0, 0, 0, 1]], axis=0)
camera_rigid_body = np.linalg.inv(camera_rigid_body)

cam_path = nusc.get_sample_data_path(camera_token)
cam_img = np.array(Image.open(cam_path))
H, W = cam_img.shape[:2]

# transformations: lidar -> ego -> camera -> image
pc = LidarPointCloud.from_file(lidar_path)
pts_lidar_cs = pc.points
pts_lidar_cs[3] = 1.0

pts_ego_cs = lidar_rigid_body @ pts_lidar_cs
pts_cam_cs = np.delete(camera_rigid_body @ pts_ego_cs, 3, axis=0)

# apply a mask to remove all points behind the camera
# depth = pts_cam_cs[2]
# front_mask = depth > 1.0

# pts_cam_cs = pts_cam_cs[:, front_mask]
# depth = depth[front_mask]

pts_sensor_cs = camera_K @ pts_cam_cs

pts_sensor_cs = pts_sensor_cs[:, pts_sensor_cs[2] > 1.0]

print(pts_sensor_cs.shape)
# apply a mask to remove all points outside of the image frame
x = pts_sensor_cs[0] / pts_sensor_cs[2]
y = pts_sensor_cs[1] / pts_sensor_cs[2]
depth = pts_sensor_cs[2]

inside_mask = (x >= 0) & (x < W) & (y >= 0) & (y < H)

x, y, depth = x[inside_mask], y[inside_mask], depth[inside_mask]

# plot points from LiDAR over camera's image
import matplotlib.pyplot as plt
from PIL import Image

fig, ax = plt.subplots(1, 1, figsize=(16, 9))
ax.imshow(cam_img, aspect="auto")
ax.scatter(x, y, c=depth, s=2, cmap='jet_r')   # red = near, blue = far
ax.axis('off')
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
print(ax.get_xlim(), ax.get_ylim(), fig.get_size_inches())
fig.savefig("../output/sample", bbox_inches="tight", pad_inches=0, dpi=150)