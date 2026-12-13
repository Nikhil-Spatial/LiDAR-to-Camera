from nuscenes.utils.data_classes import LidarPointCloud
import matplotlib.pyplot as plt
from transformations import LIDAR_RIGID_BODY, CAMERA_RIGID_BODY_INV, CAMERA_K
from PIL import Image
import numpy as np

def img_dims(nusc, camera_token):
    cam_path = nusc.get_sample_data_path(camera_token)
    cam_img = np.array(Image.open(cam_path))
    H, W = cam_img.shape[:2]
    
    return H, W, cam_img

def save_img(x, y, depth, cam_img, H, W, save_img_name):
    fig, ax = plt.subplots(1, 1, figsize=(16, 9))
    ax.imshow(cam_img, aspect="auto")
    ax.scatter(x, y, c=depth, s=2, cmap='jet_r')   # red = near, blue = far
    ax.axis('off')
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    print(ax.get_xlim(), ax.get_ylim(), fig.get_size_inches())
    fig.savefig(f"../output/{save_img_name}", bbox_inches="tight", pad_inches=0, dpi=150)

def lidar_to_camera(nusc, camera_token, lidar_path, save_img_name):
    H, W, cam_img = img_dims(nusc, camera_token)

    pc = LidarPointCloud.from_file(lidar_path)
    pts_lidar_cs = pc.points
    pts_lidar_cs[3] = 1.0

    pts_sensor_cs = CAMERA_K @ CAMERA_RIGID_BODY_INV @ LIDAR_RIGID_BODY @ pts_lidar_cs

    # apply mask to remove points that are behind the camera
    pts_sensor_cs = pts_sensor_cs[:, pts_sensor_cs[2] > 1.0]

    depth = pts_sensor_cs[2]
    x = pts_sensor_cs[0] / depth
    y = pts_sensor_cs[1] / depth

    # apply mask to remove points that are out of the image frame
    inside_mask = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    x, y, depth = x[inside_mask], y[inside_mask], depth[inside_mask]

    save_img(x, y, depth, cam_img, H, W, save_img_name)

