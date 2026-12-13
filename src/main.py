from nuscenes.nuscenes import NuScenes
from sequence import lidar_to_camera

def main():
    nusc = NuScenes(version='v1.0-mini', dataroot='../data/v1.0-mini/', verbose=True)
    my_scene = nusc.scene[0]

    first_sample_token = my_scene["first_sample_token"]
    my_sample = nusc.get('sample', first_sample_token)

    count = 0
    while my_sample["next"] != "":
        lidar_token = my_sample["data"]["LIDAR_TOP"]
        camera_token = my_sample["data"]["CAM_FRONT"]

        lidar_path = nusc.get_sample_data_path(lidar_token)

        lidar_to_camera(nusc, camera_token, lidar_path, f"sample_{count}")

        my_sample = nusc.get("sample", my_sample["next"])
        count += 1

if __name__ == "__main__":
    main()