In this project, I applied what I learned about camera models for 3D computer vision to the NuScenes autonomous driving dataset. I used a LiDAR sensor's output to model
the 3D world and projected the LiDAR's points to the front camera's output. I did this by using a rigid body transformation to go from the LiDAR sensor's coordinate system
(c.s.) to the ego vehicle's c.s., applying another rigid body transformation to go from the ego vehicle's c.s. to the front camera's c.s., and then a final transformation using a
calibration matrix to go from the front camera's c.s. to the image/pixel c.s. The result of this project is below. Very interesting!

![LiDAR points projected onto the front camera](assets/lidar_to_cam.mp4)
