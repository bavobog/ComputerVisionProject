import numpy as np
import open3d as o3d

data = np.loadtxt("ground_detection.txt")

# Original point cloud
original = o3d.geometry.PointCloud()
original.points = o3d.utility.Vector3dVector(data[:, :3])
original.paint_uniform_color([0.5, 0.5, 0.5])

# Point cloud with ground classification
classified = o3d.geometry.PointCloud()
classified.points = o3d.utility.Vector3dVector(data[:, :3])

colors = np.full((len(data), 3), 0.5)

colors[data[:, 3] == 1] = [0, 1, 0]
colors[data[:, 4] == 1] = [1, 0, 0]

classified.colors = o3d.utility.Vector3dVector(colors)

# Move the classified point cloud to the side
width = np.max(data[:, 1]) - np.min(data[:, 1])
classified.translate([0, -(width + 5), 0])

# Visualize both point clouds
o3d.visualization.draw_geometries(
    [original, classified],
    window_name="Original vs Ground Detection",
    width=1600,
    height=900
)