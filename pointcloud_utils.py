# pointcloud_utils.py
# Convert RGB + depth into a downsampled pointcloud and save as JSON or PLY

import numpy as np
import json

def rgb_depth_to_pointcloud_json(rgb, depth, out_json_path, downsample=6, max_points=200000):
    # rgb: HxWx3 (RGB uint8), depth: HxW float32 normalized 0..1
    H, W = depth.shape
    fx = fy = max(H, W)  # rough focal length approximation
    cx = W / 2.0
    cy = H / 2.0

    points = []
    count = 0
    for y in range(0, H, downsample):
        for x in range(0, W, downsample):
            z = depth[y, x]
            if z <= 0:
                continue
            X = (x - cx) * z / fx
            Y = (y - cy) * z / fy
            R, G, B = [int(c) for c in rgb[y, x]]
            points.append({'x': float(X), 'y': float(-Y), 'z': float(-z), 'r': R, 'g': G, 'b': B})
            count += 1
            if count >= max_points:
                break
        if count >= max_points:
            break

    with open(out_json_path, 'w') as f:
        json.dump({'points': points}, f)

    # Optionally return number of points
    return count