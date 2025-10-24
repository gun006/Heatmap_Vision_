
# app.py
# Main script: capture webcam frames, estimate depth, generate point cloud JSON for scene.html

import cv2
import time
import os
import argparse
import numpy as np
from depth_estimation import MiDaSDepth
from pointcloud_utils import rgb_depth_to_pointcloud_json

OUTPUT_DIR = "assets"
OUTPUT_JSON = os.path.join(OUTPUT_DIR, "pointcloud.json")

def main(device="cpu", downsample=6, max_frames=0):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Make sure camera is available.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera resolution: {width}x{height}")

    depth_model = MiDaSDepth(device=device)

    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("No frame captured — exiting.")
                break

            # Optional: resize for speed
            in_frame = cv2.resize(frame, (640, 480))

            depth = depth_model.predict(in_frame)
            # depth: HxW float32 (normalized but relative)

            # Convert to point cloud JSON (samples every `downsample` pixels)
            rgb = cv2.cvtColor(in_frame, cv2.COLOR_BGR2RGB)
            rgb_depth_to_pointcloud_json(rgb, depth, OUTPUT_JSON, downsample=downsample)

            # Show preview (small) — depth colormap and live feed
            depth_vis = (255 * (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)).astype('uint8')
            depth_col = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)
            combo = np.hstack([cv2.resize(in_frame, (320,240)), cv2.resize(depth_col, (320,240))])
            cv2.imshow('HoloVision - Live (left: RGB, right: Depth)', combo)

            frame_count += 1
            if max_frames and frame_count >= max_frames:
                break

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            # tiny sleep so CPU/GPU can breathe
            time.sleep(0.02)

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--downsample', type=int, default=6, help='pixel skip for pointcloud generation (higher => fewer points)')
    parser.add_argument('--max_frames', type=int, default=0, help='optional: max frames to run (0 = infinite)')
    args = parser.parse_args()
    main(device=args.device, downsample=args.downsample, max_frames=args.max_frames)



