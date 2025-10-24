# depth_estimation.py
# Uses MiDaS (DPT_Hybrid) from intel-isl via torch.hub for monocular depth estimation

import torch
import cv2
import numpy as np

class MiDaSDepth:
    def __init__(self, device="cpu"):
        self.device = device
        self.model = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid")
        self.model.to(device)
        self.model.eval()

        # Load transforms
        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        self.transform = midas_transforms.dpt_transform

    def predict(self, frame):
        if frame is None or not isinstance(frame, np.ndarray):
            raise ValueError("Invalid frame input")

        # Convert frame to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Preprocess input
        input_tensor = self.transform(frame).to(self.device)
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)

        # Predict
        with torch.no_grad():
            prediction = self.model(input_tensor)

            # 🔥 FIX: reshape if the output is flat or 1D
            if prediction.ndim == 2:
                # Expand to [N, C, H, W] form
                prediction = prediction.unsqueeze(0).unsqueeze(0)
            elif prediction.ndim == 3:
                prediction = prediction.unsqueeze(1)

            # Interpolate to match frame resolution
            prediction = torch.nn.functional.interpolate(
                prediction,
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False
            )

            # Convert to numpy
            depth_map = prediction.squeeze().cpu().numpy()

        return depth_map

