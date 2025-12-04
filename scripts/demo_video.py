"""
Demo script for tracking on video
"""

import argparse
import cv2
import torch
from prdimp.models.model_factory import build_model
from prdimp.tracking.tracker import PrDiMPTracker
from prdimp.utils.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description='Demo PrDiMP50 on video')
    parser.add_argument('--video', type=str, required=True, help='Path to video file')
    parser.add_argument('--weights', type=str, required=True, help='Path to model weights')
    parser.add_argument('--output', type=str, default='output.avi', help='Output video path')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    args = parser.parse_args()
    
    # Load model
    model = build_model()
    checkpoint = load_checkpoint(args.weights)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create tracker
    tracker = PrDiMPTracker(model, device=args.device)
    
    # Open video
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {args.video}")
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
    
    # Initialize with first frame
    ret, frame = cap.read()
    if not ret:
        raise ValueError("Could not read first frame")
    
    # Get initial bbox (you can modify this to use a bounding box selector)
    # For demo, using center region
    bbox = [width // 4, height // 4, width // 2, height // 2]
    
    tracker.initialize(frame, bbox)
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count == 0:
            # Draw initial bbox
            x, y, w, h = bbox
            cv2.rectangle(frame, (int(x), int(y)), (int(x+w), int(y+h)), (0, 255, 0), 2)
        else:
            # Track
            bbox, confidence = tracker.track(frame)
            
            # Draw bbox
            x, y, w, h = bbox
            cv2.rectangle(frame, (int(x), int(y)), (int(x+w), int(y+h)), (0, 255, 0), 2)
            cv2.putText(frame, f'Conf: {confidence:.2f}', (int(x), int(y-10)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        out.write(frame)
        frame_count += 1
    
    cap.release()
    out.release()
    print(f"Output saved to {args.output}")


if __name__ == '__main__':
    main()

