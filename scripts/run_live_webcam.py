#!/usr/bin/env python3
"""
Live Laptop Webcam Test for ISDC 2027 Perception Subsystem.
Runs the complete advisory pipeline in real-time on your laptop camera:
1. Real-time capture from webcam (Index 0).
2. Weak-camera quality assessment & red-soil/contrast enhancement.
3. Stage 1 Search Anomaly & Geometry detection.
4. Stage 2 Candidate identification (Orange cones, tools, cubes) & GPS offset estimation.
5. Pilot Advisory HUD with altitude telemetry box & candidate thumbnail chips.
6. Interactive controls:
   - 'q' or ESC: Quit & export post-flight evidence report.
   - 'w' / 's': Increase / Decrease simulated drone altitude (Test the 22 ft warning & 25 ft ceiling!).
   - 'c' / 'r': Confirm / Reject top candidate chip (Pilot human-in-the-loop).
"""

import os
import sys
import time
import argparse
import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdc_core.perception.runtime.interfaces import FrameMetadata
from isdc_competition.pipeline import AdvisoryPerceptionPipeline
from isdc_core.perception.baselines.anomaly import AnomalyCueDetector

def run_live_webcam(camera_index: int = 0, initial_alt_ft: float = 15.0):
    print("=" * 65)
    print("      ISDC 2027 PERCEPTION SUBSYSTEM - LIVE WEBCAM TEST         ")
    print("=" * 65)
    print(f"[*] Opening camera device index {camera_index} ...")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[FAIL] Could not open camera at index {camera_index}.")
        print("Tip: If you have multiple cameras, try: python scripts/run_live_webcam.py --cam 1")
        sys.exit(1)

    # Set camera resolution to 640x480 for fast responsive real-time HUD
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Initialize perception pipeline
    detector = AnomalyCueDetector(min_area=40, min_contrast_delta=18.0)
    pipeline = AdvisoryPerceptionPipeline(
        detector=detector,
        altitude_ceiling_ft=25.0,
        min_blur_score=15.0, # Lenient for standard laptop webcams
        enable_clahe=True,
        evidence_dir="results/live_webcam_evidence"
    )

    current_altitude_ft = initial_alt_ft
    frame_id = 0
    fps_history = []

    print("\n[OK] Camera feed active!")
    print("\n--- INTERACTIVE PILOT CONTROLS ---")
    print("  'w' / 's' : Increase / Decrease simulated altitude (+/- 1 ft)")
    print("              (Watch the altitude box turn Amber at 22 ft and RED at 25 ft!)")
    print("  'c'       : Confirm top candidate (Pilot Confirmation)")
    print("  'r'       : Reject top candidate (Filter false alarm)")
    print("  'q' / ESC : Quit and save post-flight evidence report\n")

    window_name = "ISDC 2027 - Pilot Advisory HUD (Live Test)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    try:
        while True:
            t_start = time.perf_counter()
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[WARN] Blank frame received from camera.")
                time.sleep(0.05)
                continue

            frame_id += 1

            # Construct telemetry metadata
            meta = FrameMetadata(
                frame_id=frame_id,
                timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                agl_altitude_ft=current_altitude_ft,
                gps_lat=12.8901000,
                gps_lon=77.5623000,
                source_type="laptop_webcam_live"
            )

            # Run through end-to-end perception pipeline
            hud_frame, candidates, diag = pipeline.process_frame(frame, meta)

            # Show on screen
            cv2.imshow(window_name, hud_frame)

            # Measure loop FPS
            elapsed = time.perf_counter() - t_start
            loop_fps = 1.0 / max(0.001, elapsed)
            fps_history.append(loop_fps)
            if len(fps_history) > 30:
                fps_history.pop(0)

            # Key controls
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'): # ESC or 'q'
                print("\n[*] Exiting live webcam session...")
                break
            elif key == ord('w'):
                current_altitude_ft = min(30.0, current_altitude_ft + 1.0)
                print(f"[*] Altitude increased to: {current_altitude_ft:.1f} ft AGL")
            elif key == ord('s'):
                current_altitude_ft = max(5.0, current_altitude_ft - 1.0)
                print(f"[*] Altitude decreased to: {current_altitude_ft:.1f} ft AGL")
            elif key == ord('c'):
                if candidates:
                    candidates[0].anomaly_cues["operator_status"] = "PILOT_CONFIRMED"
                    print(f"[*] Pilot CONFIRMED candidate #1: {candidates[0].class_label}")
            elif key == ord('r'):
                if candidates:
                    candidates[0].anomaly_cues["operator_status"] = "PILOT_REJECTED"
                    print(f"[*] Pilot REJECTED candidate #1: {candidates[0].class_label}")

    finally:
        cap.release()
        cv2.destroyAllWindows()

        # Export post-flight report
        export_file = "results/live_webcam_evidence/live_session_report.json"
        pipeline.export_post_flight_report(export_file)
        avg_fps = np.mean(fps_history) if fps_history else 0.0
        print(f"\n[OK] Live session finished. Average FPS: {avg_fps:.1f}")
        print(f"[OK] Post-flight evidence report saved to: {export_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ISDC 2027 perception pipeline on live webcam.")
    parser.add_argument("--cam", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument("--alt", type=float, default=15.0, help="Initial simulated altitude in ft (default: 15.0)")
    args = parser.parse_args()

    run_live_webcam(camera_index=args.cam, initial_alt_ft=args.alt)
