"""
End-to-End Perception and Advisory Pipeline for ISDC 2027.
Orchestrates:
1. Frame ingestion with timestamp & metadata tracking.
2. Weak-camera quality assessment (blur score rejection & CLAHE contrast boost).
3. Search-stage detection (Anomaly cues + Neural detector).
4. Candidate ranking & thumbnail chip extraction.
5. Pilot HUD overlay rendering (prominent 25 ft altitude ceiling monitor).
6. Evidence recording for 15-minute post-flight jury report.
"""

from typing import List, Dict, Any, Optional, Tuple
import os
import json
import time
import cv2
import numpy as np

from isdc_core.perception.runtime.interfaces import BaseDetector, Candidate, FrameMetadata
from isdc_core.perception.runtime.quality import (
    compute_blur_score,
    compute_calibrated_blur_score,
    remove_analog_transmission_noise,
    apply_red_soil_clahe,
    get_fisheye_mask
)
from isdc_competition.pilot_hud import PilotHUD
from isdc_competition.mission_exporter import export_isdc_presentation_summary
from isdc_core.perception.identify.identifier import CandidateIdentifier

class AdvisoryPerceptionPipeline:
    """End-to-end real-time advisory perception pipeline (ISDC 2027 Competition Mode)."""

    def __init__(
        self,
        detector: BaseDetector,
        altitude_ceiling_ft: float = 25.0,
        min_blur_score: float = 22.0,
        enable_clahe: bool = True,
        enable_denoise: bool = True,
        evidence_dir: str = "results/evidence"
    ):
        self.detector = detector
        self.min_blur_score = min_blur_score
        self.enable_clahe = enable_clahe
        self.enable_denoise = enable_denoise
        self.hud = PilotHUD(altitude_ceiling_ft=altitude_ceiling_ft)
        self.identifier = CandidateIdentifier()
        self.evidence_dir = evidence_dir
        os.makedirs(evidence_dir, exist_ok=True)

        self.flight_log: List[Dict[str, Any]] = []
        self.bookmarks: List[Dict[str, Any]] = []
        self.frame_counter = 0
        self.max_altitude_ft = 0.0

    def process_frame(
        self,
        raw_frame: np.ndarray,
        metadata: FrameMetadata
    ) -> Tuple[np.ndarray, List[Candidate], Dict[str, Any]]:
        """
        Executes perception pipeline on a single frame.
        Returns: (hud_rendered_frame, candidates, diagnostics)
        """
        start_time = time.perf_counter()
        self.frame_counter += 1
        self.max_altitude_ft = max(self.max_altitude_ft, float(metadata.agl_altitude_ft))

        diagnostics: Dict[str, Any] = {
            "frame_id": metadata.frame_id,
            "agl_altitude_ft": metadata.agl_altitude_ft,
            "dropped_due_to_blur": False,
            "blur_score": 0.0,
            "candidates_count": 0,
            "pipeline_latency_ms": 0.0
        }

        # 1. Quality Scoring (Calibrated on de-noised feed to reject RF static false sharpness)
        blur_score = compute_calibrated_blur_score(raw_frame)
        diagnostics["blur_score"] = round(blur_score, 1)

        if blur_score < self.min_blur_score:
            diagnostics["dropped_due_to_blur"] = True
            # Render HUD with alert
            rendered = self.hud.render(raw_frame, [], metadata, fps=30.0)
            cv2.putText(rendered, "BLUR ALERT: MOTION DEFOCUS", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            diagnostics["pipeline_latency_ms"] = round((time.perf_counter() - start_time) * 1000.0, 2)
            return rendered, [], diagnostics

        # 2. Preprocessing: RF transmission static denoising + CLAHE
        clean_frame = remove_analog_transmission_noise(raw_frame) if self.enable_denoise else raw_frame
        proc_frame = apply_red_soil_clahe(clean_frame) if self.enable_clahe else clean_frame

        # 3. Search Stage Detection
        candidates = self.detector.detect(proc_frame, metadata)

        # 4. Stage 2 Identify & Confirm (Geometry, Open-Vocab & GPS Estimation)
        candidates = self.identifier.identify_and_confirm(candidates, raw_frame, metadata)
        diagnostics["candidates_count"] = len(candidates)

        # 5. Extract thumbnail crops for pilot chip view
        h, w = raw_frame.shape[:2]
        for c in candidates:
            x1, y1, x2, y2 = [int(v) for v in c.box_xyxy]
            crop = raw_frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            if crop.size > 0:
                c.crop_thumbnail = cv2.resize(crop, (64, 64))

        # 6. Measure latency & Render Pilot HUD
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        diagnostics["pipeline_latency_ms"] = round(latency_ms, 2)
        fps_estimate = 1000.0 / max(1.0, latency_ms)

        rendered_hud = self.hud.render(
            frame=raw_frame,
            candidates=candidates,
            metadata=metadata,
            inference_latency_ms=latency_ms,
            fps=fps_estimate
        )

        # 7. Log evidence for 15-minute post-flight report
        log_entry = {
            "frame_id": metadata.frame_id,
            "camera_id": metadata.camera_id,
            "timestamp": metadata.timestamp_utc,
            "altitude_ft": metadata.agl_altitude_ft,
            "telemetry_source": metadata.telemetry_source,
            "battery_voltage_v": metadata.battery_voltage_v,
            "esp_sensors": metadata.esp_sensors,
            "candidates": [
                {
                    "box": c.box_xyxy,
                    "conf": round(c.confidence, 3),
                    "label": c.class_label,
                    "gps_estimate": c.gps_estimate,
                    "operator_status": c.anomaly_cues.get("operator_status", "ADVISORY")
                } for c in candidates
            ]
        }
        self.flight_log.append(log_entry)

        return rendered_hud, candidates, diagnostics

    def process_dual_frames(
        self,
        primary_frame: Optional[np.ndarray],
        primary_meta: FrameMetadata,
        secondary_frame: Optional[np.ndarray] = None,
        hud_layout: str = "pip",
        show_drop_reticle: bool = False,
    ) -> Tuple[np.ndarray, List[Candidate], Dict[str, Any]]:
        """Process Nadir detection frame and composite optional Forward FPV stream onto HUD."""
        if primary_frame is None or primary_frame.size == 0:
            hud = self.hud.render_dual(None, secondary_frame, [], primary_meta, layout=hud_layout)
            return hud, [], {
                "frame_id": primary_meta.frame_id,
                "agl_altitude_ft": primary_meta.agl_altitude_ft,
                "dropped_due_to_blur": False,
                "candidates_count": 0,
                "pipeline_latency_ms": 0.0,
            }

        _, candidates, diagnostics = self.process_frame(primary_frame, primary_meta)
        latency_ms = float(diagnostics.get("pipeline_latency_ms", 1.0))
        fps_est = 1000.0 / max(1.0, latency_ms)
        dual_hud = self.hud.render_dual(
            primary_frame=primary_frame,
            secondary_frame=secondary_frame,
            candidates=candidates,
            metadata=primary_meta,
            inference_latency_ms=latency_ms,
            fps=fps_est,
            layout=hud_layout,
            show_drop_reticle=show_drop_reticle,
        )
        return dual_hud, candidates, diagnostics

    def bookmark_event(
        self,
        label: str,
        frame: Optional[np.ndarray],
        metadata: FrameMetadata,
    ) -> Dict[str, Any]:
        """Save a Science zone, sensor drop, or Solar Before/After high-res evidence snapshot."""
        bm_dir = os.path.join(self.evidence_dir, "bookmarks")
        os.makedirs(bm_dir, exist_ok=True)
        img_path = None
        if frame is not None and frame.size > 0:
            safe_label = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in label)
            fname = f"{safe_label}_f{metadata.frame_id:05d}.jpg"
            img_path = os.path.join(bm_dir, fname)
            cv2.imwrite(img_path, frame)

        record = {
            "label": label,
            "frame_id": metadata.frame_id,
            "timestamp": metadata.timestamp_utc,
            "altitude_ft": metadata.agl_altitude_ft,
            "gps_lat": metadata.gps_lat,
            "gps_lon": metadata.gps_lon,
            "esp_sensors": dict(metadata.esp_sensors) if metadata.esp_sensors else {},
            "image_path": img_path,
        }
        self.bookmarks.append(record)
        return record

    def export_post_flight_report(self, report_path: str = "results/post_flight_evidence.json") -> None:
        """Saves structured detection evidence for jury review."""
        os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump({
                "total_frames_processed": self.frame_counter,
                "max_altitude_ft": round(self.max_altitude_ft, 2),
                "bookmarks": self.bookmarks,
                "flight_log": self.flight_log
            }, f, indent=2)
        print(f"Post-flight evidence exported to: {report_path}")

    def export_isdc_presentation_summary(
        self,
        output_dir: Optional[str] = None,
        mission_name: str = "ISDC_2027_Mission",
    ) -> Dict[str, str]:
        """Generate 15-min presentation JSON + Markdown pack with Mars comparison."""
        target_dir = output_dir or self.evidence_dir
        return export_isdc_presentation_summary(
            flight_log=self.flight_log,
            bookmarks=self.bookmarks,
            total_frames=self.frame_counter,
            max_altitude_ft=self.max_altitude_ft,
            output_dir=target_dir,
            mission_name=mission_name,
        )
