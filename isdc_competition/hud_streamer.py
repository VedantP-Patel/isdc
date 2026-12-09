"""
Lightweight Off-Grid Local MJPEG + JSON Telemetry Broadcaster for ISDC 2027.
Allows an onboard headless Raspberry Pi to stream live Pilot Advisory HUD video
and constant elevation/ESP telemetry to Pilot A's tent laptop over declared local RF LAN.
Strictly one-way read-only output; zero internet or flight-controller paths.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional
import json
import threading
import time
import cv2
import numpy as np


_HTML_PAGE = b"""<!DOCTYPE html>
<html><head><title>ISDC 2027 Base Station HUD</title>
<style>body{margin:0;background:#111;color:#eee;font-family:monospace;text-align:center;}
img{max-width:96vw;max-height:84vh;border:1px solid #333;margin-top:8px;}
#bar{padding:8px;background:#1b1b1b;font-size:15px;}</style></head>
<body><div id="bar">ISDC 2027 Advisory Stream | Connecting...</div>
<img src="/stream.mjpg"/>
<script>
setInterval(async()=>{try{const r=await fetch('/telemetry.json');const d=await r.json();
document.getElementById('bar').innerText=
`AGL: ${d.agl_altitude_ft??0} ft | BAT: ${d.battery_voltage_v??'N/A'}V | KILL: ${(d.esp_sensors||{}).kill_switch_state??'UNK'} | Cands: ${d.candidates_count??0}`;
}catch(e){}},350);
</script></body></html>"""


class LocalHUDStreamer:
    """Thread-safe zero-dependency MJPEG + telemetry HTTP server."""

    def __init__(self, host: str = "0.0.0.0", port: int = 8080, jpeg_quality: int = 75):
        self.host = host
        self.port = int(port)
        self.jpeg_quality = int(jpeg_quality)
        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_telemetry: Dict[str, Any] = {}
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def update(self, hud_frame: np.ndarray, telemetry: Dict[str, Any]) -> None:
        if hud_frame is not None and hud_frame.size > 0:
            ok, enc = cv2.imencode(".jpg", hud_frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            if ok:
                with self._lock:
                    self._latest_jpeg = enc.tobytes()
                    self._latest_telemetry = dict(telemetry)
                return
        with self._lock:
            self._latest_telemetry = dict(telemetry)

    def start(self) -> int:
        if self._server is not None:
            return self.port
        streamer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(_HTML_PAGE)
                elif self.path == "/telemetry.json":
                    with streamer._lock:
                        payload = json.dumps(streamer._latest_telemetry).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while streamer._server is not None:
                            with streamer._lock:
                                jpg = streamer._latest_jpeg
                            if jpg is not None:
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                            time.sleep(0.05)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                else:
                    self.send_response(404)
                    self.end_headers()

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, name="hud-streamer", daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
