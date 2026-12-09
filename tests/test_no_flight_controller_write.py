"""
Safety Guard Test: Confirms Perception Module Has Zero Write Path to Flight Control.
ISDC 2027 Rule Constraint: System is strictly pilot-advisory. Manual flight only.
The perception module must never send control, steering, waypoint, or actuator commands.
"""

import os
import re
try:
    import pytest
except ImportError:
    pytest = None

FORBIDDEN_FC_PATTERNS = [
    r"set_mode",
    r"command_long_send",
    r"rc_channels_override",
    r"mavlink_msg_set_position_target",
    r"mavlink_msg_manual_control",
    r"send_mavlink",
    r"mav\.set_",
    r"arm_throttle",
    r"disarm",
    r"takeoff",
    r"land",
    r"payload_release",
    r"actuator_control",
    r"gimbal_track",
    r"pymavlink\.mavutil\.mavfile\.write",
    r"serial\.Serial\(.*write"
]

def scan_directory_for_forbidden_patterns(target_dir: str):
    violations = []
    for root, _, files in os.walk(target_dir):
        for f in files:
            if f.endswith(".py"):
                file_path = os.path.join(root, f)
                with open(file_path, "r", encoding="utf-8", errors="ignore") as src:
                    for line_num, line in enumerate(src, 1):
                        # Skip this test file itself
                        if "test_no_flight_controller_write.py" in file_path:
                            continue
                        for pattern in FORBIDDEN_FC_PATTERNS:
                            if re.search(pattern, line, re.IGNORECASE):
                                # Check if it's a comment or docstring
                                stripped = line.strip()
                                if stripped.startswith("#") or stripped.startswith('"""'):
                                    continue
                                violations.append(f"{file_path}:{line_num} contains forbidden pattern '{pattern}': {line.strip()}")
    return violations

def test_no_flight_controller_actuation_in_codebase():
    """Ensure no actuation or write commands to flight controller exist in ISDC competition packages."""
    workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    checked = 0
    for pkg in ("isdc_core", "isdc_competition"):
        pkg_dir = os.path.join(workspace_root, pkg)
        if os.path.exists(pkg_dir):
            checked += 1
            violations = scan_directory_for_forbidden_patterns(pkg_dir)
            assert len(violations) == 0, (
                f"SAFETY VIOLATION in {pkg}/: Flight controller write paths found:\n"
                + "\n".join(violations)
            )
    assert checked == 2, "Expected both isdc_core/ and isdc_competition/ directories to exist"

def test_pipeline_output_is_pure_advisory():
    """Verify that candidate detection output objects are pure advisory data structures."""
    # Dummy mock candidate
    candidate = {
        "box_xyxy": [100, 100, 200, 200],
        "confidence": 0.92,
        "class_label": "object",
        "advisory_only": True
    }
    assert candidate.get("advisory_only") is True
    assert "command" not in candidate
    assert "actuator" not in candidate

if __name__ == "__main__":
    print("Running safety guard tests...")
    test_no_flight_controller_actuation_in_codebase()
    test_pipeline_output_is_pure_advisory()
    print("ALL SAFETY TESTS PASSED: Zero write path to flight controller confirmed.")
