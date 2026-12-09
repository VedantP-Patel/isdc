#!/usr/bin/env python3
"""
Test Suite Runner for ISDC 2027 Perception Subsystem.
Runs unit, integration, and safety guard test suites and reports results.
"""

import os
import sys
import subprocess
import glob

def run_tests():
    test_files = sorted(glob.glob("tests/test_*.py"))
    print(f"Discovered {len(test_files)} test suites in tests/")
    print("=" * 60)

    passed = 0
    failed = 0

    for tf in test_files:
        print(f"Running: {tf} ...", end=" ", flush=True)
        res = subprocess.run([sys.executable, tf], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0:
            print("[PASS]")
            passed += 1
        else:
            print("[FAIL]")
            print(res.stdout)
            print(res.stderr)
            failed += 1

    print("=" * 60)
    print(f"Test Summary: {passed} Passed, {failed} Failed")
    if failed > 0:
        sys.exit(1)

if __name__ == "__main__":
    run_tests()
