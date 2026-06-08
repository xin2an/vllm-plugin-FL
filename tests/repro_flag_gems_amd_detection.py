# Copyright (c) 2026 BAAI. All rights reserved.

"""Reproduce unstable FlagGems vendor auto-detection on Hygon machines.

Run without GEMS_VENDOR:

    python tests/repro_flag_gems_amd_detection.py

The child process follows the same FlagGems import order used by
``vllm_fl.utils``: import ``flag_gems`` first, then access ``DeviceDetector``.
It intentionally does not import ``vllm_fl`` itself, otherwise plugin-side
workarounds can mask the raw FlagGems detection result.  If FlagGems reports
``amd`` on a Hygon machine, the script exits with code 1 immediately.
"""

import os
import subprocess
import sys


DEFAULT_ITERS = 10


CHILD_CODE = r"""
import flag_gems
from flag_gems.runtime.backend.device import DeviceDetector
from flag_gems.runtime import device as runtime_device

device = DeviceDetector()

print(f"VENDOR={device.vendor_name}")
print(f"DEVICE={device.name}")
print(f"DISPATCH_KEY={device.dispatch_key}")
print(f"RUNTIME_VENDOR={runtime_device.vendor_name}")
print(f"FLAG_GEMS_VENDOR={flag_gems.vendor_name}")
"""


def main() -> int:
    iterations = int(os.environ.get("FLAG_GEMS_VENDOR_REPRO_ITERS", DEFAULT_ITERS))
    print(f"GEMS_VENDOR={os.environ.get('GEMS_VENDOR')}", flush=True)

    for index in range(1, iterations + 1):
        result = subprocess.run(
            [sys.executable, "-c", CHILD_CODE],
            text=True,
            capture_output=True,
            check=False,
        )
        output = "\n".join(
            line for line in (result.stdout + result.stderr).splitlines() if line
        )
        print(f"\n=== attempt {index}/{iterations} ===", flush=True)
        print(output, flush=True)

        if result.returncode != 0:
            print(f"\nChild process failed with code {result.returncode}.", flush=True)
            return result.returncode

        if "VENDOR=amd" in output:
            print(
                "\nReproduced: FlagGems auto-detected vendor as amd; stopping.",
                flush=True,
            )
            return 1

    print(f"\nDid not reproduce amd detection in {iterations} attempts.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
