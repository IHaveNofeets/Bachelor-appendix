"""Makes Ultralytics' image reading retry, and say why when it fails.

Ultralytics turns any failure to read an image (an OS error, a short read, bytes that don't decode) into
"FileNotFoundError: Image Not Found", which stops the whole training and hides the real reason. Here a
failed read is tried again a few times (a hiccup of the disk or the mount then costs nothing), and every
failure is printed with its cause, so the container log shows what actually went wrong.

install() runs in the training process; train.py also lists this module as a forkserver preload, so the
data loader workers (which are started fresh, not copied) have the patch too.
"""
import os
import sys
import time

TRIES = 5


def install():
    import cv2
    import numpy as np
    from ultralytics.data import base

    if getattr(base, "_imread_retry", False):
        return
    original = base.imread

    def imread(filename, flags=cv2.IMREAD_COLOR):
        filename = str(filename)
        for attempt in range(1, TRIES + 1):
            im = original(filename, flags)
            if im is not None:
                return im
            try:
                data = np.fromfile(filename, np.uint8)
                why = f"read {len(data)} of {os.path.getsize(filename)} bytes, but they do not decode"
            except Exception as e:  # noqa: BLE001 - the cause is what we want to see
                why = repr(e)
            print(f"image read failed ({attempt}/{TRIES}): {filename}: {why}", file=sys.stderr, flush=True)
            if attempt < TRIES:
                time.sleep(0.5 * attempt)
        return None

    base.imread = imread
    base._imread_retry = True


try:  # as a forkserver preload this module is imported by the server process: patch right away
    install()
except Exception:  # noqa: BLE001 - never stop the training over the diagnostics
    pass
