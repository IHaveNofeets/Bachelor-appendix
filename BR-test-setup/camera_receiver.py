#!/usr/bin/env python3
"""Receive length-prefixed JPEG frames from the B&R camera streamer."""

from __future__ import annotations

import argparse
import io
import queue
import socket
import struct
import threading
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageTk

FRAME_HEADER = struct.Struct("<I")
DEFAULT_HOST = "192.168.1.5"
DEFAULT_PORT = 5000
DEFAULT_OUTPUT = Path("captured_images")
DEFAULT_MAX_IMAGE_BYTES = 3 * 4 * 2112 * 1664
SOCKET_POLL_TIMEOUT = 1.0


class ImageViewer:
    """Tkinter window that shows the newest received image plus stats.

    All GUI work happens on the main thread via the Tk event loop. Other
    threads must only call show()/set_status(), which are queue-based and
    safe to call from any thread.
    """

    MAX_DISPLAY_SIZE = (800, 600)

    def __init__(self, on_close: callable | None = None) -> None:
        self.root = tk.Tk()
        self.root.title("Camera Receiver")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.closed = False
        self._on_close_callback = on_close

        container = ttk.Frame(self.root, padding=8)
        container.pack(fill="both", expand=True)

        self.image_label = ttk.Label(container)
        self.image_label.grid(row=0, column=0, sticky="n")

        self.info_label = ttk.Label(
            container,
            font=("Segoe UI", 10),
            justify="left",
            anchor="nw",
            text="Waiting for connection...",
        )
        self.info_label.grid(row=0, column=1, sticky="nw", padx=(12, 0))

        self._photo: ImageTk.PhotoImage | None = None
        self._queue: queue.Queue[tuple[str, object]] = queue.Queue()

    def _on_close(self) -> None:
        self.closed = True
        if self._on_close_callback is not None:
            self._on_close_callback()
        self.root.destroy()

    def set_status(self, text: str) -> None:
        self._queue.put(("status", text))

    def show(self, name: str, image_bytes: bytes, size_bytes: int, rate_text: str) -> None:
        self._queue.put(("image", (name, image_bytes, size_bytes, rate_text)))

    def _poll_queue(self) -> None:
        if self.closed:
            return
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "status":
                    self.info_label.configure(text=payload)
                elif kind == "image":
                    self._display(*payload)
        except queue.Empty:
            pass
        self.root.after(50, self._poll_queue)

    def _display(self, name: str, image_bytes: bytes, size_bytes: int, rate_text: str) -> None:
        image = Image.open(io.BytesIO(image_bytes))
        image.thumbnail(self.MAX_DISPLAY_SIZE)
        self._photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=self._photo)
        self.info_label.configure(
            text=f"File: {name}\nSize: {size_bytes} bytes\nRate: {rate_text}"
        )

    def run(self) -> None:
        """Start processing the queue and block on the Tk event loop."""
        self.root.after(50, self._poll_queue)
        self.root.mainloop()


def receive_exact(connection: socket.socket, size: int, stop_event: threading.Event) -> bytes:
    """Read exactly size bytes or raise when the PLC closes the connection."""
    data = bytearray()
    while len(data) < size:
        if stop_event.is_set():
            raise ConnectionError("Receiver stopping")
        try:
            chunk = connection.recv(size - len(data))
        except socket.timeout:
            continue
        if not chunk:
            raise ConnectionError("PLC closed the TCP connection")
        data.extend(chunk)
    return bytes(data)


def receive_images(
    host: str,
    port: int,
    output_directory: Path,
    connect_timeout: float,
    reconnect_delay: float,
    max_image_bytes: int,
    viewer: ImageViewer,
    stop_event: threading.Event,
) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    image_number = 0
    receive_times: deque[float] = deque(maxlen=10)

    while not stop_event.is_set():
        try:
            print(f"Connecting to {host}:{port} ...")
            viewer.set_status(f"Connecting to {host}:{port} ...")
            with socket.create_connection((host, port), timeout=connect_timeout) as connection:
                connection.settimeout(SOCKET_POLL_TIMEOUT)
                print(f"Connected. Saving images to {output_directory.resolve()}")
                viewer.set_status("Connected. Waiting for first image...")
                receive_times.clear()

                while not stop_event.is_set():
                    header = receive_exact(connection, FRAME_HEADER.size, stop_event)
                    image_size = FRAME_HEADER.unpack(header)[0]
                    if image_size == 0 or image_size > max_image_bytes:
                        raise ValueError(f"Invalid image size received: {image_size} bytes")

                    image_data = receive_exact(connection, image_size, stop_event)
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    image_path = output_directory / f"image_{timestamp}_{image_number:06d}.bmp"
                    temporary_path = image_path.with_name(image_path.name + ".part")
                    temporary_path.write_bytes(image_data)
                    temporary_path.replace(image_path)
                    image_number += 1

                    now = time.monotonic()
                    receive_times.append(now)
                    if len(receive_times) >= 2:
                        rate = (len(receive_times) - 1) / (receive_times[-1] - receive_times[0])
                        rate_text = f"{rate:.2f} img/s"
                    else:
                        rate_text = "n/a img/s"
                    print(f"Received {image_path.name} ({image_size} bytes, {rate_text})")
                    viewer.show(image_path.name, image_data, image_size, rate_text)

        except KeyboardInterrupt:
            print("\nReceiver stopped.")
            return
        except (ConnectionError, OSError, ValueError) as error:
            if stop_event.is_set():
                return
            print(f"Connection stopped: {error}")
            print(f"Retrying in {reconnect_delay:g} seconds...")
            viewer.set_status(f"Disconnected: {error}\nRetrying in {reconnect_delay:g}s...")
            stop_event.wait(reconnect_delay)

    print("Viewer window closed. Receiver stopped.")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST, help="PLC Ethernet IP address")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="PLC TCP port")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="folder where JPEG files are saved",
    )
    parser.add_argument(
        "--connect-timeout",
        type=float,
        default=5.0,
        help="TCP connection timeout in seconds",
    )
    parser.add_argument(
        "--reconnect-delay",
        type=float,
        default=2.0,
        help="seconds to wait before reconnecting",
    )
    parser.add_argument(
        "--max-image-bytes",
        type=int,
        default=DEFAULT_MAX_IMAGE_BYTES,
        help="largest accepted image payload",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    stop_event = threading.Event()
    viewer = ImageViewer(on_close=stop_event.set)

    worker = threading.Thread(
        target=receive_images,
        kwargs=dict(
            host=arguments.host,
            port=arguments.port,
            output_directory=arguments.output,
            connect_timeout=arguments.connect_timeout,
            reconnect_delay=arguments.reconnect_delay,
            max_image_bytes=arguments.max_image_bytes,
            viewer=viewer,
            stop_event=stop_event,
        ),
        daemon=True,
    )
    worker.start()

    viewer.run()
    stop_event.set()


if __name__ == "__main__":
    main()
