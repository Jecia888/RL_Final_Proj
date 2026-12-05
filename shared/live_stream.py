"""Background image/state publisher and robot command subscriber."""

import base64
import io
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image, ImageDraw


class LiveStream:
    """Owns copied snapshots; the simulation thread alone owns PyBullet."""

    IMAGE_LIMIT = 20

    def __init__(self, port=8766):
        self._pending = queue.Queue(maxsize=1)
        self._actions = queue.Queue(maxsize=32)
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._stopping = threading.Event()
        self._latest = None
        self._sequence = 0
        self._images_used = 0
        self._generation = 0
        self._mode = "auto"
        self._active_action = None
        self._next_action_id = 1
        self._reset_requested = False
        self._reset_seed = None
        self._server = None if port is None else ThreadingHTTPServer(("127.0.0.1", port), self._handler())
        if self._server is not None:
            self._server.daemon_threads = True
        self._publisher = threading.Thread(target=self._publish_loop, daemon=True)
        self._http = (
            None if self._server is None else threading.Thread(target=self._server.serve_forever, daemon=True)
        )

    @property
    def port(self):
        return None if self._server is None else self._server.server_port

    @property
    def mode(self):
        with self._lock:
            return self._mode

    def start(self):
        self._publisher.start()
        if self._http is not None:
            self._http.start()

    def stop(self):
        self._stopping.set()
        with self._changed:
            self._changed.notify_all()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._http.join(timeout=2)
        self._publisher.join(timeout=2)

    def publish(self, state, side_image, gripper_image):
        """Pass immutable copies from the simulator to the publisher thread."""
        with self._lock:
            generation = self._generation
        packet = (generation, dict(state), np.array(side_image, copy=True), np.array(gripper_image, copy=True))
        try:
            self._pending.put_nowait(packet)
        except queue.Full:
            try:
                self._pending.get_nowait()  # prefer the newest frame
            except queue.Empty:
                pass
            self._pending.put_nowait(packet)

    def _publish_loop(self):
        while not self._stopping.is_set():
            try:
                generation, state, side, gripper = self._pending.get(timeout=0.1)
            except queue.Empty:
                continue
            images = {}
            for name, pixels in (("side", side), ("gripper", gripper)):
                buffer = io.BytesIO()
                Image.fromarray(pixels).save(buffer, format="PNG")
                images[name] = buffer.getvalue()
            with self._changed:
                if generation != self._generation:
                    continue
                self._sequence += 1
                self._latest = {
                    "sequence": self._sequence,
                    "timestamp": time.time(),
                    "state": state,
                    "images": images,
                }
                self._changed.notify_all()

    def state(self):
        with self._lock:
            if self._latest is None:
                return None
            return {
                "sequence": self._latest["sequence"],
                "timestamp": self._latest["timestamp"],
                "mode": self._mode,
                "images_used": self._images_used,
                "image_limit": self.IMAGE_LIMIT,
                **self._latest["state"],
            }

    def begin_episode(self):
        with self._changed:
            self._generation += 1
            self._images_used = 0
            self._latest = None
            self._active_action = None
            while True:
                try:
                    self._actions.get_nowait()
                except queue.Empty:
                    break
            self._changed.notify_all()

    def request_reset(self, seed=None):
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
            raise ValueError("seed must be an integer from 0 to 2^32 - 1")
        with self._lock:
            self._reset_requested = True
            self._reset_seed = seed

    def consume_reset(self):
        requested, _ = self.consume_reset_request()
        return requested

    def consume_reset_request(self):
        with self._lock:
            requested = self._reset_requested
            seed = self._reset_seed
            self._reset_requested = False
            self._reset_seed = None
            return requested, seed

    def latest_image(self, camera):
        if camera not in {"side", "gripper"}:
            raise ValueError("camera must be side or gripper")
        with self._lock:
            return None if self._latest is None else self._latest["images"][camera]

    def snapshot(self):
        """Return state and both frames from one published simulator step."""
        with self._lock:
            if self._latest is None:
                return None
            return {
                "state": self.state(),
                "images": {
                    name: base64.b64encode(frame).decode("ascii")
                    for name, frame in self._latest["images"].items()
                },
            }

    def observe(self, camera):
        if camera not in {"side", "gripper", "both"}:
            raise ValueError("camera must be side, gripper, or both")
        cost = 2 if camera == "both" else 1
        with self._lock:
            if self._latest is None:
                raise ValueError("No frame published yet")
            if self._images_used + cost > self.IMAGE_LIMIT:
                raise ValueError("Image budget exhausted")
            self._images_used += cost
            images = dict(self._latest["images"])
            used = self._images_used
        if camera != "both":
            return images[camera], used
        canvas = Image.new("RGB", (800, 344), "white")
        canvas.paste(Image.open(io.BytesIO(images["side"])), (0, 24))
        canvas.paste(Image.open(io.BytesIO(images["gripper"])), (480, 24))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 5), "SIDE (X, Z)", fill="black")
        draw.text((488, 5), "GRIPPER CAMERA", fill="black")
        buffer = io.BytesIO()
        canvas.save(buffer, format="PNG")
        return buffer.getvalue(), used

    def set_mode(self, mode):
        if mode not in {"auto", "manual"}:
            raise ValueError("mode must be auto or manual")
        with self._lock:
            self._mode = mode
            if mode == "auto":
                self._active_action = None
                while True:
                    try:
                        self._actions.get_nowait()
                    except queue.Empty:
                        break

    def enqueue_action(self, action, steps):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (4,) or not np.all(np.isfinite(action)) or np.any(np.abs(action) > 1):
            raise ValueError("action must contain four values between -1 and 1")
        if type(steps) is not int or not 1 <= steps <= 10:
            raise ValueError("steps must be an integer from 1 to 10")
        with self._lock:
            if self._mode != "manual":
                raise ValueError("Set mode to manual before sending actions")
            action_id = self._next_action_id
            self._next_action_id += 1
            try:
                self._actions.put_nowait((action_id, action, steps))
            except queue.Full:
                raise ValueError("Action queue is full")
        return action_id

    def next_action(self):
        """Called by the simulator thread once per manual simulation step."""
        action, _ = self.next_command()
        return action

    def next_command(self):
        """Return the next action and its ID when this is its final step."""
        with self._lock:
            if self._mode != "manual":
                return None, None
            if self._active_action is None:
                try:
                    self._active_action = list(self._actions.get_nowait())
                except queue.Empty:
                    return np.zeros(4, dtype=np.float32), None
            action_id, action, remaining = self._active_action
            self._active_action[2] = remaining - 1
            if remaining == 1:
                self._active_action = None
            return action.copy(), action_id if remaining == 1 else None

    def _handler(self):
        stream = self

        class Handler(BaseHTTPRequestHandler):
            def send_data(self, status, body, content_type, extra_headers=()):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                for name, value in extra_headers:
                    self.send_header(name, str(value))
                self.end_headers()
                self.wfile.write(body)

            def send_json(self, status, data):
                self.send_data(status, json.dumps(data).encode(), "application/json")

            def do_GET(self):
                if self.path in {"/state", "/topics/state"}:
                    state = stream.state()
                    self.send_json(200 if state else 503, state or {"error": "No state yet"})
                elif self.path == "/snapshot":
                    snapshot = stream.snapshot()
                    self.send_json(200 if snapshot else 503, snapshot or {"error": "No frame yet"})
                elif self.path in {"/camera/side", "/camera/gripper"}:
                    camera = self.path.rsplit("/", 1)[-1]
                    frame = stream.latest_image(camera)
                    if frame is None:
                        self.send_json(503, {"error": "No frame yet"})
                    else:
                        self.send_data(200, frame, "image/png")
                elif self.path in {"/stream/state", "/topics/state/stream"}:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    sequence = 0
                    try:
                        while not stream._stopping.is_set():
                            with stream._changed:
                                stream._changed.wait_for(
                                    lambda: stream._stopping.is_set()
                                    or (stream._latest is not None and stream._sequence > sequence),
                                    timeout=10,
                                )
                                if stream._latest is None or stream._sequence <= sequence:
                                    self.wfile.write(b": heartbeat\n\n")
                                    self.wfile.flush()
                                    continue
                                sequence = stream._sequence
                                state = stream.state()
                            payload = json.dumps(state).encode()
                            self.wfile.write(b"event: state\ndata: " + payload + b"\n\n")
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    self.send_json(404, {"error": "Unknown endpoint"})

            def do_POST(self):
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 65536:
                        raise ValueError("Invalid request size")
                    payload = json.loads(self.rfile.read(size))
                    if not isinstance(payload, dict):
                        raise ValueError("Expected a JSON object")
                    if self.path == "/observe":
                        image, count = stream.observe(payload.get("camera", "both"))
                        self.send_data(200, image, "image/png", (("X-Images-Used", count),))
                    elif self.path == "/mode":
                        stream.set_mode(payload.get("mode"))
                        self.send_json(200, stream.state() or {"mode": stream.mode})
                    elif self.path in {"/action", "/topics/robot_action"}:
                        action_id = stream.enqueue_action(payload.get("action"), payload.get("steps"))
                        self.send_json(202, {"action_id": action_id, "queued": True})
                    elif self.path == "/reset":
                        stream.request_reset(payload.get("seed"))
                        self.send_json(202, {"reset_queued": True})
                    else:
                        self.send_json(404, {"error": "Unknown endpoint"})
                except (ValueError, TypeError, json.JSONDecodeError) as error:
                    self.send_json(400, {"error": str(error)})

        return Handler
