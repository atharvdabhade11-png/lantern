"""
Virtual Mouse via Webcam Hand Tracking (MediaPipe Tasks + OpenCV + PyAutoGUI)

Install:  pip install -U mediapipe opencv-python pyautogui numpy

Gestures (pose decides the action, so they cannot collide):
  Index up, others down ............ Move cursor
  Index up + thumb pinched to midd. Left click (tap) / drag (hold)
  Index + middle up (ring/pinky down) Scroll (move hand up / down)
  Index up, middle down, thumb pinched to ring ... Right click
  Anything else (open palm, fist, ...) Pause

Press 'q' or Esc in the preview window to quit.
"""

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import math
import sys
import time
import urllib.request

from pathlib import Path
from collections import deque
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"

CAMERA_INDEX = 0
CAM_WIDTH = 640
CAM_HEIGHT = 480

ACTIVE_X = (0.05, 0.95)
ACTIVE_Y = (0.05, 0.85)

FILTER_MIN_CUTOFF = 1.5
FILTER_BETA = 0.05
FILTER_D_CUTOFF = 1.0

MOVE_EPS_PX = 1.5
EDGE_SNAP_PX = 6

FINGER_UP_RATIO = 1.15
FINGER_DOWN_RATIO = 1.00

LEFT_PINCH_ON = 0.33
LEFT_PINCH_OFF = 0.48
RIGHT_PINCH_ON = 0.30
RIGHT_PINCH_OFF = 0.46

MODE_CONFIRM_FRAMES = 4
PINCH_CONFIRM_FRAMES = 2
SCROLL_MODE_CONFIRM_FRAMES = 4

DRAG_HOLD_SEC = 0.40
CLICK_COOLDOWN_SEC = 0.30
MIN_CLICK_PINCH_SEC = 0.06
PINCH_LOOKBACK_SEC = 0.25   # click where the cursor was this long ago
SNAPBACK_MAX_PX = 150       # ...unless it moved further than this

SCROLL_NOTCHES_PER_FRAME_HEIGHT = 35
SCROLL_DEADBAND = 0.002

HAND_LOST_GRACE_SEC = 0.35
USE_WORLD_LANDMARKS = True
SHOW_FPS = True

pyautogui.PAUSE = 0
# OFF: the active box reaches screen corners; fail-safe would kill the script.
pyautogui.FAILSAFE = False

IS_WINDOWS = sys.platform.startswith("win")
SCROLL_UNIT = 120 if IS_WINDOWS else 1   # PyAutoGUI: 120 units per wheel notch on Windows

NOMINAL_DT = 1.0 / 30.0

POINTER = "POINTER"
SCROLL = "SCROLL"
RIGHT_CLICK = "RIGHT CLICK"
PAUSED = "PAUSED"

IDLE = 0
CLICK_PENDING = 1
DRAGGING = 2

FINGER_JOINTS = [(8, 6), (12, 10), (16, 14), (20, 18)]  # index, middle, ring, pinky

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


# ============================================================
# MODEL DOWNLOAD
# ============================================================

def ensure_model():
    if not MODEL_PATH.exists():
        print("Downloading MediaPipe model...")
        temp = MODEL_PATH.with_suffix(".tmp")
        try:
            urllib.request.urlretrieve(MODEL_URL, temp)
            temp.replace(MODEL_PATH)
        except Exception as e:
            if temp.exists():
                temp.unlink()
            raise RuntimeError("Model download failed: {}".format(e))
        print("Download complete.")
    return str(MODEL_PATH)


# ============================================================
# ONE EURO FILTER
# ============================================================

class OneEuroFilter:
    def __init__(self, min_cutoff, beta, d_cutoff):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def alpha(dt, cutoff):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self, value, timestamp):
        self.x_prev = value
        self.dx_prev = 0.0
        self.t_prev = timestamp - NOMINAL_DT

    def __call__(self, value, timestamp):
        if self.x_prev is None:
            self.reset(value, timestamp)
            return value
        dt = max(timestamp - self.t_prev, 1.0 / 240.0)
        velocity = (value - self.x_prev) / dt
        a_d = self.alpha(dt, self.d_cutoff)
        fv = a_d * velocity + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(fv)
        a = self.alpha(dt, cutoff)
        fx = a * value + (1.0 - a) * self.x_prev
        self.x_prev = fx
        self.dx_prev = fv
        self.t_prev = timestamp
        return fx


# ============================================================
# VIRTUAL MOUSE CONTROLLER
# ============================================================

class VirtualMouse:

    def __init__(self, screen_w, screen_h):
        self.sw = screen_w
        self.sh = screen_h
        self.fx = OneEuroFilter(FILTER_MIN_CUTOFF, FILTER_BETA, FILTER_D_CUTOFF)
        self.fy = OneEuroFilter(FILTER_MIN_CUTOFF, FILTER_BETA, FILTER_D_CUTOFF)

        pos = pyautogui.position()
        self.cursor_x = float(pos[0])
        self.cursor_y = float(pos[1])

        self.mode = PAUSED
        self.phase = IDLE
        self.fingers = [False] * 4

        self.left_pinching = False
        self.right_pinching = False
        self.left_count = 0
        self.right_count = 0
        self.left_ratio = 0.0
        self.right_ratio = 0.0

        self.pinch_start = None
        self.last_click = 0.0
        self.right_latch = False
        self.prev_scroll_y = None
        self.scroll_acc = 0.0
        self.candidate_mode = None
        self.candidate_count = 0
        self.need_seed = True
        self.pointer_since = time.perf_counter()
        self.history = deque(maxlen=64)
        self.last_seen = time.perf_counter()
        self.click_position = (self.cursor_x, self.cursor_y)

    # ---------- mode / reset ----------

    def set_mode(self, new_mode, now):
        if self.phase == DRAGGING:
            pyautogui.mouseUp()
        self.phase = IDLE
        self.pinch_start = None
        self.right_latch = False
        self.prev_scroll_y = None
        self.scroll_acc = 0.0
        self.history.clear()
        self.candidate_mode = None
        self.candidate_count = 0
        self.pointer_since = now
        self.mode = new_mode
        self.need_seed = True
        if new_mode == POINTER:
            pos = pyautogui.position()
            self.cursor_x = float(pos[0])
            self.cursor_y = float(pos[1])

    def shutdown(self):
        if self.phase == DRAGGING:
            pyautogui.mouseUp()
        self.phase = IDLE

    # ---------- detection ----------

    def detect_fingers(self, pts):
        wrist = pts[0]
        for i, (tip, pip) in enumerate(FINGER_JOINTS):
            ratio = math.dist(pts[tip], wrist) / max(math.dist(pts[pip], wrist), 1e-6)
            if self.fingers[i]:
                if ratio < FINGER_DOWN_RATIO:
                    self.fingers[i] = False
            elif ratio > FINGER_UP_RATIO:
                self.fingers[i] = True

    @staticmethod
    def _pinch_step(ratio, on, off, pinching, count):
        if pinching:
            if ratio > off:
                count -= 1
            else:
                count = min(count + 1, PINCH_CONFIRM_FRAMES)
            if count <= -PINCH_CONFIRM_FRAMES:
                return False, 0
            return True, count
        if ratio < on:
            count += 1
        else:
            count = 0
        if count >= PINCH_CONFIRM_FRAMES:
            return True, count
        return False, count

    def detect_pinches(self, pts, palm):
        self.left_ratio = math.dist(pts[4], pts[12]) / palm    # thumb-middle
        self.right_ratio = math.dist(pts[4], pts[16]) / palm   # thumb-ring
        self.left_pinching, self.left_count = self._pinch_step(
            self.left_ratio, LEFT_PINCH_ON, LEFT_PINCH_OFF,
            self.left_pinching, self.left_count)
        self.right_pinching, self.right_count = self._pinch_step(
            self.right_ratio, RIGHT_PINCH_ON, RIGHT_PINCH_OFF,
            self.right_pinching, self.right_count)

    def classify_gesture(self):
        index, middle, ring, pinky = self.fingers
        if not index or ring and pinky:
            return PAUSED
        # Priority table (pose first):
        #   index + thumb-middle pinch ........ POINTER (left click / drag)
        #   index + middle up, ring+pinky down  SCROLL   (pinches ignored)
        #   index only + thumb-ring pinch ..... RIGHT_CLICK
        #   index only ........................ POINTER
        if self.left_pinching and not ring and not pinky:
            return POINTER
        if middle and not ring and not pinky:
            return SCROLL
        if not middle and not pinky and self.right_pinching:
            return RIGHT_CLICK
        if not middle and not ring and not pinky:
            return POINTER
        # ring is "up" but nothing else matches -> allow right-click pinch with ring
        return PAUSED

    # ---------- main update ----------

    def update(self, pts, tip_xy, now):
        self.last_seen = now
        palm = math.dist(pts[0], pts[9])
        if palm < 1e-6:
            return

        self.detect_fingers(pts)
        self.detect_pinches(pts, palm)
        raw_mode = self.classify_gesture()

        if raw_mode == self.mode:
            self.candidate_mode = None
            self.candidate_count = 0
        else:
            if raw_mode == self.candidate_mode:
                self.candidate_count += 1
            else:
                self.candidate_mode = raw_mode
                self.candidate_count = 1
            required = SCROLL_MODE_CONFIRM_FRAMES if raw_mode == SCROLL else MODE_CONFIRM_FRAMES
            if self.candidate_count >= required:
                self.set_mode(raw_mode, now)

        if self.mode == POINTER:
            self.pointer(tip_xy, now)
        elif self.mode == SCROLL:
            self.scroll(tip_xy[1])
        elif self.mode == RIGHT_CLICK:
            self.right_click(now)

    # ---------- cursor ----------

    def move_cursor(self, tip_xy, now):
        tx = float(np.interp(tip_xy[0], ACTIVE_X, (0, self.sw - 1)))
        ty = float(np.interp(tip_xy[1], ACTIVE_Y, (0, self.sh - 1)))

        if self.need_seed:
            self.fx.reset(self.cursor_x, now)
            self.fy.reset(self.cursor_y, now)
            self.need_seed = False

        sx = min(max(self.fx(tx, now), 0.0), self.sw - 1.0)
        sy = min(max(self.fy(ty, now), 0.0), self.sh - 1.0)

        if sx <= EDGE_SNAP_PX:
            sx = 0.0
        elif sx >= self.sw - 1 - EDGE_SNAP_PX:
            sx = self.sw - 1.0
        if sy <= EDGE_SNAP_PX:
            sy = 0.0
        elif sy >= self.sh - 1 - EDGE_SNAP_PX:
            sy = self.sh - 1.0

        on_edge = sx <= 0.0 or sx >= self.sw - 1.0 or sy <= 0.0 or sy >= self.sh - 1.0
        if on_edge or math.hypot(sx - self.cursor_x, sy - self.cursor_y) >= MOVE_EPS_PX:
            if int(sx) != int(self.cursor_x) or int(sy) != int(self.cursor_y):
                pyautogui.moveTo(int(sx), int(sy))
            self.cursor_x = sx
            self.cursor_y = sy

        self.history.append((now, self.cursor_x, self.cursor_y))

    # ---------- left click / drag ----------

    def pointer(self, tip_xy, now):
        if self.phase == IDLE:
            if self.left_pinching:
                # Fingers closing nudges the fingertip: use where the cursor
                # was just before, then freeze it until click/drag is decided.
                target = (self.cursor_x, self.cursor_y)
                for t, x, y in self.history:
                    if t >= now - PINCH_LOOKBACK_SEC:
                        if math.hypot(x - self.cursor_x, y - self.cursor_y) <= SNAPBACK_MAX_PX:
                            target = (x, y)
                        break
                self.click_position = target
                self.cursor_x, self.cursor_y = target
                self.history.clear()
                self.phase = CLICK_PENDING
                self.pinch_start = now
            else:
                self.move_cursor(tip_xy, now)

        elif self.phase == CLICK_PENDING:
            if self.left_pinching:
                if now - self.pinch_start >= DRAG_HOLD_SEC:
                    pyautogui.moveTo(int(self.click_position[0]), int(self.click_position[1]))
                    pyautogui.mouseDown()
                    self.phase = DRAGGING
                    self.need_seed = True
            else:
                duration = now - self.pinch_start
                if duration >= MIN_CLICK_PINCH_SEC and now - self.last_click >= CLICK_COOLDOWN_SEC:
                    pyautogui.moveTo(int(self.click_position[0]), int(self.click_position[1]))
                    pyautogui.click()
                    self.last_click = now
                self.phase = IDLE
                self.pinch_start = None
                self.need_seed = True

        else:  # DRAGGING
            self.move_cursor(tip_xy, now)
            if not self.left_pinching:
                pyautogui.mouseUp()
                self.phase = IDLE
                self.pinch_start = None
                self.need_seed = True

    # ---------- right click ----------

    def right_click(self, now):
        if not self.right_latch:
            if now - self.last_click >= CLICK_COOLDOWN_SEC:
                pyautogui.rightClick()
                self.last_click = now
            self.right_latch = True

    # ---------- scroll ----------

    def scroll(self, tip_y):
        if self.prev_scroll_y is not None:
            dy = self.prev_scroll_y - tip_y
            if abs(dy) > SCROLL_DEADBAND:
                self.scroll_acc += dy * SCROLL_NOTCHES_PER_FRAME_HEIGHT
                if abs(self.scroll_acc) >= 1.0:
                    amount = int(self.scroll_acc)
                    pyautogui.scroll(amount * SCROLL_UNIT)
                    self.scroll_acc -= amount
        self.prev_scroll_y = tip_y

    # ---------- lost hand ----------

    def hand_missing(self, now):
        if now - self.last_seen > HAND_LOST_GRACE_SEC:
            self.left_pinching = False
            self.right_pinching = False
            self.left_count = 0
            self.right_count = 0
            self.fingers = [False] * 4
            if self.mode != PAUSED or self.phase != IDLE:
                self.set_mode(PAUSED, now)


# ============================================================
# CAMERA / DRAWING
# ============================================================

def to_pixel(lm, width, height):
    return int(lm.x * width), int(lm.y * height)


def draw_hand(frame, landmarks, width, height):
    points = [to_pixel(lm, width, height) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (0, 220, 180), 2)
    for i, point in enumerate(points):
        color = (0, 100, 255) if i in (4, 8, 12, 16) else (255, 255, 255)
        cv2.circle(frame, point, 4, color, -1)


def get_points(result, width, height):
    image_landmarks = result.hand_landmarks[0]
    world = getattr(result, "hand_world_landmarks", None)
    if USE_WORLD_LANDMARKS and world:
        points = [(p.x, p.y, p.z) for p in world[0]]
    else:
        points = [(p.x * width, p.y * height, p.z * width) for p in image_landmarks]
    return points, image_landmarks


def open_camera():
    if IS_WINDOWS:
        camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    else:
        camera = cv2.VideoCapture(CAMERA_INDEX)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera


def put(frame, text, y, scale=0.5, color=(255, 255, 0), thick=1):
    cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


# ============================================================
# MAIN
# ============================================================

def main():
    model_path = ensure_model()
    screen_w, screen_h = pyautogui.size()
    print("Screen:", screen_w, "x", screen_h)

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    camera = open_camera()
    if not camera.isOpened():
        print("Unable to open webcam at index {}. Change CAMERA_INDEX.".format(CAMERA_INDEX))
        return

    mouse = VirtualMouse(screen_w, screen_h)
    start = time.perf_counter()
    last_timestamp = -1
    previous_frame = start
    fps = 0.0
    failed_reads = 0
    phase_names = {IDLE: "IDLE", CLICK_PENDING: "CLICK PENDING", DRAGGING: "DRAGGING"}

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = camera.read()
                if not success:
                    failed_reads += 1
                    if failed_reads > 30:
                        print("Webcam stopped delivering frames.")
                        break
                    time.sleep(0.01)
                    continue
                failed_reads = 0

                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                now = time.perf_counter()
                timestamp = max(int((now - start) * 1000), last_timestamp + 1)
                last_timestamp = timestamp
                result = landmarker.detect_for_video(mp_image, timestamp)

                dt = now - previous_frame
                previous_frame = now
                if dt > 0:
                    fps = (1.0 / dt) if fps == 0 else 0.9 * fps + 0.1 * (1.0 / dt)

                p1 = (int(ACTIVE_X[0] * width), int(ACTIVE_Y[0] * height))
                p2 = (int(ACTIVE_X[1] * width), int(ACTIVE_Y[1] * height))
                cv2.rectangle(frame, p1, p2, (255, 0, 255), 2)

                if result.hand_landmarks:
                    points, landmarks = get_points(result, width, height)
                    tip = landmarks[8]
                    mouse.update(points, (tip.x, tip.y), now)
                    draw_hand(frame, landmarks, width, height)
                else:
                    mouse.hand_missing(now)

                put(frame, "MODE: {}".format(mouse.mode), 30, 0.6, (0, 255, 0), 2)
                put(frame, "ACTION: {}".format(phase_names[mouse.phase]), 58, 0.55, thick=2)
                put(frame, "LEFT: {:.2f} RIGHT: {:.2f}".format(mouse.left_ratio, mouse.right_ratio), 85)
                put(frame, "Fingers: {}".format("".join("1" if f else "0" for f in mouse.fingers)), 110)
                if SHOW_FPS:
                    put(frame, "FPS: {}".format(int(fps)), 135)
                put(frame, "Q / ESC: EXIT", height - 15, color=(255, 255, 255))

                cv2.imshow("Virtual Mouse", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        mouse.shutdown()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()