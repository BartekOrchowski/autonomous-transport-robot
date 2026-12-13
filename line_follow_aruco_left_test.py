"""Autonomous Transport Robot: junction navigation and destination stop test.

Requires the verified line_follow_drive.py in the same directory.
Default: stop at junction. --turn-left adds visual rotation and alignment.
--to-destination continues along the acquired branch to marker ID 30.
"""

import argparse
import subprocess
import time
from collections import deque
from threading import Condition, Thread

import cv2
import numpy as np
import RPi.GPIO as GPIO
import line_follow_drive as lf


# ============================================================
# CAMERA SETTINGS
# ============================================================

CAMERA_SHUTTER = 5000  # Exposure time [us].

# Camera is approximately 12 cm ahead of the robot center.
# Its offset from the actual wheel axis still needs measurement.
# Image coordinates are not metric distances.


# ============================================================
# ARUCO DETECTION
# ============================================================

JUNCTION_MARKER_ID = 34
DESTINATION_MARKER_ID = 30

ARUCO_SCAN_INTERVAL = 1
ARUCO_CONFIRM_FRAMES = 2
ARUCO_MIN_AREA = 100.0

CONFIRM_TIMEOUT = 1.5
MARKER_RETRY_TIMEOUT = 0.5


# ============================================================
# MARKER APPROACH AND STOPPING
# ============================================================

# Target marker positions in the camera image [px].
ARUCO_STOP_CENTER_Y = 135.0
DESTINATION_STOP_CENTER_Y = 135.0

# Horizontal marker position constraints [px].
MAX_MARKER_X_ERROR = 85.0
STOP_X_TOLERANCE = 30.0

# Marker-based steering controller.
APPROACH_SPEED_SCALE = 0.3
APPROACH_KP = 0.10
APPROACH_MAX_CORRECTION = 8.0

# Approach timeout [s].
APPROACH_TIMEOUT = 3.0


# ============================================================
# JUNCTION CENTERING
# ============================================================

# Additional forward movement before rotation.
# Compensates for the forward camera offset.

JUNCTION_CENTER_FORWARD_TIME = 0.6
JUNCTION_CENTER_SPEED_SCALE = 0.85


# ============================================================
# TURNING - MOTOR SPEEDS
# ============================================================

# Motor PWM during in-place rotation [%].
TURN_LEFT_PWM = 30.0
TURN_RIGHT_PWM = 26.0


# ============================================================
# TURNING - INITIAL ROTATION (TURN_COMMIT)
# ============================================================

# Initial open-loop rotation before visual branch search.
TURN_COMMIT_TIME = 0.7


# ============================================================
# TURNING - BRANCH SEARCH (SEARCH_BRANCH)
# ============================================================

# Incremental rotation until the new branch is detected.
TURN_SEARCH_PULSE = 0.20
TURN_SEARCH_MAX_MOTION = 1.6
TURN_SEARCH_TIMEOUT = 10.0

# Branch detection requirements.
TURN_SEARCH_CONFIRM_FRAMES = 2
TURN_SEARCH_ENTRY_X = 25

# Settling time after a rotation pulse [s].
TURN_SETTLE = 0.25


# ============================================================
# BRANCH ALIGNMENT - GEOMETRY (ALIGN_BRANCH)
# ============================================================

# Maximum acceptable line position errors [px].
ALIGN_CENTER_TOLERANCE = 20
ALIGN_HEADING_TOLERANCE = 20
ALIGN_FAR_TOLERANCE = 15

# Spatial consistency of the intermediate ROI [px].
MID_TOLERANCE = 30

# Number of consecutive correctly aligned frames.
ALIGN_CONFIRM_FRAMES = 3


# ============================================================
# BRANCH ALIGNMENT - ROTATION CONTROL
# ============================================================

# Rotation pulse durations [s].
ALIGN_PULSE = 0.15
ALIGN_MIN_PULSE = 0.05

# Maximum cumulative rotation time [s].
ALIGN_MAX_ROTATION_TIME = 2.0


# ============================================================
# BRANCH ALIGNMENT - FORWARD CONTROL
# ============================================================

# Forward movement with steering correction.
ALIGN_FORWARD_PULSE = 0.13
ALIGN_FORWARD_SCALE = 0.65
ALIGN_MAX_CORRECTION = 6.0

# Maximum cumulative forward movement time [s].
ALIGN_MAX_FORWARD_TIME = 0.95


# ============================================================
# BRANCH ALIGNMENT - SAFETY LIMITS
# ============================================================

ALIGN_TIMEOUT = 8.0
ALIGN_LOST_TIMEOUT = 0.65


# ============================================================
# BRANCH DEPARTURE AND LINE FOLLOWING
# ============================================================

# Reduced speed immediately after branch alignment.
BRANCH_RAMP_TIME = 0.8
BRANCH_RAMP_SCALE = 0.8

# Main line-following parameters are imported from
# the verified line_follow_drive.py module.


# ============================================================
# GENERAL TIMING AND SAFETY
# ============================================================

RUN_TIMEOUT = 60.0
STOP_PAUSE = 0.5


# ============================================================
# DIAGNOSTICS
# ============================================================

POST_TURN_FRAMES = 5


def start_camera(shutter_us=CAMERA_SHUTTER):
    """Start the shared camera stream with a fixed exposure time."""
    return subprocess.Popen(
        [
            "rpicam-vid",
            "--timeout", "0",
            "--nopreview",
            "--codec", "yuv420",
            "--mode", "1640:1232",
            "--width", str(lf.WIDTH),
            "--height", str(lf.HEIGHT),
            "--framerate", str(lf.FPS),
            "--shutter", str(shutter_us),
            "--output", "-"
        ],
        stdout=subprocess.PIPE,
        bufsize=0
    )


def make_detector():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50)
    return cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())


def detect_marker(detector, gray, target_id):
    """Return (center_x, center_y, area) for the requested marker ID."""
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return None
    candidates = []
    for marker_id, corner in zip(ids.flatten(), corners):
        if int(marker_id) != target_id:
            continue
        points = corner.reshape(4, 2)
        area = abs(cv2.contourArea(points))
        if area >= ARUCO_MIN_AREA:
            cx, cy = points.mean(axis=0)
            candidates.append((float(cx), float(cy), float(area)))
    return max(candidates, key=lambda item: item[2], default=None)


def line_command(near, far, previous_error):
    """Keep the verified line-following control law unchanged."""
    near_error = None if near is None else near[0] - lf.CAMERA_CENTER
    if near is None or far is None:
        return near_error, None, None, 0.0, 0.0, 0.0, "LINE LOST"
    heading = far[0] - near[0]
    error = round(near_error + lf.HEADING_WEIGHT * heading)
    if abs(near_error) > lf.MAX_SAFE_ERROR or abs(error) > lf.MAX_SAFE_ERROR:
        return near_error, heading, error, 0.0, 0.0, 0.0, "SAFETY STOP"
    correction, _ = lf.pd_controller(error, previous_error)
    correction *= lf.STEERING_SIGN
    left = lf.clamp(lf.BASE_SPEED_LEFT + correction, 0, 100)
    right = lf.clamp(lf.BASE_SPEED_RIGHT - correction, 0, 100)
    return near_error, heading, error, correction, left, right, None


def marker_command(marker, stop_y):
    """Approach the confirmed marker using its horizontal center."""
    if marker is None:
        return 0.0, 0.0, 0.0, "TARGET MARKER LOST"
    x, y, _ = marker
    error = x - lf.CAMERA_CENTER
    if abs(error) > MAX_MARKER_X_ERROR:
        return 0.0, 0.0, 0.0, "MARKER OUT OF RANGE"
    if y >= stop_y:
        if abs(error) > STOP_X_TOLERANCE:
            return 0.0, 0.0, 0.0, "STOP POSITION NOT CENTERED"
        return 0.0, 0.0, 0.0, "TARGET_REACHED"
    correction = lf.clamp(APPROACH_KP * error,
                          -APPROACH_MAX_CORRECTION, APPROACH_MAX_CORRECTION)
    correction *= lf.STEERING_SIGN
    left = lf.clamp(lf.BASE_SPEED_LEFT * APPROACH_SPEED_SCALE + correction, 0, 100)
    right = lf.clamp(lf.BASE_SPEED_RIGHT * APPROACH_SPEED_SCALE - correction, 0, 100)
    return correction, left, right, None


class LatestFrames:
    """Drain the single camera stream even during motor pulses or settling."""

    def __init__(self, camera):
        self.camera = camera
        self.condition = Condition()
        self.latest = None
        self.sequence = 0
        self.closed = False
        self.error = None
        self.thread = Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            first = True
            while True:
                with self.condition:
                    if self.closed:
                        break
                frame = lf.read_frame(self.camera, lf.STARTUP_TIMEOUT if first else lf.FRAME_TIMEOUT)
                if frame is None:
                    raise RuntimeError("Camera stream interrupted or timed out")
                first = False
                with self.condition:
                    if self.closed:
                        break
                    self.sequence += 1
                    self.latest = (self.sequence, time.monotonic(), frame)
                    self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                if not self.closed:
                    self.error = str(exc)
                self.condition.notify_all()

    def get(self, previous, timeout):
        deadline = time.monotonic() + timeout
        with self.condition:
            while True:
                if self.error is not None or self.closed:
                    return None
                if self.latest is not None and self.latest[0] > previous:
                    return self.latest
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self.condition.wait(remaining)

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.camera.terminate()
        try:
            self.camera.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.camera.kill()
            self.camera.wait()
        self.thread.join(timeout=2)
        self.camera.stdout.close()


class Drive:
    """Signed duty cycles: positive is forward for either wheel."""

    def __init__(self):
        self.pwms = {}
        self.pins = []
        self.last = (0.0, 0.0)

    def setup(self):
        GPIO.setmode(GPIO.BCM)
        for pin in lf.MOTOR_PINS:
            GPIO.setup(pin, GPIO.OUT, initial=GPIO.LOW)
            self.pins.append(pin)
            pwm = GPIO.PWM(pin, lf.PWM_FREQ)
            pwm.start(0)
            self.pwms[pin] = pwm

    def stop(self):
        for pwm in self.pwms.values():
            pwm.ChangeDutyCycle(0)
        self.last = (0.0, 0.0)

    def set(self, left, right):
        left = lf.clamp(left, -100, 100)
        right = lf.clamp(right, -100, 100)
        if any(old * new < 0 for old, new in zip(self.last, (left, right))):
            self.stop()
            time.sleep(0.03)
        for forward, reverse, value in ((lf.LEFT_IN1, lf.LEFT_IN2, left),
                                        (lf.RIGHT_IN2, lf.RIGHT_IN1, right)):
            inactive = reverse if value >= 0 else forward
            active = forward if value >= 0 else reverse
            self.pwms[inactive].ChangeDutyCycle(0)
            self.pwms[active].ChangeDutyCycle(abs(value))
        self.last = (left, right)

    def pulse(self, left, right, duration):
        try:
            self.set(left, right)
            time.sleep(duration)
        finally:
            self.stop()

    def close(self):
        self.stop()
        for pwm in self.pwms.values():
            pwm.stop()
        for pin in self.pins:
            GPIO.output(pin, GPIO.LOW)
        if self.pins:
            GPIO.cleanup(self.pins)


def branch_geometry(gray, near, far):
    """Check continuity through a third, narrow ROI only during acquisition."""
    if near is None or far is None:
        return False, None
    if abs(far[0] - near[0]) > lf.MAX_CENTROID_DISTANCE:
        return False, None
    mid_top = int(lf.HEIGHT * 0.60)
    mid_bottom = int(lf.HEIGHT * 0.725)
    y_mid = (mid_top + mid_bottom - 1) / 2
    dy = near[1] - far[1]
    if dy <= 0:
        return False, None
    expected_x = far[0] + (near[0] - far[0]) * (y_mid - far[1]) / dy
    mid, _, _ = lf.detect_line(gray, mid_top, mid_bottom, reference_x=expected_x)
    if mid is None:
        # Glare can erase the middle strip even when both normal ROIs are valid.
        # Require extra stationary confirmation in search instead of discarding it.
        return True, None
    expected_x = far[0] + (near[0] - far[0]) * (mid[1] - far[1]) / dy
    return abs(mid[0] - expected_x) <= MID_TOLERANCE, mid[0]


def branch_aligned(near, far):
    if near is None or far is None:
        return False
    return (abs(near[0] - lf.CAMERA_CENTER) <= ALIGN_CENTER_TOLERANCE
            and abs(far[0] - lf.CAMERA_CENTER) <= ALIGN_FAR_TOLERANCE
            and abs(far[0] - near[0]) <= ALIGN_HEADING_TOLERANCE)


def alignment_command(near, far):
    """Turn toward the look-ahead point; then advance to correct offset."""
    near_error = near[0] - lf.CAMERA_CENTER
    far_error = far[0] - lf.CAMERA_CENTER
    if abs(far_error) > ALIGN_FAR_TOLERANCE:
        # Right correction = left forward, right reverse, and vice versa.
        direction = 1 if far_error * lf.STEERING_SIGN > 0 else -1
        duration = lf.clamp(ALIGN_PULSE * abs(far_error) / 60.0,
                            ALIGN_MIN_PULSE, ALIGN_PULSE)
        return direction * TURN_LEFT_PWM, -direction * TURN_RIGHT_PWM, duration, "ROTATE"
    if branch_aligned(near, far):
        return 0.0, 0.0, 0.0, "ALIGNED"
    # With the distant point centered, advance toward it. A small near-error
    # contribution helps correct lateral displacement without a large yaw kick.
    error = 0.85 * far_error + 0.15 * near_error
    correction = lf.clamp(lf.KP * error * lf.STEERING_SIGN,
                          -ALIGN_MAX_CORRECTION, ALIGN_MAX_CORRECTION)
    left = lf.clamp(lf.BASE_SPEED_LEFT * ALIGN_FORWARD_SCALE + correction, 0, 100)
    right = lf.clamp(lf.BASE_SPEED_RIGHT * ALIGN_FORWARD_SCALE - correction, 0, 100)
    return left, right, ALIGN_FORWARD_PULSE, "ADVANCE"


def main(args):
    detector = make_detector()
    camera = frames = None
    drive = Drive()
    debug = deque(maxlen=lf.DEBUG_FRAME_COUNT)
    turn_debug = deque(maxlen=65)
    checkpoints = []
    state = "FOLLOW_LINE"
    target_id = args.vision_target if args.vision_only else JUNCTION_MARKER_ID
    stop_reason = "Program interrupted or failed"
    previous_error = None
    frame_number = sequence = 0
    first_sample = last_sample = leg_start = None
    last_log = 0.0
    confirm_start = approach_start = lost_since = None
    confirmations = 0
    search_start = align_start = post_start = None
    search_motion = align_forward = align_rotation = 0.0
    search_confirm = align_confirm = post_count = 0
    settle_until = 0.0
    branch_start = None
    last_turn_candidate = None
    turn_states = ("TURN_COMMIT", "SEARCH_BRANCH", "ALIGN_BRANCH", "POST_TURN")

    try:
        if not args.vision_only:
            drive.setup()
        print("Autonomous Transport Robot: visual left turn and destination test", flush=True)
        print(f"stop_y={args.stop_y} | destination_stop_y={args.destination_stop_y} | "
              f"turn_enabled={args.turn_left or args.to_destination} | to_destination={args.to_destination}", flush=True)
        print(f"Shutter={args.shutter} us | commit={args.commit_time:.2f}s | "
              f"search max motion={args.search_max_motion:.2f}s", flush=True)
        print(f"Starting in {lf.START_DELAY:.0f}s. Ctrl+C = stop.", flush=True)
        time.sleep(lf.START_DELAY)
        camera = start_camera(args.shutter)
        frames = LatestFrames(camera)
        warmup_end = time.monotonic() + lf.CAMERA_WARMUP

        while True:
            packet = frames.get(sequence, lf.STARTUP_TIMEOUT if sequence == 0 else lf.FRAME_TIMEOUT)
            if packet is None:
                stop_reason = frames.error or "Camera stream interrupted or timed out"
                break
            next_sequence, received, frame = packet
            skipped = next_sequence - sequence - 1
            sequence = next_sequence
            if received < warmup_end:
                continue
            frame_number += 1
            now = time.monotonic()
            if first_sample is None:
                first_sample = now
            if leg_start is None:
                leg_start = now
            dt = 0.0 if last_sample is None else now - last_sample
            last_sample = now
            if dt > 0.5 or skipped:
                previous_error = None
            gray = np.frombuffer(frame, dtype=np.uint8, count=lf.Y_SIZE).reshape(lf.HEIGHT, lf.WIDTH)
            vision_start = time.monotonic()
            near, near_mask, near_c = lf.detect_line(gray, lf.NEAR_ROI_TOP, lf.NEAR_ROI_BOTTOM)
            far, far_mask, far_c = lf.detect_line(gray, lf.FAR_ROI_TOP, lf.FAR_ROI_BOTTOM,
                                                 reference_x=None if near is None else near[0])
            near_error, heading, error, correction, left, right, line_failure = line_command(near, far, previous_error)
            marker = None
            aruco_ms = 0.0
            scanned = state not in turn_states
            if scanned:
                aruco_start = time.monotonic()
                marker = detect_marker(detector, gray, target_id)
                aruco_ms = (time.monotonic() - aruco_start) * 1000
            geometry_ok, mid_x = False, None
            if state in ("SEARCH_BRANCH", "ALIGN_BRANCH", "POST_TURN") and received >= settle_until:
                geometry_ok, mid_x = branch_geometry(gray, near, far)
                # Reject a still-visible junction marker before accepting a branch.
                if state in ("SEARCH_BRANCH", "ALIGN_BRANCH") and geometry_ok:
                    aruco_start = time.monotonic()
                    marker = detect_marker(detector, gray, JUNCTION_MARKER_ID)
                    aruco_ms = (time.monotonic() - aruco_start) * 1000
                    scanned = True
                    if marker is not None:
                        geometry_ok = False
            vision_ms = (time.monotonic() - vision_start) * 1000
            now = time.monotonic()
            failure = None
            reached = False
            finished = False
            begin_turn = False
            begin_branch = False
            pulse = 0.0
            action = ""
            on_branch = target_id == DESTINATION_MARKER_ID
            follow_state = "FOLLOW_BRANCH" if on_branch else "FOLLOW_LINE"
            confirm_state = "CONFIRM_DESTINATION" if on_branch else "CONFIRM_JUNCTION"
            approach_state = "APPROACH_DESTINATION" if on_branch else "APPROACH_JUNCTION"
            stop_state = "STOP_ON_DESTINATION" if on_branch else "STOP_ON_JUNCTION"
            stop_y = args.destination_stop_y if on_branch else args.stop_y

            if args.vision_only:
                status = "VISION ONLY"
                correction = left = right = 0.0
            else:
                if state in turn_states:
                    correction = left = right = 0.0
                    previous_error = None
                    if state == "TURN_COMMIT":
                        left, right, pulse = -TURN_LEFT_PWM, TURN_RIGHT_PWM, args.commit_time
                        search_motion = pulse
                        action = "COMMIT_LEFT"
                        state = "SEARCH_BRANCH"
                        search_start = now
                    elif state == "SEARCH_BRANCH":
                        if now - search_start > TURN_SEARCH_TIMEOUT:
                            failure = "BRANCH SEARCH TIMEOUT"
                        elif received < settle_until:
                            action = "SETTLING"
                        elif geometry_ok and far[0] <= lf.CAMERA_CENTER + TURN_SEARCH_ENTRY_X:
                            # Confirm stationary samples, not two samples while rotating.
                            if last_turn_candidate is not None and abs(far[0] - last_turn_candidate) > 18:
                                search_confirm = 0
                            last_turn_candidate = far[0]
                            search_confirm += 1
                            action = "BRANCH_CANDIDATE"
                            required = TURN_SEARCH_CONFIRM_FRAMES + (1 if mid_x is None else 0)
                            if search_confirm >= required:
                                state = "ALIGN_BRANCH"
                                align_start = now
                                lost_since = None
                        else:
                            search_confirm = 0
                            last_turn_candidate = None
                            if search_motion + TURN_SEARCH_PULSE > args.search_max_motion + 1e-6:
                                failure = "BRANCH SEARCH MOTION LIMIT"
                            else:
                                left, right, pulse = -TURN_LEFT_PWM, TURN_RIGHT_PWM, TURN_SEARCH_PULSE
                                search_motion += pulse
                                action = "SEARCH_LEFT"
                    elif state == "ALIGN_BRANCH":
                        if now - align_start > ALIGN_TIMEOUT:
                            failure = "BRANCH ALIGN TIMEOUT"
                        elif received < settle_until:
                            action = "SETTLING"
                        elif not geometry_ok:
                            align_confirm = 0
                            if lost_since is None:
                                lost_since = now
                            if now - lost_since > ALIGN_LOST_TIMEOUT:
                                failure = "BRANCH LOST DURING ALIGNMENT"
                            action = "WAIT_FOR_LINE"
                        else:
                            lost_since = None
                            left, right, pulse, action = alignment_command(near, far)
                            if action == "ALIGNED":
                                align_confirm += 1
                                required = ALIGN_CONFIRM_FRAMES + (1 if mid_x is None else 0)
                                if align_confirm >= required:
                                    state = "POST_TURN"
                                    post_start = now
                                    post_count = 0
                            else:
                                align_confirm = 0
                                if action == "ADVANCE":
                                    align_forward += pulse
                                    if align_forward > ALIGN_MAX_FORWARD_TIME + 1e-6:
                                        failure = "ALIGN FORWARD MOTION LIMIT"
                                else:
                                    align_rotation += pulse
                                    if align_rotation > ALIGN_MAX_ROTATION_TIME + 1e-6:
                                        failure = "ALIGN ROTATION MOTION LIMIT"
                    elif state == "POST_TURN":
                        if geometry_ok and branch_aligned(near, far):
                            post_count += 1
                        else:
                            post_count = 0
                        if post_count >= POST_TURN_FRAMES:
                            if args.to_destination:
                                begin_branch = True
                            else:
                                stop_reason = "VISUAL LEFT TURN COMPLETED; BRANCH ALIGNED"
                                finished = True
                        elif now - post_start > 2.0:
                            failure = "POST_TURN ALIGNMENT NOT STABLE"
                elif state == follow_state:
                    if marker is not None:
                        state = confirm_state
                        confirm_start = now
                        confirmations = 1
                        previous_error = None
                        correction = left = right = 0.0
                    elif line_failure is not None:
                        failure = line_failure
                    else:
                        previous_error = error
                        if branch_start is not None and now - branch_start < BRANCH_RAMP_TIME:
                            scale = BRANCH_RAMP_SCALE + (1 - BRANCH_RAMP_SCALE) * (now - branch_start) / BRANCH_RAMP_TIME
                            left *= scale
                            right *= scale
                elif state == confirm_state:
                    correction = left = right = 0.0
                    if now - confirm_start > CONFIRM_TIMEOUT:
                        failure = "TARGET CONFIRMATION TIMEOUT"
                    elif marker is None:
                        confirmations = 0
                    else:
                        confirmations += 1
                        if confirmations >= ARUCO_CONFIRM_FRAMES:
                            state = approach_state
                            approach_start = now
                            lost_since = None
                if state == approach_state and failure is None:
                    if now - approach_start > APPROACH_TIMEOUT:
                        failure = "TARGET APPROACH TIMEOUT"
                    elif marker is None:
                        correction = left = right = 0.0
                        if lost_since is None:
                            lost_since = now
                        if now - lost_since > MARKER_RETRY_TIMEOUT:
                            failure = "TARGET MARKER LOST"
                        action = "WAIT_FOR_MARKER"
                    else:
                        lost_since = None
                        correction, left, right, result = marker_command(marker, stop_y)
                        if result == "TARGET_REACHED":
                            state = stop_state
                            reached = True
                            if on_branch or not (args.turn_left or args.to_destination):
                                stop_reason = stop_state
                                finished = True
                            else:
                                begin_turn = True
                        elif result is not None:
                            failure = result
                if state not in turn_states and now - leg_start > RUN_TIMEOUT:
                    failure = "LEG TIMEOUT"
                if failure or reached or finished or begin_branch:
                    correction = left = right = pulse = 0.0
                status = failure or state
                if action == "COMMIT_LEFT":
                    status = "TURN_COMMIT"
                if pulse == 0:
                    drive.set(left, right)
                else:
                    # No camera processing can extend a motor pulse. Reader keeps draining.
                    drive.pulse(left, right, pulse)
                    settle_until = time.monotonic() + TURN_SETTLE

            data = {
                "frame": frame_number, "time_s": round(now - first_sample, 4), "status": status,
                "x_near": None if near is None else near[0], "x_far": None if far is None else far[0],
                "near_error": near_error, "far_error": None if far is None else far[0] - lf.CAMERA_CENTER,
                "heading_error": heading, "error": error, "correction": round(correction, 3),
                "left_pwm": round(left, 3), "right_pwm": round(right, 3), "dt_s": round(dt, 4),
                "vision_ms": round(vision_ms, 2), "aruco_ms": round(aruco_ms, 2),
                "camera_shutter_us": args.shutter, "camera_sequence": sequence, "frames_skipped": skipped,
                "aruco_scanned": scanned, "marker_id": (JUNCTION_MARKER_ID if state in turn_states else target_id) if marker else None,
                "target_id": target_id, "target_stop_y": stop_y,
                "marker_x": None if marker is None else round(marker[0], 2),
                "marker_y": None if marker is None else round(marker[1], 2),
                "marker_area": None if marker is None else round(marker[2], 2),
                "action": action, "pulse_s": pulse, "geometry_ok": geometry_ok, "mid_x": mid_x,
                "search_confirmations": search_confirm, "align_confirmations": align_confirm,
                "search_motion_s": round(search_motion, 3), "align_forward_s": round(align_forward, 3),
                "align_rotation_s": round(align_rotation, 3),
            }
            record = (data, gray.copy(), near, far, near_mask, far_mask, near_c, far_c)
            debug.append(record)
            if state in turn_states:
                turn_debug.append(record)
            if now - last_log >= lf.LOG_INTERVAL or marker is not None or action or failure or reached:
                marker_text = "not scanned" if not scanned else ("not found" if marker is None else
                              f"ID {data['marker_id']} x={marker[0]:.1f} y={marker[1]:.1f}")
                print(f"{status} | {action} | {marker_text} | Near={near_error} Heading={heading} "
                      f"| L={left:+.1f}% R={right:+.1f}% | Vision={vision_ms:.1f}ms "
                      f"| skipped={skipped}", flush=True)
                last_log = now
            if failure:
                stop_reason = failure
                break
            if finished:
                break
            if begin_turn:
                checkpoints.extend(list(debug)[-5:])

                drive.stop()
                time.sleep(STOP_PAUSE)

                # Move forward to compensate for the camera offset.
                center_left = lf.BASE_SPEED_LEFT * JUNCTION_CENTER_SPEED_SCALE
                center_right = lf.BASE_SPEED_RIGHT * JUNCTION_CENTER_SPEED_SCALE

                print(
                    f"CENTER_ON_JUNCTION | "
                    f"L={center_left:.1f}% | R={center_right:.1f}% | "
                    f"Time={JUNCTION_CENTER_FORWARD_TIME:.2f}s",
                    flush=True
                )

                drive.pulse(
                    center_left,
                    center_right,
                    JUNCTION_CENTER_FORWARD_TIME
                )

                drive.stop()
                time.sleep(STOP_PAUSE)

                print(
                    "CENTER_ON_JUNCTION COMPLETED | Starting visual turn",
                    flush=True
                )

                state = "TURN_COMMIT"
                previous_error = None
                continue
            if begin_branch:
                print("BRANCH ALIGNED | resuming line following toward ID 30", flush=True)
                state = "FOLLOW_BRANCH"
                target_id = DESTINATION_MARKER_ID
                previous_error = None
                last_sample = None
                leg_start = None
                branch_start = time.monotonic()
                continue
    except KeyboardInterrupt:
        stop_reason = "Manual stop (Ctrl+C)"
    except Exception as exc:
        stop_reason = f"ERROR: {exc}"
        raise
    finally:
        try:
            drive.close()
        finally:
            if frames is not None:
                frames.close()
            elif camera is not None:
                camera.terminate()
                camera.wait(timeout=3)
                camera.stdout.close()
        print(f"Motors stopped | {stop_reason}", flush=True)
        try:
            records = {r[0]["frame"]: r for r in checkpoints}
            records.update({r[0]["frame"]: r for r in turn_debug})
            records.update({r[0]["frame"]: r for r in debug})
            lf.save_debug_frames([records[n] for n in sorted(records)], stop_reason)
        except OSError as exc:
            print(f"Diagnostic save failed: {exc}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--vision-only", action="store_true", help="Disable motors and log marker coordinates.")
    modes.add_argument("--turn-left", action="store_true", help="Stop at junction, visually acquire and align the left branch, then stop.")
    modes.add_argument("--to-destination", action="store_true", help="Acquire the left branch and stop on ID 30.")
    parser.add_argument("--vision-target", type=int, choices=(JUNCTION_MARKER_ID, DESTINATION_MARKER_ID), default=JUNCTION_MARKER_ID)
    parser.add_argument("--destination-stop-y", type=float, default=DESTINATION_STOP_CENTER_Y)
    parser.add_argument("--stop-y", type=float, default=ARUCO_STOP_CENTER_Y)
    parser.add_argument("--shutter", type=int, default=CAMERA_SHUTTER)
    parser.add_argument("--commit-time", type=float, default=TURN_COMMIT_TIME, help="Initial left rotation time, not the full turn.")
    parser.add_argument("--search-max-motion", type=float, default=TURN_SEARCH_MAX_MOTION, help="Maximum total left motor-on time during acquisition, not a target angle.")
    args = parser.parse_args()
    if not 0 < args.shutter <= 1_000_000 / lf.FPS:
        parser.error("--shutter must be positive and no longer than one frame period")
    if not 0 < args.stop_y < lf.HEIGHT or not 0 < args.destination_stop_y < lf.HEIGHT:
        parser.error("Stop thresholds must be inside the image")
    if not 0.1 <= args.commit_time <= 0.8:
        parser.error("--commit-time must be between 0.1 and 0.6 seconds")
    if not args.commit_time < args.search_max_motion <= 1.6:
        parser.error("--search-max-motion must exceed commit time and be at most 1.6 seconds")
    main(args)
