"""Autonomous Transport Robot: junction navigation and destination stop test.

Requires the verified line_follow_drive.py in the same directory.
Default: stop at junction. --turn-left adds rotation and stationary diagnostics.
--to-destination continues along the acquired branch to marker ID 30.
"""

import argparse
import subprocess
import time
from collections import deque

import cv2
import numpy as np
import RPi.GPIO as GPIO
import line_follow_drive as lf

JUNCTION_MARKER_ID = 34
DESTINATION_MARKER_ID = 30
ARUCO_SCAN_INTERVAL = 1
CAMERA_SHUTTER = 5000  # Exposure time in microseconds.
ARUCO_CONFIRM_FRAMES = 2
ARUCO_MIN_AREA = 100.0
ARUCO_STOP_CENTER_Y = 135.0  # Experimental; calibrate on the actual robot.
MAX_MARKER_X_ERROR = 85.0
STOP_X_TOLERANCE = 30.0
APPROACH_SPEED_SCALE = 0.65
APPROACH_KP = 0.10
APPROACH_MAX_CORRECTION = 8.0
APPROACH_TIMEOUT = 3.0
CONFIRM_TIMEOUT = 1.5
RUN_TIMEOUT = 20.0
STOP_PAUSE = 0.5
TURN_LEFT_PWM = 30.0   # Left wheel reverse.
TURN_RIGHT_PWM = 26.0  # Right wheel forward.
TURN_LEFT_TIME = 0.9   # Best tested duration; angle not measured.
DESTINATION_STOP_CENTER_Y = 135.0  # Initial calibration, independent of junction.
POST_TURN_FRAMES = 5
BRANCH_CONFIRM_FRAMES = 3
BRANCH_CENTER_TOLERANCE = 120
BRANCH_HEADING_TOLERANCE = 100
BRANCH_ACQUIRE_TIMEOUT = 2.0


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


def turn_left(left_pwm, right_pwm, duration):
    """Rotate left using opposite motor directions."""
    lf.stop_motors(left_pwm, right_pwm)
    time.sleep(STOP_PAUSE)

    # Left reverse: GPIO27 PWM; right forward: GPIO22 PWM.
    left_reverse_pwm = GPIO.PWM(lf.LEFT_IN2, lf.PWM_FREQ)
    try:
        left_reverse_pwm.start(0)
        left_pwm.ChangeDutyCycle(0)
        GPIO.output(lf.RIGHT_IN1, GPIO.LOW)
        print(f"TURN_LEFT | L=-{TURN_LEFT_PWM}% R=+{TURN_RIGHT_PWM}% | "
              f"{duration:.2f}s", flush=True)
        left_reverse_pwm.ChangeDutyCycle(TURN_LEFT_PWM)
        right_pwm.ChangeDutyCycle(TURN_RIGHT_PWM)
        time.sleep(duration)
    finally:
        try:
            left_reverse_pwm.ChangeDutyCycle(0)
        finally:
            try:
                left_reverse_pwm.stop()
                GPIO.output(lf.LEFT_IN2, GPIO.LOW)
            finally:
                lf.stop_motors(left_pwm, right_pwm)


def close_camera(camera):
    """Stop the stream and discard buffered frames before restarting."""
    camera.terminate()
    camera.stdout.close()
    try:
        camera.wait(timeout=3)
    except subprocess.TimeoutExpired:
        camera.kill()
        camera.wait()


def branch_aligned(near, far):
    """Require both centroids to be near the image center and aligned."""
    return (near is not None and far is not None
            and abs(near[0] - lf.CAMERA_CENTER) <= BRANCH_CENTER_TOLERANCE
            and abs(far[0] - lf.CAMERA_CENTER) <= BRANCH_CENTER_TOLERANCE
            and abs(far[0] - near[0]) <= BRANCH_HEADING_TOLERANCE)


def main(args):
    detector = make_detector()
    camera = left_pwm = right_pwm = None
    initialized_pins = []
    debug_frames = deque(maxlen=lf.DEBUG_FRAME_COUNT)
    state = "FOLLOW_LINE"
    target_id = args.vision_target if args.vision_only else JUNCTION_MARKER_ID
    leg_start = None
    post_start = None
    post_count = branch_confirmations = 0
    checkpoints = []  # Preserve junction and post-turn evidence outside the rolling buffer.
    stop_reason = "Program interrupted or failed"
    previous_error = None
    first_frame = True
    frame_number = 0
    first_sample = last_sample = None
    last_log = 0.0
    confirm_start = approach_start = None
    confirmations = 0

    try:
        if not args.vision_only:
            GPIO.setmode(GPIO.BCM)
            for pin in lf.MOTOR_PINS:
                GPIO.setup(pin, GPIO.OUT, initial=GPIO.LOW)
                initialized_pins.append(pin)
            left_pwm = GPIO.PWM(lf.LEFT_IN1, lf.PWM_FREQ)
            right_pwm = GPIO.PWM(lf.RIGHT_IN2, lf.PWM_FREQ)
            left_pwm.start(0)
            right_pwm.start(0)

        print("Autonomous Transport Robot: junction and destination test", flush=True)
        print(f"ID={target_id} | stop_y={args.stop_y} | "
              f"turn_enabled={args.turn_left or args.to_destination} | "
              f"to_destination={args.to_destination} | vision_only={args.vision_only}", flush=True)
        print(f"Camera shutter={args.shutter} us | ArUco scan interval={ARUCO_SCAN_INTERVAL}", flush=True)
        print(f"Starting in {lf.START_DELAY:.0f}s. Ctrl+C = stop.", flush=True)
        time.sleep(lf.START_DELAY)
        camera = start_camera(args.shutter)
        warmup_end = time.monotonic() + lf.CAMERA_WARMUP

        while True:
            frame = lf.read_frame(camera, lf.STARTUP_TIMEOUT if first_frame else lf.FRAME_TIMEOUT)
            if frame is None:
                stop_reason = "Camera stream interrupted or timed out"
                break
            first_frame = False
            if time.monotonic() < warmup_end:
                continue

            frame_number += 1
            now = time.monotonic()
            if first_sample is None:
                first_sample = now
            if leg_start is None:
                leg_start = now
            dt = 0.0 if last_sample is None else now - last_sample
            last_sample = now
            if dt > 0.5:
                previous_error = None

            vision_start = time.monotonic()
            gray = np.frombuffer(frame, dtype=np.uint8, count=lf.Y_SIZE).reshape(lf.HEIGHT, lf.WIDTH)
            near, near_mask, near_c = lf.detect_line(gray, lf.NEAR_ROI_TOP, lf.NEAR_ROI_BOTTOM)
            far, far_mask, far_c = lf.detect_line(gray, lf.FAR_ROI_TOP, lf.FAR_ROI_BOTTOM,
                                                 reference_x=None if near is None else near[0])
            near_error, heading, error, correction, left, right, line_failure = line_command(near, far, previous_error)
            if error is not None:
                previous_error = error
            else:
                previous_error = None

            # Scan every frame while driving; target switches to ID 30 after rotation.
            # POST_TURN is stationary and only checks the new line geometry.
            scanned = state != "POST_TURN" and (
                args.vision_only or state not in ("FOLLOW_LINE", "FOLLOW_BRANCH") or
                (frame_number - 1) % ARUCO_SCAN_INTERVAL == 0 or line_failure is not None)
            marker = None
            aruco_ms = 0.0
            if scanned:
                aruco_start = time.monotonic()
                marker = detect_marker(detector, gray, target_id)
                aruco_ms = (time.monotonic() - aruco_start) * 1000
            vision_ms = (time.monotonic() - vision_start) * 1000
            now = time.monotonic()
            failure = None
            reached = False
            branch_ready = False
            post_finished = False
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
                if state == "POST_TURN":
                    correction = left = right = 0.0
                    previous_error = None
                    if post_start is None:
                        post_start = now
                    post_count += 1
                    aligned = branch_aligned(near, far)
                    branch_confirmations = branch_confirmations + 1 if aligned else 0
                    if post_count >= POST_TURN_FRAMES:
                        if not args.to_destination:
                            post_finished = True
                        elif branch_confirmations >= BRANCH_CONFIRM_FRAMES:
                            branch_ready = True
                    if not (post_finished or branch_ready) and now - post_start > BRANCH_ACQUIRE_TIMEOUT:
                        failure = "BRANCH NOT ALIGNED AFTER TURN"

                elif state == follow_state:
                    if marker is not None:
                        # Stop on the first observation, then confirm at rest.
                        state = confirm_state
                        confirm_start = now
                        confirmations = 1
                        previous_error = None
                        correction = left = right = 0.0
                    elif line_failure is not None:
                        failure = line_failure

                elif state == confirm_state:
                    # Keep motors stopped during marker confirmation.
                    correction = left = right = 0.0

                    if now - confirm_start > CONFIRM_TIMEOUT:
                        failure = "TARGET CONFIRMATION TIMEOUT"

                    elif marker is None:
                        # A temporary detection failure is acceptable.
                        confirmations = 0

                    else:
                        confirmations += 1

                        if confirmations >= ARUCO_CONFIRM_FRAMES:
                            state = approach_state
                            approach_start = now

                # During the approach, the marker replaces the line as steering reference.
                if state == approach_state and failure is None:
                    if now - approach_start > APPROACH_TIMEOUT:
                        failure = "TARGET APPROACH TIMEOUT"
                    else:
                        correction, left, right, result = marker_command(marker, stop_y)
                        if result == "TARGET_REACHED":
                            state = stop_state
                            reached = True
                        elif result is not None:
                            failure = result

                if state != "POST_TURN" and now - leg_start > RUN_TIMEOUT:
                    failure = "LEG TIMEOUT"
                    reached = False
                if failure is not None or reached:
                    correction = left = right = 0.0
                status = failure or state
                lf.set_motor_speeds(left_pwm, right_pwm, left, right)

            data = {
                "frame": frame_number, "time_s": round(now - first_sample, 4),
                "status": status, "x_near": None if near is None else near[0],
                "x_far": None if far is None else far[0],
                "near_error": near_error if near is not None else None,
                "far_error": None if far is None else far[0] - lf.CAMERA_CENTER,
                "heading_error": heading, "error": error,
                "correction": round(correction, 3), "left_pwm": round(left, 3),
                "right_pwm": round(right, 3), "dt_s": round(dt, 4),
                "vision_ms": round(vision_ms, 2), "aruco_ms": round(aruco_ms, 2),
                "camera_shutter_us": args.shutter, "aruco_scan_interval": ARUCO_SCAN_INTERVAL,
                "aruco_scanned": scanned, "marker_id": target_id if marker else None,
                "target_id": target_id, "target_stop_y": stop_y,
                "branch_confirmations": branch_confirmations,
                "marker_x": None if marker is None else round(marker[0], 2),
                "marker_y": None if marker is None else round(marker[1], 2),
                "marker_area": None if marker is None else round(marker[2], 2),
            }
            debug_frames.append((data, gray.copy(), near, far, near_mask, far_mask, near_c, far_c))

            if now - last_log >= lf.LOG_INTERVAL or marker is not None or failure or reached:
                marker_text = "not scanned" if not scanned else ("not found" if marker is None else
                              f"ID {target_id} x={marker[0]:.1f} y={marker[1]:.1f} area={marker[2]:.0f}")
                print(f"{status} | {marker_text} | Error={error} | L={left:.1f}% R={right:.1f}% | "
                      f"Vision={vision_ms:.1f}ms ArUco={aruco_ms:.1f}ms", flush=True)
                last_log = now

            if failure is not None:
                stop_reason = failure
                break
            if state == "POST_TURN" and not failure:
                # Preserve all initial post-turn samples (bounded by the acquisition timeout).
                if post_count <= POST_TURN_FRAMES or branch_ready:
                    checkpoints.append(debug_frames[-1])
                if post_finished:
                    stop_reason = "LEFT TURN COMPLETED; POST_TURN CAPTURED (ANGLE NOT MEASURED)"
                    break
                if branch_ready:
                    print("BRANCH ALIGNED | resuming line following toward ID 30", flush=True)
                    state = "FOLLOW_BRANCH"
                    previous_error = None
                    last_sample = None
                    leg_start = None
                    continue

            if reached:
                stop_reason = stop_state
                if on_branch or not (args.turn_left or args.to_destination):
                    break
                # Preserve the last five pre-turn frames, even if the second leg is long.
                checkpoints.extend(list(debug_frames)[-5:])
                close_camera(camera)
                camera = None
                turn_left(left_pwm, right_pwm, args.turn_time)
                print("POST_TURN | motors stopped; restarting camera", flush=True)
                state = "POST_TURN"
                target_id = DESTINATION_MARKER_ID
                previous_error = None
                last_sample = None
                first_frame = True
                post_start = None
                post_count = branch_confirmations = 0
                camera = start_camera(args.shutter)
                warmup_end = time.monotonic() + lf.CAMERA_WARMUP
                continue

    except KeyboardInterrupt:
        stop_reason = "Manual stop (Ctrl+C)"
    finally:
        lf.stop_motors(left_pwm, right_pwm)
        if left_pwm is not None:
            left_pwm.stop()
        if right_pwm is not None:
            right_pwm.stop()
        for pin in initialized_pins:
            GPIO.output(pin, GPIO.LOW)
        if initialized_pins:
            GPIO.cleanup(initialized_pins)
        if camera is not None:
            camera.terminate()
            camera.stdout.close()
            try:
                camera.wait(timeout=3)
            except subprocess.TimeoutExpired:
                camera.kill()
                camera.wait()
        print(f"Motors stopped | {stop_reason}", flush=True)
        try:
            records = {record[0]["frame"]: record for record in checkpoints}
            records.update({record[0]["frame"]: record for record in debug_frames})
            lf.save_debug_frames([records[n] for n in sorted(records)], stop_reason)
        except OSError as exc:
            print(f"Diagnostic save failed: {exc}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--vision-only", action="store_true", help="Disable motors and log marker coordinates.")
    modes.add_argument("--turn-left", action="store_true", help="Enable the experimental timed in-place left rotation after stopping.")
    modes.add_argument("--to-destination", action="store_true", help="Turn left, acquire the branch and stop on ID 30.")
    parser.add_argument("--vision-target", type=int, choices=(JUNCTION_MARKER_ID, DESTINATION_MARKER_ID),
                        default=JUNCTION_MARKER_ID, help="Marker ID to inspect in vision-only mode.")
    parser.add_argument("--destination-stop-y", type=float, default=DESTINATION_STOP_CENTER_Y)
    parser.add_argument("--shutter", type=int, default=CAMERA_SHUTTER,
                        help="Camera exposure time in microseconds.")
    parser.add_argument("--stop-y", type=float, default=ARUCO_STOP_CENTER_Y)
    parser.add_argument("--turn-time", type=float, default=TURN_LEFT_TIME)
    args = parser.parse_args()
    if not 0 < args.shutter <= 1_000_000 / lf.FPS:
        parser.error("--shutter must be positive and no longer than one frame period")
    if not 0 < args.stop_y < lf.HEIGHT:
        parser.error("--stop-y must be inside the image")
    if not 0 < args.destination_stop_y < lf.HEIGHT:
        parser.error("--destination-stop-y must be inside the image")
    if not 0 < args.turn_time <= 2.0:
        parser.error("--turn-time must be between 0 and 2 seconds")
    main(args)
