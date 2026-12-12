"""Autonomous Transport Robot: Dual-ROI line following with diagnostics."""

import argparse
import csv
import os
import select
import subprocess
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import RPi.GPIO as GPIO

cv2.setNumThreads(1)

# CAMERA SETTINGS
WIDTH = 320
HEIGHT = 240
FPS = 10
Y_SIZE = WIDTH * HEIGHT
FRAME_SIZE = Y_SIZE * 3 // 2
CAMERA_CENTER = WIDTH // 2
FRAME_TIMEOUT = 0.8
STARTUP_TIMEOUT = 8.0
CAMERA_WARMUP = 2.0

# LINE DETECTION SETTINGS
NEAR_ROI_TOP = int(HEIGHT * 0.75)
NEAR_ROI_BOTTOM = int(HEIGHT * 0.875)
FAR_ROI_TOP = int(HEIGHT * 0.45)
FAR_ROI_BOTTOM = int(HEIGHT * 0.575)
MIN_AREA = 30
MAX_THRESHOLD = 70  # Upper limit for the Otsu threshold (0-255)
KERNEL = np.ones((3, 3), np.uint8)
HEADING_WEIGHT = 0.6

MIN_LINE_WIDTH = 12
MAX_NEAR_LINE_WIDTH = 90
MAX_FAR_LINE_WIDTH = 100
MIN_LINE_HEIGHT_RATIO = 0.60
MAX_CENTROID_DISTANCE = 90
FAR_FALLBACK_THRESHOLD = 95
NEAR_FALLBACK_THRESHOLD =40

# DRV8833 PIN CONFIGURATION
LEFT_IN1 = 12
LEFT_IN2 = 27
RIGHT_IN1 = 13
RIGHT_IN2 = 22
MOTOR_PINS = (LEFT_IN1, LEFT_IN2, RIGHT_IN1, RIGHT_IN2)
PWM_FREQ = 200

# CONTROLLER SETTINGS
BASE_SPEED_LEFT = 30.0
BASE_SPEED_RIGHT = 26.0
KP = 0.2
KI = 0.0
MAX_CORRECTION = 16.0
INTEGRAL_LIMIT = 5.0
MAX_SAFE_ERROR = 150
START_DELAY = 5.0
LOG_INTERVAL = 0.5

STEERING_SIGN = 1

KD = 0.025
MAX_DERIVATIVE = 8.0

# DIAGNOSTIC SETTINGS
DEBUG_FRAME_COUNT = 20
IMAGE_DIR = Path(__file__).resolve().parent / "images"


def clamp(value, minimum, maximum):
    return max(minimum, min(value, maximum))


def set_motor_speeds(left_pwm, right_pwm, left, right):
    if left_pwm is not None:
        left_pwm.ChangeDutyCycle(clamp(left, 0, 100))
    if right_pwm is not None:
        right_pwm.ChangeDutyCycle(clamp(right, 0, 100))


def stop_motors(left_pwm, right_pwm):
    set_motor_speeds(left_pwm, right_pwm, 0, 0)


def start_camera():
    return subprocess.Popen(
        [
            "rpicam-vid",
            "--timeout", "0",
            "--nopreview",
            "--codec", "yuv420",
            "--mode", "1640:1232",
            "--width", str(WIDTH),
            "--height", str(HEIGHT),
            "--framerate", str(FPS),
            "--output", "-"
        ],
        stdout=subprocess.PIPE,
        bufsize=0
    )


def read_frame(camera, timeout):
    frame = bytearray()
    fd = camera.stdout.fileno()
    deadline = time.monotonic() + timeout

    while len(frame) < FRAME_SIZE:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None

        readable, _, _ = select.select([fd], [], [], remaining)
        if not readable:
            return None

        chunk = os.read(fd, FRAME_SIZE - len(frame))
        if not chunk:
            return None
        frame.extend(chunk)

    return frame


def select_line_contour(blurred, mask, roi_top, roi_bottom,
                        max_line_width, reference_x=None):
    """Select the darkest valid contour consistent with the reference."""

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    best_contour = None
    best_point = None
    best_intensity = float("inf")
    roi_height = roi_bottom - roi_top

    for contour in contours:
        if cv2.contourArea(contour) <= MIN_AREA:
            continue

        _, _, w, h = cv2.boundingRect(contour)

        if not MIN_LINE_WIDTH <= w <= max_line_width:
            continue

        if h < roi_height * MIN_LINE_HEIGHT_RATIO:
            continue

        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue

        x = int(moments["m10"] / moments["m00"])
        y = int(moments["m01"] / moments["m00"]) + roi_top

        # Reject candidates inconsistent with the near line position.
        if reference_x is not None:
            if abs(x - reference_x) > MAX_CENTROID_DISTANCE:
                continue

        contour_mask = np.zeros_like(mask)
        cv2.drawContours(contour_mask, [contour], -1, 255, -1)

        mean_intensity = cv2.mean(blurred, mask=contour_mask)[0]

        if mean_intensity < best_intensity:
            best_intensity = mean_intensity
            best_contour = contour
            best_point = (x, y)

    return best_point, mask, best_contour


def detect_line(gray, roi_top, roi_bottom, reference_x=None):
    """Detect the line, with an optional spatial constraint for Far ROI."""

    roi = gray[roi_top:roi_bottom, :]
    blurred = cv2.GaussianBlur(roi, (5, 5), 0)

    is_far = roi_top == FAR_ROI_TOP
    max_line_width = (
        MAX_FAR_LINE_WIDTH if is_far else MAX_NEAR_LINE_WIDTH
    )

    otsu_threshold, mask = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    if otsu_threshold > MAX_THRESHOLD:
        _, mask = cv2.threshold(
            blurred, MAX_THRESHOLD, 255, cv2.THRESH_BINARY_INV
        )

    point, mask, contour = select_line_contour(
        blurred, mask, roi_top, roi_bottom,
        max_line_width, reference_x
    )

    # Retry only in Far ROI and only when Near ROI provides a reference.
    # A fixed fallback threshold can recover tape rejected by Otsu.
    if point is None and is_far and reference_x is not None:
        _, fallback_mask = cv2.threshold(
            blurred, FAR_FALLBACK_THRESHOLD, 255, cv2.THRESH_BINARY_INV
        )

        point, mask, contour = select_line_contour(
            blurred, fallback_mask, roi_top, roi_bottom,
            max_line_width, reference_x
        )

    # Retry Near ROI with a lower threshold to separate tape from shadows.
    if point is None and not is_far:

        _, fallback_mask = cv2.threshold(
            blurred,
            NEAR_FALLBACK_THRESHOLD,
            255,
            cv2.THRESH_BINARY_INV
        )

        point, mask, contour = select_line_contour(
            blurred,
            fallback_mask,
            roi_top,
            roi_bottom,
            max_line_width,
            reference_x
        )

    return point, mask, contour


def pi_controller(error, integral, dt):
    proportional = KP * error

    candidate = clamp(
        integral + KI * error * dt,
        -INTEGRAL_LIMIT, INTEGRAL_LIMIT
    )

    output = proportional + candidate

    if not (
        (output > MAX_CORRECTION and error > 0)
        or (output < -MAX_CORRECTION and error < 0)
    ):
        integral = candidate

    correction = clamp(
        proportional + integral,
        -MAX_CORRECTION, MAX_CORRECTION
    )

    return correction, integral


def draw_roi(preview, top, bottom, point, contour, color, label):
    """Draw the actual selected contour and centroid."""

    cv2.rectangle(preview, (0, top), (WIDTH - 1, bottom - 1), color, 1)
    cv2.putText(
        preview, label, (5, top - 4),
        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1
    )

    if contour is not None:
        shifted = contour.copy()
        shifted[:, :, 1] += top
        cv2.drawContours(preview, [shifted], -1, color, 1)

    if point is not None:
        cv2.circle(preview, point, 4, color, -1)


def save_debug_frames(frames, stop_reason):
    """Render and save diagnostic images only after motor shutdown."""

    if not frames:
        print("No diagnostic frames captured.")
        return

    run_dir = IMAGE_DIR / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=True)

    def put(image, text, x, y, color=(255, 255, 255)):
        cv2.putText(
            image, text, (x, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1
        )

    def fmt(value, signed=False):
        if value is None:
            return "N/A"
        return f"{value:+d}" if signed else str(value)

    rows = []

    for record in frames:
        data, gray, near, far, near_mask, far_mask, near_c, far_c = record

        raw = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        preview = raw.copy()

        cv2.line(
            preview, (CAMERA_CENTER, 0),
            (CAMERA_CENTER, HEIGHT - 1), (255, 255, 0), 1
        )

        draw_roi(
            preview, NEAR_ROI_TOP, NEAR_ROI_BOTTOM,
            near, near_c, (0, 255, 0), "NEAR"
        )
        draw_roi(
            preview, FAR_ROI_TOP, FAR_ROI_BOTTOM,
            far, far_c, (0, 165, 255), "FAR"
        )

        if near is not None and far is not None:
            cv2.line(preview, near, far, (255, 0, 255), 1)

        # Original frame + annotated frame + actual binary masks
        panel = np.zeros((HEIGHT + 132, WIDTH * 2, 3), dtype=np.uint8)
        panel[:HEIGHT, :WIDTH] = raw
        panel[:HEIGHT, WIDTH:] = preview

        put(panel, "RAW IMAGE", 5, 15, (0, 255, 255))
        put(panel, "LINE DETECTION", WIDTH + 5, 15, (0, 255, 255))

        put(panel, "NEAR MASK", 5, HEIGHT + 15)
        put(panel, "FAR MASK", WIDTH + 5, HEIGHT + 15)

        mask_y = HEIGHT + 20
        panel[mask_y:mask_y + near_mask.shape[0], :WIDTH] = (
            cv2.cvtColor(near_mask, cv2.COLOR_GRAY2BGR)
        )
        panel[mask_y:mask_y + far_mask.shape[0], WIDTH:] = (
            cv2.cvtColor(far_mask, cv2.COLOR_GRAY2BGR)
        )

        put(panel, f"Frame {data['frame']:05d} | t={data['time_s']:.3f}s | "
            f"{data['status']}", 5, HEIGHT + 66)
        put(panel, f"Near: {fmt(data['near_error'], True)} px | "
            f"Heading: {fmt(data['heading_error'], True)} px | "
            f"Error: {fmt(data['error'], True)} px", 5, HEIGHT + 83)
        put(panel, f"Correction: {data['correction']:+.2f} | "
            f"L: {data['left_pwm']:.1f}% | R: {data['right_pwm']:.1f}%",
            5, HEIGHT + 100)
        put(panel, f"dt: {data['dt_s']:.3f}s | "
            f"Vision: {data['vision_ms']:.1f}ms", 5, HEIGHT + 117)

        filename = f"frame_{data['frame']:05d}.png"
        if not cv2.imwrite(str(run_dir / filename), panel):
            raise OSError(f"Could not save {filename}")

        rows.append({"image": filename, **data})

    with (run_dir / "diagnostics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    (run_dir / "stop_reason.txt").write_text(stop_reason + "\n")

    print(f"Saved {len(rows)} diagnostic frames: {run_dir}", flush=True)


def pd_controller(error, previous_error):
    """Calculate steering correction with derivative damping."""

    proportional = KP * error

    if previous_error is None:
        derivative = 0.0
    else:
        sample_time = 1.0 / FPS

        derivative = KD * (
            error - previous_error
        ) / sample_time

    derivative = clamp(
        derivative,
        -MAX_DERIVATIVE,
        MAX_DERIVATIVE
    )

    correction = clamp(
        proportional + derivative,
        -MAX_CORRECTION,
        MAX_CORRECTION
    )

    return correction, derivative

def main(vision_only=False):
    camera = None
    left_pwm = None
    right_pwm = None
    initialized_pins = []

    debug_frames = deque(maxlen=DEBUG_FRAME_COUNT)

    integral = 0.0
    last_time = None
    last_output = 0.0
    first_frame = True
    frame_number = 0
    first_sample_time = None
    stop_reason = "Program interrupted or failed"

    try:
        if not vision_only:
            GPIO.setmode(GPIO.BCM)

            for pin in MOTOR_PINS:
                GPIO.setup(pin, GPIO.OUT, initial=GPIO.LOW)
                initialized_pins.append(pin)

            # Forward: GPIO12 and GPIO22 active
            left_pwm = GPIO.PWM(LEFT_IN1, PWM_FREQ)
            right_pwm = GPIO.PWM(RIGHT_IN2, PWM_FREQ)

            left_pwm.start(0)
            right_pwm.start(0)

        print("Autonomous Transport Robot")
        print("Dual-ROI line following with diagnostics")

        if vision_only:
            print("VISION ONLY MODE - motors disabled")

        print(f"Starting in {START_DELAY:.0f} seconds...")
        print("Press Ctrl+C to stop")

        time.sleep(START_DELAY)
        camera = start_camera()
        warmup_end = time.monotonic() + CAMERA_WARMUP

        previous_error = None

        while True:
            timeout = STARTUP_TIMEOUT if first_frame else FRAME_TIMEOUT
            frame = read_frame(camera, timeout)

            if frame is None:
                stop_motors(left_pwm, right_pwm)
                stop_reason = "Camera stream interrupted or timed out"
                print(stop_reason, flush=True)
                break

            first_frame = False

            if time.monotonic() < warmup_end:
                continue

            vision_start = time.monotonic()
            gray = np.frombuffer(
                frame, dtype=np.uint8, count=Y_SIZE
            ).reshape(HEIGHT, WIDTH)

            near, near_mask, near_c = detect_line(
                gray, NEAR_ROI_TOP, NEAR_ROI_BOTTOM
            )
            far, far_mask, far_c = detect_line(
                gray, FAR_ROI_TOP, FAR_ROI_BOTTOM,
                reference_x=None if near is None else near[0]
            )

            now = time.monotonic()
            vision_ms = (now - vision_start) * 1000

            if first_sample_time is None:
                first_sample_time = now

            frame_number += 1
            dt = 0.0 if last_time is None else now - last_time
            last_time = now

            near_error = None if near is None else near[0] - CAMERA_CENTER
            far_error = None if far is None else far[0] - CAMERA_CENTER
            heading_error = None
            error = None
            correction = 0.0
            left_speed = right_speed = 0.0
            status = "VISION ONLY" if vision_only else "TRACKING"

            if near is None or far is None:
                status = "LINE LOST"
            else:
                heading_error = far[0] - near[0]
                error = round(near_error + HEADING_WEIGHT * heading_error)

                if abs(near_error) > MAX_SAFE_ERROR or abs(error) > MAX_SAFE_ERROR:
                    status = "SAFETY STOP"
                else:
                    control_dt = dt
                    if dt > 0.5:
                        integral = 0.0
                        control_dt = 0.0

                    if dt == 0.0:
                        previous_error = None

                    correction, derivative = pd_controller(
                        error,
                        previous_error
                    )

                    previous_error = error

                    correction *= STEERING_SIGN

                    left_speed = clamp(BASE_SPEED_LEFT + correction, 0, 100)
                    right_speed = clamp(BASE_SPEED_RIGHT - correction, 0, 100)

            failed = status in ("LINE LOST", "SAFETY STOP")

            if failed:
                stop_motors(left_pwm, right_pwm)
                integral = 0.0
                last_time = None
            elif not vision_only:
                set_motor_speeds(left_pwm, right_pwm, left_speed, right_speed)

            # Only copy small arrays into RAM while the robot is running.
            # PWM values are requested duty cycles; vision-only applies none.
            data = {
                "frame": frame_number,
                "time_s": round(now - first_sample_time, 4),
                "status": status,
                "x_near": None if near is None else near[0],
                "x_far": None if far is None else far[0],
                "near_error": near_error,
                "far_error": far_error,
                "heading_error": heading_error,
                "error": error,
                "correction": round(correction, 3),
                "left_pwm": round(left_speed, 3),
                "right_pwm": round(right_speed, 3),
                "dt_s": round(dt, 4),
                "vision_ms": round(vision_ms, 2)
            }

            debug_frames.append((
                data, gray.copy(), near, far,
                near_mask, far_mask, near_c, far_c
            ))

            if failed and not vision_only:
                stop_reason = f"{status} | Near: {near_error} | Error: {error}"
                print(stop_reason, flush=True)
                break

            if now - last_output >= LOG_INTERVAL:
                print(
                    f"{status} | Near: {near_error} | Heading: {heading_error} | "
                    f"Error: {error} | Correction: {correction:+.2f} | "
                    f"L: {left_speed:.1f}% | R: {right_speed:.1f}% | "
                    f"dt: {dt:.3f}s | Vision: {vision_ms:.1f}ms",
                    flush=True
                )
                last_output = now

    except KeyboardInterrupt:
        stop_reason = "Manual stop (Ctrl+C)"
        print("\nLine following interrupted.", flush=True)

    finally:
        stop_motors(left_pwm, right_pwm)

        if left_pwm is not None:
            left_pwm.stop()
        if right_pwm is not None:
            right_pwm.stop()

        for pin in initialized_pins:
            GPIO.output(pin, GPIO.LOW)

        if initialized_pins:
            GPIO.cleanup(initialized_pins)
            print("Motors stopped; GPIO cleaned up.", flush=True)

        if camera is not None:
            camera.terminate()
            camera.stdout.close()
            try:
                camera.wait(timeout=3)
            except subprocess.TimeoutExpired:
                camera.kill()
                camera.wait()
            print("Camera stopped.", flush=True)

        # No image conversion, drawing or disk writes before this point.
        try:
            save_debug_frames(debug_frames, stop_reason)
        except OSError as exc:
            print(f"Diagnostic save failed: {exc}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--vision-only", action="store_true",
        help="Disable motors and test line detection only."
    )
    args = parser.parse_args()
    main(vision_only=args.vision_only)
