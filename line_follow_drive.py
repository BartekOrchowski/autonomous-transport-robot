"""Autonomous Transport Robot: Dual-ROI line following."""

import cv2
import numpy as np
import RPi.GPIO as GPIO
import subprocess
import time
import os
import select
import argparse

# Limit OpenCV overhead on a single-core Raspberry Pi Zero W
cv2.setNumThreads(1)


# ============================================================
# CAMERA SETTINGS
# ============================================================

WIDTH = 320
HEIGHT = 240
FPS = 10

Y_SIZE = WIDTH * HEIGHT
FRAME_SIZE = Y_SIZE * 3 // 2

CAMERA_CENTER = WIDTH // 2

FRAME_TIMEOUT = 0.8
STARTUP_TIMEOUT = 8.0

CAMERA_WARMUP = 2.0

# ============================================================
# LINE DETECTION SETTINGS
# ============================================================

# Near ROI - lateral position
NEAR_ROI_TOP = int(HEIGHT * 0.75)
NEAR_ROI_BOTTOM = int(HEIGHT * 0.875)

# Far ROI - heading estimation
FAR_ROI_TOP = int(HEIGHT * 0.45)
FAR_ROI_BOTTOM = int(HEIGHT * 0.575)

MIN_AREA = 30

KERNEL = np.ones((3, 3), np.uint8)

HEADING_WEIGHT = 0.6


# ============================================================
# DRV8833 PIN CONFIGURATION
# ============================================================

LEFT_IN1 = 12
LEFT_IN2 = 27

RIGHT_IN1 = 13
RIGHT_IN2 = 22

MOTOR_PINS = (
    LEFT_IN1,
    LEFT_IN2,
    RIGHT_IN1,
    RIGHT_IN2
)

PWM_FREQ = 200


# ============================================================
# CONTROLLER SETTINGS
# ============================================================

BASE_SPEED_LEFT = 30.0
BASE_SPEED_RIGHT = 26.0

KP = 0.10
KI = 0.0

MAX_CORRECTION = 16.0
INTEGRAL_LIMIT = 5.0

MAX_SAFE_ERROR = 500

START_DELAY = 5.0
LOG_INTERVAL = 0.5


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def clamp(value, minimum, maximum):
    """Limit a value to the specified range."""

    return max(minimum, min(value, maximum))


# ============================================================
# MOTOR CONTROL
# ============================================================

def set_motor_speeds(left_pwm, right_pwm, left, right):
    """Set independent forward motor duty cycles."""

    left = clamp(left, 0, 100)
    right = clamp(right, 0, 100)

    if left_pwm is not None:
        left_pwm.ChangeDutyCycle(left)

    if right_pwm is not None:
        right_pwm.ChangeDutyCycle(right)


def stop_motors(left_pwm, right_pwm):
    """Stop both motors in coast mode."""

    if left_pwm is not None:
        left_pwm.ChangeDutyCycle(0)

    if right_pwm is not None:
        right_pwm.ChangeDutyCycle(0)


# ============================================================
# CAMERA
# ============================================================

def start_camera():
    """Start the camera in YUV420 streaming mode."""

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
    """Read one complete camera frame with a timeout."""

    frame = bytearray()

    fd = camera.stdout.fileno()

    deadline = time.monotonic() + timeout

    while len(frame) < FRAME_SIZE:

        remaining = deadline - time.monotonic()

        if remaining <= 0:
            return None

        readable, _, _ = select.select(
            [fd], [], [], remaining
        )

        if not readable:
            return None

        chunk = os.read(
            fd,
            FRAME_SIZE - len(frame)
        )

        if not chunk:
            return None

        frame.extend(chunk)

    return frame


# ============================================================
# LINE DETECTION
# ============================================================

def detect_line(gray, roi_top, roi_bottom):
    """Return line centroid inside the selected ROI."""

    # Select region of interest
    roi = gray[roi_top:roi_bottom, :]

    # Reduce image noise
    blurred = cv2.GaussianBlur(
        roi,
        (5, 5),
        0
    )

    # Separate dark line from light background
    _, mask = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Remove small noise
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        KERNEL
    )

    # Find contours
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Ignore small contours
    contours = [
        contour for contour in contours
        if cv2.contourArea(contour) > MIN_AREA
    ]

    if not contours:
        return None

    # Select largest contour
    line = max(
        contours,
        key=cv2.contourArea
    )

    # Calculate centroid
    moments = cv2.moments(line)

    if moments["m00"] <= 0:
        return None

    x_line = int(
        moments["m10"] / moments["m00"]
    )

    return x_line


# ============================================================
# PI CONTROLLER
# ============================================================

def pi_controller(error, integral, dt):
    """Calculate steering correction with anti-windup."""

    proportional = KP * error

    candidate_integral = clamp(
        integral + KI * error * dt,
        -INTEGRAL_LIMIT,
        INTEGRAL_LIMIT
    )

    candidate_output = proportional + candidate_integral

    # Prevent integration further into saturation
    if candidate_output > MAX_CORRECTION and error > 0:
        pass

    elif candidate_output < -MAX_CORRECTION and error < 0:
        pass

    else:
        integral = candidate_integral

    correction = clamp(
        proportional + integral,
        -MAX_CORRECTION,
        MAX_CORRECTION
    )

    return correction, integral


# ============================================================
# MAIN CONTROL LOOP
# ============================================================

def main(vision_only=False):

    camera = None

    left_pwm = None
    right_pwm = None

    initialized_pins = []

    integral = 0.0

    last_time = None
    last_output = 0.0

    first_frame = True

    try:

        # ----------------------------------------------------
        # Initialize motor controller
        # ----------------------------------------------------

        if not vision_only:

            GPIO.setmode(GPIO.BCM)

            for pin in MOTOR_PINS:

                GPIO.setup(
                    pin,
                    GPIO.OUT,
                    initial=GPIO.LOW
                )

                initialized_pins.append(pin)

            # Forward direction:
            # Left:  GPIO12 PWM, GPIO27 LOW
            # Right: GPIO22 PWM, GPIO13 LOW

            left_pwm = GPIO.PWM(
                LEFT_IN1,
                PWM_FREQ
            )

            right_pwm = GPIO.PWM(
                RIGHT_IN2,
                PWM_FREQ
            )

            left_pwm.start(0)
            right_pwm.start(0)

        print("Autonomous Transport Robot")
        print("Dual-ROI line following test")

        if vision_only:
            print("VISION ONLY MODE - motors disabled")

        print(f"Starting in {START_DELAY:.0f} seconds...")
        print("Press Ctrl+C to stop")

        time.sleep(START_DELAY)

        camera = start_camera()
        warmup_end = time.monotonic() + CAMERA_WARMUP

        # ----------------------------------------------------
        # Main loop
        # ----------------------------------------------------

        while True:

            # 1. Read camera frame

            timeout = (
                STARTUP_TIMEOUT if first_frame
                else FRAME_TIMEOUT
            )

            frame = read_frame(camera, timeout)

            if frame is None:

                stop_motors(left_pwm, right_pwm)

                print(
                    "Camera stream interrupted or timed out.",
                    flush=True
                )

                break

            first_frame = False

            # Discard frames during camera warm-up
            if time.monotonic() < warmup_end:
                continue

            # 2. Extract grayscale image

            vision_start = time.monotonic()

            gray = np.frombuffer(
                frame,
                dtype=np.uint8,
                count=Y_SIZE
            ).reshape(HEIGHT, WIDTH)

            # 3. Detect line in near ROI

            x_near = detect_line(
                gray,
                NEAR_ROI_TOP,
                NEAR_ROI_BOTTOM
            )

            # 4. Detect line in far ROI

            x_far = detect_line(
                gray,
                FAR_ROI_TOP,
                FAR_ROI_BOTTOM
            )

            now = time.monotonic()

            vision_time_ms = (
                now - vision_start
            ) * 1000

            # 5. Handle line loss

            if x_near is None or x_far is None:

                stop_motors(left_pwm, right_pwm)

                integral = 0.0
                last_time = None

                if vision_only:

                    if now - last_output >= LOG_INTERVAL:

                        print(
                            f"LINE LOST | "
                            f"Near: {x_near} | "
                            f"Far: {x_far}",
                            flush=True
                        )

                        last_output = now

                    continue

                print(
                    f"LINE LOST | "
                    f"Near: {x_near} | "
                    f"Far: {x_far} | "
                    f"MOTORS STOPPED",
                    flush=True
                )

                break

            # 6. Calculate lateral and heading errors

            near_error = x_near - CAMERA_CENTER

            heading_error = x_far - x_near

            error = round(
                near_error
                + HEADING_WEIGHT * heading_error
            )

            # 7. Safety check

            if (
                abs(near_error) > MAX_SAFE_ERROR
                or abs(error) > MAX_SAFE_ERROR
            ):

                stop_motors(left_pwm, right_pwm)

                integral = 0.0
                last_time = None

                if vision_only:

                    if now - last_output >= LOG_INTERVAL:

                        print(
                            f"ERROR OUT OF RANGE | "
                            f"Near: {near_error:+d} | "
                            f"Combined: {error:+d}",
                            flush=True
                        )

                        last_output = now

                    continue

                print(
                    f"SAFETY STOP | "
                    f"Near: {near_error:+d} px | "
                    f"Combined: {error:+d} px",
                    flush=True
                )

                break

            # 8. Calculate control loop time

            if last_time is None:

                dt = 0.0

            else:

                dt = now - last_time

            last_time = now

            # Reset integral after an unusually long delay

            if dt > 0.5:

                integral = 0.0
                dt = 0.0

            # 9. Calculate steering correction

            correction, integral = pi_controller(
                error,
                integral,
                dt
            )

            # 10. Calculate motor duty cycles

            left_speed = clamp(
                BASE_SPEED_LEFT + correction,
                0,
                100
            )

            right_speed = clamp(
                BASE_SPEED_RIGHT - correction,
                0,
                100
            )

            # 11. Update motors

            if not vision_only:

                set_motor_speeds(
                    left_pwm,
                    right_pwm,
                    left_speed,
                    right_speed
                )

            # 12. Diagnostic output

            if now - last_output >= LOG_INTERVAL:

                print(
                    f"Near: {near_error:+4d} | "
                    f"Heading: {heading_error:+4d} | "
                    f"Error: {error:+4d} | "
                    f"P: {KP * error:+6.2f} | "
                    f"I: {integral:+5.2f} | "
                    f"Correction: {correction:+6.2f} | "
                    f"L: {left_speed:5.1f}% | "
                    f"R: {right_speed:5.1f}% | "
                    f"dt: {dt:.3f}s | "
                    f"Vision: {vision_time_ms:.1f}ms",
                    flush=True
                )

                last_output = now

    except KeyboardInterrupt:

        print("\nLine following interrupted.")

    finally:

        # Stop motors before shutting down camera

        stop_motors(left_pwm, right_pwm)

        if left_pwm is not None:
            left_pwm.stop()

        if right_pwm is not None:
            right_pwm.stop()

        for pin in initialized_pins:
            GPIO.output(pin, GPIO.LOW)

        if initialized_pins:

            GPIO.cleanup(initialized_pins)

            print("Motors stopped.")
            print("GPIO cleaned up.")

        # Stop camera

        if camera is not None:

            camera.terminate()
            camera.stdout.close()

            try:

                camera.wait(timeout=3)

            except subprocess.TimeoutExpired:

                camera.kill()
                camera.wait()

            print("Camera stopped.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--vision-only",
        action="store_true",
        help="Disable motors and test line detection only."
    )

    args = parser.parse_args()

    main(vision_only=args.vision_only)