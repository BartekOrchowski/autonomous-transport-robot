
import cv2
import numpy as np
import subprocess
import time
from pathlib import Path

# ==========================================
# 1. CAMERA CONFIGURATION
# ==========================================

WIDTH = 640
HEIGHT = 480
FPS = 5

Y_SIZE = WIDTH * HEIGHT
FRAME_SIZE = Y_SIZE * 3 // 2

# ==========================================
# 2. LINE DETECTION SETTINGS
# ==========================================

ROI_TOP = int(HEIGHT * 0.65)
ROI_BOTTOM = int(HEIGHT * 0.90)

MIN_AREA = 250
TOLERANCE = 20

# ==========================================
# 3. ARUCO DETECTOR
# ==========================================

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_6X6_50
)

parameters = cv2.aruco.DetectorParameters()

detector = cv2.aruco.ArucoDetector(
    dictionary, parameters
)

# ==========================================
# 4. OUTPUT FILES
# ==========================================

image_dir = Path(__file__).resolve().parent / "images"
image_dir.mkdir(exist_ok=True)

last_output = 0
last_preview = 0
previous_ids = None

# ==========================================
# 5. START CAMERA
# ==========================================

camera = subprocess.Popen(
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
    stdout=subprocess.PIPE
)

print("Integrated VisionSystem test started")
print("Press Ctrl+C to stop")

try:
    while True:

        # ==================================
        # 6. READ CAMERA FRAME
        # ==================================

        frame = camera.stdout.read(FRAME_SIZE)

        if len(frame) != FRAME_SIZE:
            print("Camera stream interrupted")
            break

        gray = np.frombuffer(
            frame, dtype=np.uint8, count=Y_SIZE
        ).reshape(HEIGHT, WIDTH)

        # ==================================
        # 7. ARUCO DETECTION
        # ==================================

        corners, ids, rejected = detector.detectMarkers(gray)

        if ids is not None:
            marker_ids = tuple(sorted(ids.flatten().tolist()))
        else:
            marker_ids = ()

        # ==================================
        # 8. LINE DETECTION
        # ==================================

        # Copy image so marker masking does not affect ArUco detection
        line_gray = gray.copy()

        # Ignore detected markers in line segmentation
        for marker_corners in corners:
            points = marker_corners.reshape(4, 2).astype(np.int32)
            cv2.fillConvexPoly(line_gray, points, 255)

        roi = line_gray[ROI_TOP:ROI_BOTTOM, :]

        blurred = cv2.GaussianBlur(roi, (5, 5), 0)

        _, mask = cv2.threshold(
            blurred,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        kernel = np.ones((3, 3), np.uint8)

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, kernel
        )

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        contours = [
            c for c in contours
            if cv2.contourArea(c) > MIN_AREA
        ]

        direction = "LINE LOST"
        error = None

        # ==================================
        # 9. PREPARE PREVIEW
        # ==================================

        preview = cv2.cvtColor(
            gray, cv2.COLOR_GRAY2BGR
        )

        camera_center = WIDTH // 2

        cv2.line(
            preview,
            (camera_center, 0),
            (camera_center, HEIGHT),
            (255, 0, 0), 2
        )

        cv2.rectangle(
            preview,
            (0, ROI_TOP),
            (WIDTH - 1, ROI_BOTTOM),
            (0, 255, 255), 2
        )

        # ==================================
        # 10. CALCULATE LINE ERROR
        # ==================================

        if contours:

            line = max(contours, key=cv2.contourArea)

            M = cv2.moments(line)

            if M["m00"] > 0:

                x_line = int(M["m10"] / M["m00"])
                y_line = int(M["m01"] / M["m00"]) + ROI_TOP

                error = x_line - camera_center

                if error < -TOLERANCE:
                    direction = "LEFT"

                elif error > TOLERANCE:
                    direction = "RIGHT"

                else:
                    direction = "STRAIGHT"

                shifted_line = line.copy()
                shifted_line[:, :, 1] += ROI_TOP

                cv2.drawContours(
                    preview, [shifted_line], -1,
                    (0, 255, 0), 2
                )

                cv2.circle(
                    preview,
                    (x_line, y_line),
                    6, (0, 0, 255), -1
                )

        # ==================================
        # 11. DRAW ARUCO MARKERS
        # ==================================

        if ids is not None:
            cv2.aruco.drawDetectedMarkers(
                preview, corners, ids
            )

        # ==================================
        # 12. OUTPUT RESULTS
        # ==================================

        now = time.monotonic()

        if marker_ids != previous_ids:
            print(f"ArUco changed: {marker_ids}", flush=True)
            previous_ids = marker_ids

        if now - last_output >= 1:

            error_text = (
                f"{error:+d} px"
                if error is not None else "N/A"
            )

            print(
                f"LINE: {direction} | "
                f"ERROR: {error_text} | "
                f"ARUCO: {marker_ids}",
                flush=True
            )

            last_output = now

        if now - last_preview >= 2:

            error_text = (
                f"{error:+d} px"
                if error is not None else "N/A"
            )

            cv2.putText(
                preview,
                f"LINE: {direction} | ERROR: {error_text}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 255, 0), 2
            )

            cv2.putText(
                preview,
                f"ARUCO: {marker_ids}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 255, 255), 2
            )

            cv2.imwrite(
                str(image_dir / "vision_preview.jpg"),
                preview
            )

            cv2.imwrite(
                str(image_dir / "vision_mask.jpg"),
                mask
            )

            last_preview = now

except KeyboardInterrupt:
    print("\nVisionSystem test stopped")

finally:
    camera.terminate()
    camera.stdout.close()

    try:
        camera.wait(timeout=3)
    except subprocess.TimeoutExpired:
        camera.kill()
        camera.wait()

    print("Camera released")
