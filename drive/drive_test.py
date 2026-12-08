"""Autonomous Transport Robot: two-motor DRV8833 drive test.

Sequence: forward, backward, rotate right, rotate left.
GPIO numbering: BCM, based on the verified Raspberry Pi 40-pin header.
Run with wheels lifted off the floor for the first check.
"""

import time
import RPi.GPIO as GPIO

# Raspberry Pi Zero W -> DRV8833 (BCM / physical pin)
PWM_M1 = 12  # physical 32 - red
IN_M1 = 27   # physical 13 - green
PWM_M2 = 13  # physical 33 - orange
IN_M2 = 22   # physical 15 - blue

# Assumption: M1 = left wheel, M2 = right wheel.
# If a wheel runs backwards, change its polarity to -1.
M1_FORWARD = 1
M2_FORWARD = 1

SPEED = 40        # percentage, start gently
PWM_FREQ = 200    # Hz, software PWM via RPi.GPIO
MOVE_TIME = 10.0   # seconds per movement
PAUSE_TIME = 3.0  # seconds between movements

MOTOR_PINS = (PWM_M1, IN_M1, PWM_M2, IN_M2)
controllers = {}


def stop_motors():
    """Coast both motors by setting all DRV8833 inputs LOW."""
    for controller in controllers.values():
        controller.ChangeDutyCycle(0)


def set_motor(pin_a, pin_b, direction):
    """Direction: +1, -1 or 0; PWM applied to one DRV8833 input."""
    if direction > 0:
        controllers[pin_a].ChangeDutyCycle(SPEED)
        controllers[pin_b].ChangeDutyCycle(0)
    elif direction < 0:
        controllers[pin_a].ChangeDutyCycle(0)
        controllers[pin_b].ChangeDutyCycle(SPEED)
    else:
        controllers[pin_a].ChangeDutyCycle(0)
        controllers[pin_b].ChangeDutyCycle(0)


def drive(left, right):
    # Break before reversing or switching direction.
    stop_motors()
    time.sleep(5)
    set_motor(PWM_M1, IN_M1, left * M1_FORWARD)
    set_motor(PWM_M2, IN_M2, right * M2_FORWARD)


def main():
    GPIO.setmode(GPIO.BCM)
    initialized_pins = []

    try:
        for pin in MOTOR_PINS:
            GPIO.setup(pin, GPIO.OUT, initial=GPIO.LOW)
            initialized_pins.append(pin)
            controller = GPIO.PWM(pin, PWM_FREQ)
            controller.start(0)
            controllers[pin] = controller

        sequence = (
            ("FORWARD", 1, -1),
            ("BACKWARD", -1, 1),
            # ("TURN RIGHT", 1, -1),
            # ("TURN LEFT", -1, 1),
        )

        print("DRV8833 drive test. Lift the wheels off the floor.", flush=True)
        print("Starting in 5 seconds. Ctrl+C = stop.", flush=True)
        time.sleep(5)

        for label, left, right in sequence:
            print(f"{label}: {MOVE_TIME:.0f} seconds", flush=True)
            drive(left, right)
            time.sleep(MOVE_TIME)
            stop_motors()
            print("STOP", flush=True)
            time.sleep(PAUSE_TIME)

        print("Drive test completed.", flush=True)
    except KeyboardInterrupt:
        print("\nTest interrupted.", flush=True)
    finally:
        stop_motors()
        for controller in controllers.values():
            controller.stop()
        for pin in initialized_pins:
            GPIO.output(pin, GPIO.LOW)
        GPIO.cleanup()
        print("Motors stopped; GPIO cleaned up.", flush=True)


if __name__ == "__main__":
    main()
