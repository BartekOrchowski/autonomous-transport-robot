
import RPi.GPIO as GPIO
import time

# =========================
# CONFIGURATION
# =========================

SERVO_PIN = 23
PWM_FREQ = 50

# Initial safe positions - calibrate later
HOME_US = 1200
DROP_US = 1800

MOVE_TIME = 0.8
HOME_TIME = 6.0
DROP_TIME = 1.0

TEST_CYCLES = 3


# =========================
# SERVO CONTROL
# =========================

def pulse_to_duty(pulse_us):
    return pulse_us / 20000 * 100


def set_servo_position(pwm, pulse_us, name):
    print(f"Moving servo to {name}: {pulse_us} us")

    # Generate PWM pulses
    duty = pulse_to_duty(pulse_us)
    pwm.ChangeDutyCycle(duty)

    # Allow servo to reach position
    time.sleep(MOVE_TIME)

    # Disable pulses to reduce jitter
    pwm.ChangeDutyCycle(0)


# =========================
# MAIN PROGRAM
# =========================

def main():
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(SERVO_PIN, GPIO.OUT, initial=GPIO.LOW)

    pwm = GPIO.PWM(SERVO_PIN, PWM_FREQ)

    try:
        pwm.start(0)

        print("SG92R - HOME / DROP test")

        # Initial HOME position
        set_servo_position(pwm, HOME_US, "HOME")
        time.sleep(HOME_TIME)

        for cycle in range(TEST_CYCLES):
            print(f"\nCycle {cycle + 1}")

            # Drop package
            set_servo_position(pwm, DROP_US, "DROP")
            time.sleep(DROP_TIME)

            # Return to home position
            set_servo_position(pwm, HOME_US, "HOME")
            time.sleep(HOME_TIME)

        print("\nTest completed.")

    except KeyboardInterrupt:
        print("Test interrupted.")

    finally:
        pwm.stop()
        GPIO.cleanup()
        print("GPIO cleanup completed.")


if __name__ == "__main__":
    main()
