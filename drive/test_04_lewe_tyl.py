
import time
import RPi.GPIO as GPIO

# Lewe kolo - tyl
# DRV8833 IN4 -> GPIO27

GPIO.setmode(GPIO.BCM)
pwm = None

try:
    GPIO.setup((13, 22, 12, 27), GPIO.OUT, initial=GPIO.LOW)

    pwm = GPIO.PWM(27, 200)
    pwm.start(0)

    print("Lewe kolo - TYL", flush=True)
    time.sleep(2)

    pwm.ChangeDutyCycle(25)
    time.sleep(1)

finally:
    if pwm is not None:
        pwm.ChangeDutyCycle(0)
        pwm.stop()
    GPIO.cleanup()
    print("STOP", flush=True)
