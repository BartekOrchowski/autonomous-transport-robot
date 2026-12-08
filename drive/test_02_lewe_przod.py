
import time
import RPi.GPIO as GPIO

# Lewe kolo - przod
# DRV8833 IN3 -> GPIO12

GPIO.setmode(GPIO.BCM)
pwm = None

try:
    GPIO.setup((13, 22, 12, 27), GPIO.OUT, initial=GPIO.LOW)

    pwm = GPIO.PWM(12, 200)
    pwm.start(0)

    print("Lewe kolo - PRZOD", flush=True)
    time.sleep(2)

    pwm.ChangeDutyCycle(25)
    time.sleep(1)

finally:
    if pwm is not None:
        pwm.ChangeDutyCycle(0)
        pwm.stop()
    GPIO.cleanup()
    print("STOP", flush=True)
