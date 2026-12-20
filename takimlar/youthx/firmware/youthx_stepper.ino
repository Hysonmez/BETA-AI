// Arduino Uno/Nano reference for an external step/dir driver.
// Normally closed E-stop input to GND. Cut the driver's power/enable in hardware.
#include <Arduino.h>
#include <stdlib.h>

const uint8_t STEP_PIN = 9, DIR_PIN = 8, ENABLE_PIN = 7;
const uint8_t ENC_A = 2, ENC_B = 3, ESTOP_PIN = 4;
const unsigned long WATCHDOG_MS = 180;
const unsigned int MAX_STEPS_PER_SEC = 4000;
const unsigned long PULSE_US = 5;
volatile long ticks = 0;
volatile uint8_t previousEncoder;
unsigned long lastCommand, stepStart, stepStopped;
unsigned int speedHz = 0;
bool pulseHigh = false;
bool enabled = false;
bool emergencyLatched = true;
char line[16];
uint8_t used = 0;
bool lineTooLong = false;

void onEncoder() {
  static const int8_t quadrature[16] = {0, 1, -1, 0, -1, 0, 0, 1,
                                       1, 0, 0, -1, 0, -1, 1, 0};
  uint8_t now = (digitalRead(ENC_A) << 1) | digitalRead(ENC_B);
  ticks += quadrature[(previousEncoder << 2) | now];
  previousEncoder = now;
}

void stopMotor() {
  speedHz = 0;
  digitalWrite(ENABLE_PIN, HIGH);
  digitalWrite(STEP_PIN, LOW);
  pulseHigh = false;
  enabled = false;
}

void command() {
  char *end = nullptr;
  if (used < 3 || line[0] != 'V' || line[1] != ' ') {
    stopMotor();
    return;
  }
  long requested = strtol(line + 2, &end, 10);
  if (end == line + 2 || *end || requested < 0 || requested > MAX_STEPS_PER_SEC) {
    stopMotor();
    return;
  }
  bool emergency = digitalRead(ESTOP_PIN) == HIGH;
  lastCommand = millis();
  if (emergency) emergencyLatched = true;
  if (!emergency && requested == 0) emergencyLatched = false;
  if (emergencyLatched || requested == 0) {
    stopMotor();
  } else {
    speedHz = (unsigned int)requested;
    if (!enabled) {
      digitalWrite(ENABLE_PIN, LOW);
      stepStart = micros();
      stepStopped = stepStart;
      enabled = true;
    }
  }
  noInterrupts();
  long position = ticks;
  interrupts();
  Serial.print(F("S "));
  Serial.print(position);
  Serial.print(' ');
  Serial.println(emergencyLatched ? 1 : 0);
}

void setup() {
  digitalWrite(ENABLE_PIN, HIGH);
  pinMode(ENABLE_PIN, OUTPUT);
  pinMode(STEP_PIN, OUTPUT);
  pinMode(DIR_PIN, OUTPUT);
  digitalWrite(DIR_PIN, HIGH);
  pinMode(ESTOP_PIN, INPUT_PULLUP);
  pinMode(ENC_A, INPUT_PULLUP);
  pinMode(ENC_B, INPUT_PULLUP);
  previousEncoder = (digitalRead(ENC_A) << 1) | digitalRead(ENC_B);
  attachInterrupt(digitalPinToInterrupt(ENC_A), onEncoder, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC_B), onEncoder, CHANGE);
  stopMotor();
  Serial.begin(115200);
}

void loop() {
  if (digitalRead(ESTOP_PIN) == HIGH) emergencyLatched = true;
  if (emergencyLatched || millis() - lastCommand >= WATCHDOG_MS) {
    if (enabled) stopMotor();
  }
  unsigned long now = micros();
  if (pulseHigh && now - stepStart >= PULSE_US) {
    digitalWrite(STEP_PIN, LOW);
    stepStopped = now;
    pulseHigh = false;
  } else if (enabled && !pulseHigh && now - stepStopped >= PULSE_US &&
             now - stepStart >= 1000000UL / speedHz) {
    digitalWrite(STEP_PIN, HIGH);
    stepStart = now;
    pulseHigh = true;
  }
  if (!Serial.available()) return;
  char c = Serial.read();
  if (c == '\n') {
    if (!lineTooLong) {
      line[used] = '\0';
      command();
    }
    used = 0;
    lineTooLong = false;
  } else if (used < sizeof(line) - 1) {
    line[used++] = c;
  } else {
    lineTooLong = true;
    stopMotor();
  }
}
