#include <Servo.h>

const int GREEN_LED_PIN = 9;
const int BUZZER_PIN    = 8;
const int SERVO_PIN     = 10;

const int SERVO_HOME_ANGLE = 0;   // Original resting position
const int SERVO_OPEN_ANGLE = 90;  // Up 90 degrees for known person
const unsigned long BUZZER_DURATION_MS = 5000;

Servo gateServo;
unsigned long buzzerOffAt = 0;
bool buzzerRunning = false;
bool alertActive   = false;
int  servoAngle    = SERVO_HOME_ANGLE;

void moveServoIfNeeded(int targetAngle) {
  if (servoAngle != targetAngle) {
    gateServo.write(targetAngle);
    servoAngle = targetAngle;
  }
}

void triggerBuzzerOnce() {
  // Starts 5s buzzer only once per alert so it strictly goes silent after 5s
  if (!alertActive) {
    digitalWrite(BUZZER_PIN, HIGH);
    buzzerOffAt = millis() + BUZZER_DURATION_MS;
    buzzerRunning = true;
    alertActive = true;
  }
}

void stopBuzzer() {
  digitalWrite(BUZZER_PIN, LOW);
  buzzerRunning = false;
  alertActive = false;
}

void handleCommand(char cmd) {
  if (cmd == '0') {
    // No one in frame: LED off, buzzer off, servo returns to original 0 deg
    digitalWrite(GREEN_LED_PIN, LOW);
    stopBuzzer();
    moveServoIfNeeded(SERVO_HOME_ANGLE);
    Serial.println("0");
  }
  else if (cmd == '1') {
    // Known person ONLY: green LED ON, buzzer off, servo goes UP to 90 deg
    digitalWrite(GREEN_LED_PIN, HIGH);
    stopBuzzer();
    moveServoIfNeeded(SERVO_OPEN_ANGLE);
    Serial.println("1");
  }
  else if (cmd == '2') {
    // Unknown person OR animal: green LED OFF, buzzer ON for 5s, servo DOES NOT MOVE
    digitalWrite(GREEN_LED_PIN, LOW);
    triggerBuzzerOnce();
    Serial.println("2");
  }
  else if (cmd == '3') {
    // Both known AND (unknown person or animal): green LED ON, buzzer ON for 5s, servo DOES NOT MOVE
    digitalWrite(GREEN_LED_PIN, HIGH);
    triggerBuzzerOnce();
    Serial.println("3");
  }
}

void setup() {
  pinMode(GREEN_LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(GREEN_LED_PIN, LOW);
  digitalWrite(BUZZER_PIN, LOW);

  gateServo.attach(SERVO_PIN);
  gateServo.write(SERVO_HOME_ANGLE);

  Serial.begin(9600);
}

void loop() {
  while (Serial.available() > 0) {
    char ch = Serial.read();
    if (ch >= '0' && ch <= '3') {
      handleCommand(ch);
    }
  }

  // Go silent automatically after 5 seconds (keeps alertActive true until clear)
  if (buzzerRunning && (long)(millis() - buzzerOffAt) >= 0) {
    digitalWrite(BUZZER_PIN, LOW);
    buzzerRunning = false;
  }
}
