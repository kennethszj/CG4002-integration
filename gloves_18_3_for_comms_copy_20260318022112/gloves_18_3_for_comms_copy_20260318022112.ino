#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Wire.h>
#include <WiFi.h>
#include <ArduinoJson.h>
#include <WiFiClientSecure.h>
#include <math.h>

// ===================================================
// ===== COMMS VARIABLES =====
// ===================================================
const char* WIFI_SSID = "Kenneths25+";
const char* WIFI_PASS = "12345678";

const char* LAPTOP_IP   = "10.133.249.131";

const uint16_t LAPTOP_PORT = 9000;

static const uint8_t DEVICE_ID = 1; // device 1 = hand

WiFiClientSecure tcpClient;
String rxBuffer;

static bool tcpConnected     = false;
static bool streamingEnabled = false;

// ===================================================
// ===== KALMAN FILTER STRUCT =====
// ===================================================
struct KalmanFilter {
  float Q_angle;
  float Q_bias;
  float R_measure;
  float angle;
  float bias;
  float rate;
  float P[2][2];

  KalmanFilter() {
    Q_angle   = 0.001f;
    Q_bias    = 0.003f;
    R_measure = 0.03f;
    angle     = 0.0f;
    bias      = 0.0f;
    rate      = 0.0f;
    P[0][0]   = 0.0f; P[0][1] = 0.0f;
    P[1][0]   = 0.0f; P[1][1] = 0.0f;
  }

  float update(float newAngle, float newRate, float dt) {
    rate   = newRate - bias;
    angle += dt * rate;

    P[0][0] += dt * (dt * P[1][1] - P[0][1] - P[1][0] + Q_angle);
    P[0][1] -= dt * P[1][1];
    P[1][0] -= dt * P[1][1];
    P[1][1] += Q_bias * dt;

    float S    = P[0][0] + R_measure;
    float K[2];
    K[0] = P[0][0] / S;
    K[1] = P[1][0] / S;

    float y = newAngle - angle;
    angle  += K[0] * y;
    bias   += K[1] * y;

    float P00_temp = P[0][0];
    float P01_temp = P[0][1];
    P[0][0] -= K[0] * P00_temp;
    P[0][1] -= K[0] * P01_temp;
    P[1][0] -= K[1] * P00_temp;
    P[1][1] -= K[1] * P01_temp;

    return angle;
  }
};

KalmanFilter kalmanPitch;
KalmanFilter kalmanRoll;

// ===================================================
// ===== HARDWARE =====
// ===================================================
Adafruit_MPU6050 mpu;

const int FSR_PIN    = 34;
const int HALL_PIN   = 25;
const int HAPTIC_PIN = 2;

// ===================================================
// ===== CALIBRATION OFFSETS (all dynamic) =====
// ===================================================
float axOffset    = 0.0f;
float ayOffset    = 0.0f;
float azOffset    = 0.0f;
float gxOffset    = 0.0f;
float gyOffset    = 0.0f;
float gzOffset    = 0.0f;
float pitchOffset = 0.0f;
float rollOffset  = 0.0f;

// ===================================================
// ===== SAMPLING RATES =====
// ===================================================
const unsigned long IMU_INTERVAL_MS = 10;   // 100 Hz
unsigned long lastImuMs = 0;
unsigned long lastImuSampleTime = 0;

const unsigned long FSR_INTERVAL_MS = 20;   // 50 Hz
unsigned long lastFsrMs = 0;
int fsrValue = 0;

// ===================================================
// ===== HALL DEBOUNCE =====
// ===================================================
int  hallStableState   = 0;
int  hallLastRaw       = 0;
unsigned long hallLastChangeMs = 0;
const unsigned long HALL_DEBOUNCE_MS = 30;

// ===================================================
// ===== RETRY TIMING =====
// ===================================================
const unsigned long WIFI_RETRY_MS = 3000;
unsigned long lastWifiTry = 0;

const unsigned long TCP_RETRY_MS = 1000;
unsigned long lastTcpTry = 0;

// ===================================================
// ===== HAPTIC (non-blocking) =====
// ===================================================
bool          hapticActive  = false;
unsigned long hapticStartMs = 0;
unsigned long hapticDurMs   = 0;

void triggerHapticNB(uint16_t ms) {
  digitalWrite(HAPTIC_PIN, HIGH);
  hapticActive  = true;
  hapticStartMs = millis();
  hapticDurMs   = ms;
}

void handleHaptic() {
  if (hapticActive && (millis() - hapticStartMs >= hapticDurMs)) {
    digitalWrite(HAPTIC_PIN, LOW);
    hapticActive = false;
  }
}

// kept for HAPTIC command compatibility (blocking, short duration only)
void triggerHaptic(uint16_t ms) {
  digitalWrite(HAPTIC_PIN, HIGH);
  delay(ms);
  digitalWrite(HAPTIC_PIN, LOW);
}

// ===================================================
// ===== HELPERS =====
// ===================================================
static inline int16_t to_i16_scaled(float v, float scale, float minV, float maxV) {
  if (v < minV) v = minV;
  if (v > maxV) v = maxV;
  long out = lroundf(v * scale);
  if (out < -32768) out = -32768;
  if (out >  32767) out =  32767;
  return (int16_t)out;
}

int readHallDebounced() {
  int raw = digitalRead(HALL_PIN);
  if (raw != hallLastRaw) {
    hallLastRaw      = raw;
    hallLastChangeMs = millis();
  }
  if (millis() - hallLastChangeMs >= HALL_DEBOUNCE_MS) {
    hallStableState = raw;
  }
  return hallStableState;
}

// ===================================================
// ===== JSON / TCP HELPERS =====
// ===================================================
void sendJsonLine(const JsonDocument& doc) {
  String line;
  serializeJson(doc, line);
  tcpClient.print(line);
  tcpClient.print("\n");
}

void sendHello() {
  StaticJsonDocument<128> doc;
  doc["type"]      = "hello";
  doc["device_id"] = DEVICE_ID;
  doc["time_ms"]   = millis();
  doc["role"]      = "hand";
  sendJsonLine(doc);
}

void sendAck(const char* what) {
  StaticJsonDocument<128> doc;
  doc["type"]      = "ack";
  doc["device_id"] = DEVICE_ID;
  doc["time_ms"]   = millis();
  doc["ack"]       = what;
  sendJsonLine(doc);
}

void sendDataPacket(
  uint32_t t_ms,
  float ax,  float ay,  float az,
  float gx,  float gy,  float gz,
  float pitch, float roll,
  uint16_t fsr_raw, uint8_t hall)
{
  if (!tcpConnected) return;

  int16_t ax_i = to_i16_scaled(ax,    1000.0f, -20.0f,  20.0f);
  int16_t ay_i = to_i16_scaled(ay,    1000.0f, -20.0f,  20.0f);
  int16_t az_i = to_i16_scaled(az,    1000.0f, -20.0f,  20.0f);
  int16_t gx_i = to_i16_scaled(gx,    1000.0f, -30.0f,  30.0f);
  int16_t gy_i = to_i16_scaled(gy,    1000.0f, -30.0f,  30.0f);
  int16_t gz_i = to_i16_scaled(gz,    1000.0f, -30.0f,  30.0f);

  // pitch/roll scaled to 0.01 deg resolution, clamped to +/-180 deg
  int16_t pitch_i = to_i16_scaled(pitch, 100.0f, -180.0f, 180.0f);
  int16_t roll_i  = to_i16_scaled(roll,  100.0f, -180.0f, 180.0f);

  uint8_t fsr8 = (uint8_t)min(255, (int)(fsr_raw >> 4));

  StaticJsonDocument<320> doc;
  doc["type"]      = "data";
  doc["device_id"] = DEVICE_ID;
  doc["time_ms"]   = t_ms;
  doc["ax"]        = ax_i;    doc["ay"] = ay_i;    doc["az"] = az_i;
  doc["gx"]        = gx_i;    doc["gy"] = gy_i;    doc["gz"] = gz_i;
  doc["pitch"]     = pitch_i;
  doc["roll"]      = roll_i;
  doc["fsr"]       = fsr8;
  doc["hall"]      = hall;

  sendJsonLine(doc);
}

// ===================================================
// ===== CALIBRATION ROUTINE (ALL 8 ON TABLE) =====
// ===================================================
void runCalibration() {

  const int CAL_SAMPLES = 200;

  // ── PHASE 1: Hardware Axis Offsets ──────────────
  delay(4000);

  float axSum = 0, aySum = 0, azSum = 0;
  float gxSum = 0, gySum = 0, gzSum = 0;

  for (int i = 0; i < CAL_SAMPLES; i++) {
    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp);

    axSum += a.acceleration.x;
    aySum += a.acceleration.y;
    azSum += a.acceleration.z;
    gxSum += g.gyro.x;
    gySum += g.gyro.y;
    gzSum += g.gyro.z;

    delay(10);
  }

  axOffset = axSum / CAL_SAMPLES;
  ayOffset = aySum / CAL_SAMPLES;
  azOffset = (azSum / CAL_SAMPLES) - 9.81f;  // remove gravity from Z
  gxOffset = gxSum / CAL_SAMPLES;
  gyOffset = gySum / CAL_SAMPLES;
  gzOffset = gzSum / CAL_SAMPLES;

  // ── PHASE 2: Pitch & Roll Zero (still on table) ──
  delay(3000);

  float pSum = 0, rSum = 0;

  for (int i = 0; i < CAL_SAMPLES; i++) {
    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp);

    float ax = a.acceleration.x - axOffset;
    float ay = a.acceleration.y - ayOffset;
    float az = a.acceleration.z - azOffset;

    pSum += atan2(ay, sqrt(ax * ax + az * az)) * 180.0f / M_PI;
    rSum += atan2(-ax, az) * 180.0f / M_PI;

    delay(10);
  }

  pitchOffset = pSum / CAL_SAMPLES;
  rollOffset  = rSum / CAL_SAMPLES;

  // ── Re-seed Kalman with clean calibrated angle ───
  {
    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp);

    float ax0 = a.acceleration.x - axOffset;
    float ay0 = a.acceleration.y - ayOffset;
    float az0 = a.acceleration.z - azOffset;

    kalmanPitch.angle = atan2(ay0, sqrt(ax0 * ax0 + az0 * az0)) * 180.0f / M_PI;
    kalmanRoll.angle  = atan2(-ax0, az0) * 180.0f / M_PI;
    kalmanPitch.bias  = 0.0f;
    kalmanRoll.bias   = 0.0f;
  }

  // ── Confirmation buzz (non-blocking) ─────────────
  triggerHaptic(1000);
}

// ===================================================
// ===== WIFI / TCP =====
// ===================================================
void ensureWifiNonBlocking() {
  if (WiFi.status() == WL_CONNECTED) return;

  unsigned long now = millis();
  if (now - lastWifiTry < WIFI_RETRY_MS) return;
  lastWifiTry = now;

  Serial.println("[hand] WiFi connecting...");
  WiFi.mode(WIFI_STA);
  WiFi.disconnect(true);
  delay(10);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
}

void ensureTcpNonBlocking() {
  if (WiFi.status() != WL_CONNECTED) {
    tcpConnected     = false;
    streamingEnabled = false;
    return;
  }
  if (tcpClient.connected()) {
    tcpConnected = true;
    return;
  }

  unsigned long now = millis();
  if (now - lastTcpTry < TCP_RETRY_MS) return;
  lastTcpTry = now;

  tcpConnected     = false;
  streamingEnabled = false;
  tcpClient.stop();

  Serial.print("[hand] TCP/TLS trying to connect to : ");
  Serial.print(LAPTOP_IP); Serial.print(":"); Serial.println(LAPTOP_PORT);

  if (tcpClient.connect(LAPTOP_IP, LAPTOP_PORT)) {
    tcpConnected = true;
    Serial.println("[hand] connected. sending hello, waiting for START");
    sendHello();
  } else {
    Serial.println("[hand] connect failed, retrying...");
  }
}

void handleIncomingCommands() {
  if (!tcpConnected) return;

  while (tcpClient.available() > 0) {
    char c = (char)tcpClient.read();
    rxBuffer += c;

    int nl = rxBuffer.indexOf('\n');
    while (nl >= 0) {
      String line = rxBuffer.substring(0, nl);
      rxBuffer.remove(0, nl + 1);
      nl = rxBuffer.indexOf('\n');

      if (line.length() == 0) continue;

      StaticJsonDocument<256> doc;
      DeserializationError err = deserializeJson(doc, line);
      if (err) continue;

      const char* type = doc["type"] | "";
      if (strcmp(type, "cmd") != 0) continue;

      const char* cmd = doc["cmd"] | "";

      if (strcmp(cmd, "START") == 0) {
        streamingEnabled = true;
        Serial.println("[hand] CMD START");
        sendAck("START");
      }
      else if (strcmp(cmd, "STOP") == 0) {
        streamingEnabled = false;
        Serial.println("[hand] CMD STOP");
        sendAck("STOP");
      }
      else if (strcmp(cmd, "HAPTIC") == 0) {
        int ms = doc["ms"] | 80;
        Serial.println("[hand] CMD HAPTIC");
        triggerHaptic((uint16_t)ms);
        sendAck("HAPTIC");
      }
      else {
        sendAck("UNKNOWN");
      }
    }
  }
}

// ===================================================
// ===== SETUP =====
// ===================================================
void setup() {
  Serial.begin(115200);
  delay(200);

  pinMode(HALL_PIN,   INPUT);
  pinMode(HAPTIC_PIN, OUTPUT);
  digitalWrite(HAPTIC_PIN, LOW);

  // IMU init
  if (!mpu.begin()) {
    Serial.println("[hand] MPU6050 not found");
    while (1) delay(10);
  }

  // ✅ Low-pass filter only — smooth noise, preserve all gesture speeds
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);
  // ✅ High-pass filter removed — preserves slow deliberate AR gestures

  // All 8 values calibrated on table at every reboot
  // Place circuit flat on table before powering on or pressing reboot
  runCalibration();

  lastImuSampleTime = millis();

  // Start WiFi after calibration is done
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  tcpClient.setInsecure();
}

// ===================================================
// ===== LOOP =====
// ===================================================
void loop() {
  handleHaptic();

  ensureWifiNonBlocking();
  if (WiFi.status() == WL_CONNECTED) {
    static bool printed = false;
    if (!printed) {
      printed = true;
      Serial.print("[hand] IP: ");        Serial.println(WiFi.localIP());
      Serial.print("[hand] DEVICE_ID: "); Serial.println(DEVICE_ID);
    }
  }

  ensureTcpNonBlocking();
  handleIncomingCommands();

  if (!tcpConnected || !streamingEnabled) {
    delay(5);
    return;
  }

  if (!tcpClient.connected()) {
    tcpConnected     = false;
    streamingEnabled = false;
    Serial.println("[hand] TCP disconnected");
    delay(50);
    return;
  }

  unsigned long now = millis();

  if (now - lastImuMs >= IMU_INTERVAL_MS) {
    float dt = (now - lastImuSampleTime) / 1000.0f;
    lastImuSampleTime = now;
    lastImuMs         = now;

    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp);

    if (now - lastFsrMs >= FSR_INTERVAL_MS) {
      lastFsrMs = now;
      fsrValue  = analogRead(FSR_PIN);
    }

    uint8_t hallValue = (uint8_t)readHallDebounced();

    // Apply calibration offsets
    float ax = a.acceleration.x - axOffset;
    float ay = a.acceleration.y - ayOffset;
    float az = a.acceleration.z - azOffset;
    float gx = g.gyro.x        - gxOffset;
    float gy = g.gyro.y        - gyOffset;
    float gz = g.gyro.z        - gzOffset;

    // Raw accel angles
    float accelPitch = atan2(ay, sqrt(ax * ax + az * az)) * 180.0f / M_PI;
    float accelRoll  = atan2(-ax, az) * 180.0f / M_PI;

    // Kalman filtered angles with table-based zero
    float finalPitch = kalmanPitch.update(accelPitch, gy * 180.0f / M_PI, dt) - pitchOffset;
    float finalRoll  = kalmanRoll.update(accelRoll,   gx * 180.0f / M_PI, dt) - rollOffset;

    sendDataPacket(
      millis(),
      ax, ay, az,
      gx, gy, gz,
      finalPitch, finalRoll,
      (uint16_t)fsrValue,
      hallValue
    );
  }
}
