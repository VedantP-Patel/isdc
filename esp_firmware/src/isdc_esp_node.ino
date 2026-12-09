/*
 * ISDC 2027 Drone ESP LoRa Node Scaffold (ESP32 / ESP32-S3 / ESP8266)
 * Emits newline-delimited JSON telemetry over USB-Serial / UART at 115200 baud.
 *
 * ZERO ASSUMPTIONS: Replace TBD pin definitions and sensor libraries (e.g. Adafruit_BME280,
 * RadioLib / LoRa.h) to match your exact ESP board, LoRa transceiver (IN865 or 433 MHz),
 * hardware kill-switch relay/MOSFET output, and atmospheric sensors.
 */

#include <Arduino.h>

// --- TBD HARDWARE PIN PLACEHOLDERS (Update to match your wiring) ---
#define PIN_KILL_RELAY_OUT  -1  // Hardware kill-switch output (active-safe fail-open/cut)
#define PIN_LORA_SS         -1
#define PIN_LORA_RST        -1
#define PIN_LORA_DIO0       -1
#define LORA_FREQ_HZ        865200000UL  // India IN865 (865-868 MHz) or 433200000UL (433 MHz) - NEVER 915 MHz!

static bool g_kill_triggered = false;
static unsigned long g_last_emit_ms = 0;

void setup() {
    Serial.begin(115200);
    if (PIN_KILL_RELAY_OUT >= 0) {
        pinMode(PIN_KILL_RELAY_OUT, OUTPUT);
        digitalWrite(PIN_KILL_RELAY_OUT, HIGH); // Default armed state (adjust for active-high/low relay)
    }
    // TODO: Initialize LoRa radio at LORA_FREQ_HZ and atmospheric sensor (BME280/DHT/SHT31)
}

void loop() {
    // 1. Poll LoRa receiver for Spotter B KILL packet (must actuate hardware independent of RPi)
    // if (lora_received_kill_packet()) {
    //     g_kill_triggered = true;
    //     if (PIN_KILL_RELAY_OUT >= 0) digitalWrite(PIN_KILL_RELAY_OUT, LOW);
    // }

    // 2. Emit non-blocking JSON telemetry to RPi at 4 Hz (250 ms)
    unsigned long now = millis();
    if (now - g_last_emit_ms >= 250) {
        g_last_emit_ms = now;

        // Replace placeholder readings with actual BME280 / SHT31 / RSSI values
        float temp_c = 28.5f;
        float humidity_pct = 45.0f;
        float pressure_hpa = 912.0f;
        int lora_rssi = -65;

        Serial.print("{\"temp_c\":");
        Serial.print(temp_c, 2);
        Serial.print(",\"humidity_pct\":");
        Serial.print(humidity_pct, 1);
        Serial.print(",\"pressure_hpa\":");
        Serial.print(pressure_hpa, 2);
        Serial.print(",\"kill_switch_state\":\"");
        Serial.print(g_kill_triggered ? "TRIGGERED" : "ARMED_OK");
        Serial.print("\",\"lora_rssi\":");
        Serial.print(lora_rssi);
        Serial.println("}");
    }
}
