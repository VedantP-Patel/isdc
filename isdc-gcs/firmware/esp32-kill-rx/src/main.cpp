// Airborne ESP32 + SX1262 Kill Switch Receiver (IN865: 865.2 MHz, 500 ms Dead-Man Cutoff)
// Hardware-independent of Raspberry Pi. Cuts propulsion MOSFET/PWM immediately on kill or timeout.

#include <Arduino.h>
#include <RadioLib.h>
#include <mbedtls/aes.h>
#include <esp_task_wdt.h>

static constexpr int PIN_PROPULSION_ENABLE = 5; // LOW = Propulsion Cut
static constexpr unsigned long DEAD_MAN_MS = 500;
SX1262 radio = new Module(10, 2, 3, 9);

static const uint8_t AES_KEY[16] = {
    0x2B, 0x7E, 0x15, 0x16, 0x28, 0xAE, 0xD2, 0xA6,
    0xAB, 0xF7, 0xCF, 0x4F, 0x3C, 0x4B, 0xE3, 0xF3
};

struct __attribute__((packed)) KillFrame {
    uint32_t seq_nonce;
    uint8_t cmd;
    uint8_t reserved[11];
};

static volatile bool g_rx_flag = false;
static uint32_t g_last_valid_seq = 0;
static unsigned long g_last_heartbeat_ms = 0;
static bool g_latched_kill = false;

void IRAM_ATTR on_dio1() { g_rx_flag = true; }

static void engage_hardware_cutoff() {
    g_latched_kill = true;
    digitalWrite(PIN_PROPULSION_ENABLE, LOW);
}

void setup() {
    Serial.begin(115200);
    pinMode(PIN_PROPULSION_ENABLE, OUTPUT);
    digitalWrite(PIN_PROPULSION_ENABLE, LOW);
    esp_task_wdt_init(2, true);
    esp_task_wdt_add(nullptr);

    if (radio.begin(865.2, 250.0, 7, 5, 0x12, 22, 8) != RADIOLIB_ERR_NONE) {
        engage_hardware_cutoff();
        while (true) { delay(100); }
    }
    radio.setDio1Action(on_dio1);
    radio.startReceive();
    g_last_heartbeat_ms = millis();
}

void loop() {
    esp_task_wdt_reset();

    if (millis() - g_last_heartbeat_ms > DEAD_MAN_MS) {
        engage_hardware_cutoff();
    }

    if (g_rx_flag) {
        g_rx_flag = false;
        uint8_t raw[16]{};
        if (radio.readData(raw, sizeof(raw)) == RADIOLIB_ERR_NONE) {
            KillFrame pkt{};
            mbedtls_aes_context aes;
            mbedtls_aes_init(&aes);
            mbedtls_aes_setkey_dec(&aes, AES_KEY, 128);
            mbedtls_aes_crypt_ecb(&aes, MBEDTLS_AES_DECRYPT, raw, reinterpret_cast<uint8_t*>(&pkt));
            mbedtls_aes_free(&aes);

            // Replay protection: strictly monotonic sequence counter
            if (pkt.seq_nonce > g_last_valid_seq) {
                g_last_valid_seq = pkt.seq_nonce;
                if (pkt.cmd == 0x02) {
                    engage_hardware_cutoff();
                } else if (pkt.cmd == 0x01 && !g_latched_kill) {
                    g_last_heartbeat_ms = millis();
                    digitalWrite(PIN_PROPULSION_ENABLE, HIGH);
                }
            }
        }
        radio.startReceive();
    }
}
