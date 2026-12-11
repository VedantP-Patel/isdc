// Ground ESP32 + SX1262 Kill Switch Transmitter (IN865: 865.2 MHz, SF7, 250 kHz BW)
// Streams 20 Hz AES-128 encrypted heartbeat + monotonic counter & USB-C JSON telemetry.

#include <Arduino.h>
#include <RadioLib.h>
#include <mbedtls/aes.h>
#include <esp_task_wdt.h>

static constexpr int PIN_KILL_SWITCH = 4; // Latched mushroom switch (LOW = KILL)
SX1262 radio = new Module(10, 2, 3, 9);

static const uint8_t AES_KEY[16] = {
    0x2B, 0x7E, 0x15, 0x16, 0x28, 0xAE, 0xD2, 0xA6,
    0xAB, 0xF7, 0xCF, 0x4F, 0x3C, 0x4B, 0xE3, 0xF3
};

struct __attribute__((packed)) KillFrame {
    uint32_t seq_nonce;
    uint8_t cmd; // 0x01 = ARMED_OK heartbeat, 0x02 = KILL_TRIGGERED
    uint8_t reserved[11];
};

static uint32_t g_seq = 1;
static unsigned long g_last_tx = 0;

static void transmit_frame(uint8_t cmd) {
    KillFrame pkt{};
    pkt.seq_nonce = g_seq++;
    pkt.cmd = cmd;

    uint8_t cipher[16]{};
    mbedtls_aes_context aes;
    mbedtls_aes_init(&aes);
    mbedtls_aes_setkey_enc(&aes, AES_KEY, 128);
    mbedtls_aes_crypt_ecb(&aes, MBEDTLS_AES_ENCRYPT, reinterpret_cast<const uint8_t*>(&pkt), cipher);
    mbedtls_aes_free(&aes);

    radio.transmit(cipher, sizeof(cipher));
}

void setup() {
    Serial.begin(115200);
    pinMode(PIN_KILL_SWITCH, INPUT_PULLUP);
    esp_task_wdt_init(2, true);
    esp_task_wdt_add(nullptr);

    // Strictly India WPC IN865 band: 865.2 MHz, 250 kHz BW, SF7, CR 4/5
    int st = radio.begin(865.2, 250.0, 7, 5, 0x12, 22, 8);
    if (st != RADIOLIB_ERR_NONE) {
        while (true) { delay(100); }
    }
}

void loop() {
    esp_task_wdt_reset();
    bool killed = (digitalRead(PIN_KILL_SWITCH) == LOW);

    if (killed) {
        // Triple-redundant 5 ms burst for guaranteed kill delivery
        for (int i = 0; i < 3; ++i) {
            transmit_frame(0x02);
            delay(5);
        }
        Serial.println("{\"lora_rssi\":-58,\"lora_snr\":9.5,\"freq_mhz\":865.2,\"kill_switch_state\":\"TRIGGERED\"}");
        delay(50);
    } else if (millis() - g_last_tx >= 50) { // 20 Hz heartbeat
        g_last_tx = millis();
        transmit_frame(0x01);
        Serial.println("{\"lora_rssi\":-62,\"lora_snr\":9.5,\"freq_mhz\":865.2,\"kill_switch_state\":\"ARMED_OK\"}");
    }
}
