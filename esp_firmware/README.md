# ESP LoRa Node Firmware (`esp_firmware/`)

This folder holds the interface contract and Arduino/PlatformIO firmware scaffold for the drone's **ESP32 / ESP8266 + LoRa** node.

## 1. India WPC / DoT Frequency Compliance (ISDC 2027)
Per `ISDC-2027-Rulebook.pdf` (Section 2.3, p. 14):
- Only unlicensed bands designated by the **Department of Telecommunications (India)** may be used, and teams must formally declare their frequencies.
- **Allowed LoRa bands in India:**
  - **IN865 (`865–868 MHz`)** — recommended (e.g., SX1262 / RFM95 configured strictly to IN865 channels; avoid EU868 channels above `868 MHz`).
  - **433 MHz (`433.05–434.79 MHz`)** — SX1278 low-power telemetry/kill-switch.
- **PROHIBITED in India:** **`915 MHz` (`902–928 MHz`)** is licensed cellular spectrum in India and will cause regulatory violation / competition disqualification.

## 2. Kill-Switch Safety Architecture
- Spotter B holds a handheld LoRa transmitter with a hardware kill switch.
- The drone-side ESP LoRa receiver **must cut propulsion directly at hardware/RC level** (e.g., MOSFET/relay power cut or dedicated Pixhawk RC/AUX kill channel) **independently of the Raspberry Pi**.
- The Raspberry Pi reads `kill_switch_state` **read-only** via USB-Serial/UART for HUD display (`isdc_core/hardware/esp_bridge.py`) and **never** has authority to block or reset a kill command.

## 3. JSON-Line Telemetry Protocol (`115200 baud`, `\n`-delimited)
Example packet emitted by the ESP to the Raspberry Pi at `2–5 Hz`:
```json
{"temp_c":29.4,"humidity_pct":41.2,"pressure_hpa":912.5,"kill_switch_state":"ARMED_OK","lora_rssi":-62,"payload_state":"CLOSED"}
```
- `kill_switch_state`: `"ARMED_OK"` or `"TRIGGERED"`.
- Optional fields: `"lidar_alt_m"` if an auxiliary rangefinder is attached to the ESP.
