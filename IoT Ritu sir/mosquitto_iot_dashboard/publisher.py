"""Simulate an IoT sensor and publish temperature/humidity via MQTT."""
import json
import os
import random
import time
from datetime import datetime, timezone

import paho.mqtt.client as mqtt

MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="iot-sensor-publisher")
client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
client.loop_start()

print("Publishing simulated sensor readings. Press Ctrl+C to stop.")
try:
    while True:
        temperature = round(random.uniform(20.0, 35.0), 2)
        humidity = round(random.uniform(35.0, 80.0), 2)
        timestamp = datetime.now(timezone.utc).isoformat()

        # Individual topics
        client.publish("home/sensor/temperature", str(temperature), qos=0)
        client.publish("home/sensor/humidity", str(humidity), qos=0)

        # Combined topic consumed by the dashboard subscriber
        payload = {
            "temperature": temperature,
            "humidity": humidity,
            "timestamp": timestamp,
        }
        client.publish("home/sensor/data", json.dumps(payload), qos=0)
        print(f"Published: {payload}")
        time.sleep(3)
except KeyboardInterrupt:
    print("\nStopping publisher...")
finally:
    client.loop_stop()
    client.disconnect()
