"""Flask dashboard + MQTT subscriber for temperature and humidity."""
from collections import deque
from datetime import datetime, timezone
import json
import os
import threading

from flask import Flask, jsonify, render_template
import paho.mqtt.client as mqtt

app = Flask(__name__)

MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_TOPIC = os.getenv("MQTT_TOPIC", "home/sensor/data")

# Keep the latest 60 readings in memory. This is intentionally simple;
# use a database if readings must survive a server restart.
readings = deque(maxlen=60)
latest = {"temperature": None, "humidity": None, "timestamp": None, "connected": False}
data_lock = threading.Lock()


def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print("Connected to Mosquitto broker")
        client.subscribe(MQTT_TOPIC, qos=0)
    else:
        print(f"MQTT connection failed: {reason_code}")


def on_disconnect(client, userdata, disconnect_flags, reason_code, properties):
    print(f"MQTT disconnected: {reason_code}")


def on_message(client, userdata, message):
    try:
        payload = json.loads(message.payload.decode("utf-8"))
        temperature = float(payload["temperature"])
        humidity = float(payload["humidity"])
        timestamp = payload.get("timestamp") or datetime.now(timezone.utc).isoformat()

        if not (-50 <= temperature <= 100 and 0 <= humidity <= 100):
            raise ValueError("Sensor values are outside expected ranges")

        item = {
            "temperature": round(temperature, 2),
            "humidity": round(humidity, 2),
            "timestamp": timestamp,
        }
        with data_lock:
            latest.update(item)
            readings.append(item)
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        print(f"Ignoring invalid MQTT message: {error}")


mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="iot-dashboard-subscriber")
mqtt_client.on_connect = on_connect
mqtt_client.on_disconnect = on_disconnect
mqtt_client.on_message = on_message


def start_mqtt():
    try:
        mqtt_client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
        mqtt_client.loop_start()
        with data_lock:
            latest["connected"] = True
    except OSError as error:
        print(f"Could not connect to MQTT broker at {MQTT_HOST}:{MQTT_PORT}: {error}")


@app.get("/")
def dashboard():
    return render_template("index.html")


@app.get("/api/data")
def api_data():
    with data_lock:
        return jsonify({"latest": dict(latest), "history": list(readings)})


if __name__ == "__main__":
    start_mqtt()
    # use_reloader=False prevents the MQTT client starting twice in debug mode.
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
