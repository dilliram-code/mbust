# Mosquitto IoT Temperature & Humidity Dashboard

A small local IoT demo using Mosquitto, MQTT, Python/Paho, Flask and Chart.js.

## Requirements
- Python 3.9+
- Mosquitto broker installed and running

## 1. Start Mosquitto

Start the broker using your operating system's service manager, or run it in a terminal from this folder:

```bash
mosquitto -c mosquitto.conf -v
```

The included configuration listens only on `127.0.0.1` and permits anonymous connections. It is for local development, not production or public networks.

## 2. Create a Python environment and install packages

```bash
python3 -m venv .venv
source .venv/bin/activate       # macOS / Linux
# .venv\Scripts\activate      # Windows PowerShell
pip install -r requirements.txt
```

## 3. Start the Flask dashboard and MQTT subscriber

In terminal 1:

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## 4. Start the simulated IoT sensor publisher

In terminal 2, activate the same virtual environment and run:

```bash
python publisher.py
```

The publisher sends readings every three seconds to:
- `home/sensor/temperature`
- `home/sensor/humidity`
- `home/sensor/data` (JSON payload consumed by the dashboard)

The Flask application's MQTT subscriber listens to `home/sensor/data`. The dashboard polls the Flask API every two seconds and displays the latest readings and up to 60 recent points.

## Optional: inspect MQTT messages

```bash
mosquitto_sub -h localhost -t 'home/sensor/#' -v
```

## Configuration
Set `MQTT_HOST`, `MQTT_PORT`, and `MQTT_TOPIC` environment variables if your broker is not using the local defaults. The publisher currently publishes to the three topics listed above; change its topic strings if you customize them.

## Notes
- Readings are stored in memory and reset when the Flask server restarts.
- Chart.js is loaded from a CDN, so the chart needs an internet connection. The numeric readings and API work locally without it.
- For production, configure broker authentication, TLS, access-control lists, persistent storage, and a production WSGI server. Do not expose the included anonymous broker configuration to the internet.
