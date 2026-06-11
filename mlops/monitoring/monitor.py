import logging
import os

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename="logs/monitor.log",
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s"
)

def log_prediction(input_data, prediction):
    logging.info(f"input: {input_data} | prediction: {prediction}")