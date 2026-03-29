import cv2
import base64
import numpy as np
from flask import Flask, render_template, request, jsonify
from azure.ai.vision.imageanalysis import ImageAnalysisClient
from azure.ai.vision.imageanalysis.models import VisualFeatures
from azure.core.credentials import AzureKeyCredential
from ultralytics import YOLO

# Import your modified logic modules
import card_slot_assist
import keypad_assist
import get_cash_assist

app = Flask(__name__)

# --- CONFIG ---
AZURE_ENDPOINT = "YOUR_AZURE_ENDPOINT"
AZURE_KEY = "YOUR_AZURE_KEY"
client = ImageAnalysisClient(endpoint=AZURE_ENDPOINT, credential=AzureKeyCredential(AZURE_KEY))
model = YOLO("yolov8n.pt")

# Global state to track the user's progress
user_state = {
    "step": "INSERT_CARD",
    "last_instruction": ""
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process_frame', methods=['POST'])
def process_frame():
    data = request.json['image']
    header, encoded = data.split(",", 1)
    nparr = np.frombuffer(base64.b64decode(encoded), np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    results = model(frame, verbose=False)
    instruction = "Align the camera with the ATM."
    success = False

    # State Machine Logic
    if user_state["step"] == "INSERT_CARD":
        instruction, success = card_slot_assist.get_guidance(frame, results)
        if success: user_state["step"] = "KEYPAD_PIN"

    elif user_state["step"] == "KEYPAD_PIN":
        instruction, success = keypad_assist.get_guidance(frame, results)
        if success: user_state["step"] = "GET_CASH"

    elif user_state["step"] == "GET_CASH":
        instruction, success = get_cash_assist.get_guidance(frame, results)
        if success: user_state["step"] = "COMPLETE"
    
    elif user_state["step"] == "COMPLETE":
        instruction = "Transaction finished. Have a great day!"

    return jsonify({"instruction": instruction, "step": user_state["step"]})

if __name__ == '__main__':
    # '0.0.0.0' allows other devices on your Wi-Fi to connect
    app.run(host='0.0.0.0', port=5000, ssl_context='adhoc')