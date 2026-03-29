# card_slot_assist.py
import cv2

def get_guidance(frame, results):
    h, w, _ = frame.shape
    cx_f, cy_f = w // 2, h // 2
    
    slot_box = None
    for r in results:
        for box in r.boxes:
            label = r.names[int(box.cls[0])]
            if label in ["cell phone", "book"]: # Proxies for slot
                slot_box = list(map(int, box.xyxy[0]))

    if not slot_box:
        return "Searching for card slot...", False

    x1, y1, x2, y2 = slot_box
    cx_s, cy_s = (x1 + x2) // 2, (y1 + y2) // 2
    
    dx, dy = cx_s - cx_f, cy_s - cy_f
    threshold = 60

    if abs(dx) < threshold and abs(dy) < threshold:
        return "Slot centered. Insert card now.", True
    
    if dx > threshold: return "Move right", False
    if dx < -threshold: return "Move left", False
    if dy > threshold: return "Move down", False
    return "Move up", False