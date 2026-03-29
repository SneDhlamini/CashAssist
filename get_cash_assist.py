import cv2

def get_guidance(frame, results):
    """
    Identifies the cash dispenser area based on the keypad position
    and returns navigation instructions for the mobile user.
    """
    h, w, _ = frame.shape
    cx_frame = w // 2
    cy_frame = h // 2
    
    keypad_box = None

    # --- 1. FIND THE KEYPAD ANCHOR ---
    # We look for 'keyboard' or 'remote' as YOLO proxies for the ATM keypad.
    for r in results:
        for box in r.boxes:
            label = r.names[int(box.cls[0])]
            if label in ["keyboard", "remote"]:
                keypad_box = list(map(int, box.xyxy[0]))

    if keypad_box:
        kx1, ky1, kx2, ky2 = keypad_box
        
        # Target X: Horizontal center of the keypad
        target_x = (kx1 + kx2) // 2
        
        # Target Y: Offset below the keypad. 
        # On most physical ATMs, the slot is roughly 10-15cm below the keys.
        # We add a pixel offset to the bottom of the keypad box.
        target_y = ky2 + 100 

        # --- 2. CALCULATE GUIDANCE ---
        dx = target_x - cx_frame
        dy = target_y - cy_frame
        
        # Distance threshold (how close to center before we say "reached")
        threshold = 70

        # If the calculated cash slot area is centered in the phone screen
        if abs(dx) < threshold and abs(dy) < threshold:
            return "Cash dispenser reached. Feel for your notes in the slot below.", True

        # Directional logic
        if dx > threshold:
            return "Move right", False
        elif dx < -threshold:
            return "Move left", False
        
        if dy > threshold:
            return "Move down", False
        elif dy < -threshold:
            return "Move up", False

    # --- 3. FALLBACK ---
    return "Point the camera at the keypad to find the cash slot.", False