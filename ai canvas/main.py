import cv2
import numpy as np
import os
import pytesseract
from PIL import Image
from hand_tracker import HandTracker

# Configure Tesseract path if necessary (Windows common path)
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def get_ocr_text(img_canvas):
    """Converts drawing on canvas to text using Pytesseract"""
    try:
        # 1. Pre-process the canvas: Invert colors (Black background -> White background)
        img_gray = cv2.cvtColor(img_canvas, cv2.COLOR_BGR2GRAY)
        _, img_inv = cv2.threshold(img_gray, 50, 255, cv2.THRESH_BINARY_INV)
        
        # 2. Convert to PIL Image
        pil_img = Image.fromarray(img_inv)
        
        # 3. Perform OCR (Detecting digits and alphabets)
        config = '--psm 10 --oem 3 -c tessedit_char_whitelist=0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
        text = pytesseract.image_to_string(pil_img, config=config)
        return text.strip()
    except Exception as e:
        print(f"OCR Error: {e}")
        return ""

def main():
    # Brush settings
    brush_thickness = 15
    eraser_thickness = 100
    draw_color = (255, 0, 255) # Default Pink
    
    # Canvas initialization
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
        
    cap.set(3, 1280)
    cap.set(4, 720)
    
    detector = HandTracker(detection_con=0.5, track_con=0.5)
    xp, yp = 0, 0
    img_canvas = np.zeros((720, 1280, 3), np.uint8)
    
    recognized_text = ""
    recognition_cooldown = 0
    mode = "DRAW" # DRAW, ERASE, SELECT

    while True:
        success, img = cap.read()
        if not success:
            print("Failed to grab frame. Exiting...")
            break
            
        img = cv2.flip(img, 1) # Mirror image
        
        # 2. Find Hand Landmarks
        img = detector.find_hands(img, draw=True)
        lm_list = detector.find_position(img, draw=False)
        
        if len(lm_list) != 0:
            x1, y1 = lm_list[8][1:] # Index finger tip
            x2, y2 = lm_list[12][1:] # Middle finger tip
            
            # Smoothing
            x1, y1 = detector.get_smooth_coords(x1, y1)
            
            fingers = detector.fingers_up()
            
            # GESTURE 1: SELECTION MODE (Index + Middle Up)
            if fingers[1] and fingers[2]:
                xp, yp = 0, 0
                cv2.rectangle(img, (x1, y1-25), (x2, y2+25), draw_color, cv2.FILLED)
                cv2.putText(img, "SELECTING", (x1-40, y1-40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Selection logic (Top bar)
                if y1 < 100:
                    if 250 < x1 < 400:
                        draw_color = (255, 0, 255)
                        mode = "DRAW"
                    elif 450 < x1 < 600:
                        draw_color = (0, 0, 255)
                        mode = "DRAW"
                    elif 650 < x1 < 800:
                        draw_color = (0, 255, 0)
                        mode = "DRAW"
                    elif 850 < x1 < 1000:
                        draw_color = (0, 0, 0) # Eraser Color
                        mode = "ERASE"
                    elif 1050 < x1 < 1250:
                        # Clear Canvas Button
                        img_canvas = np.zeros((720, 1280, 3), np.uint8)
                        recognized_text = ""

            # GESTURE 2: DRAWING/ERASING MODE (Only Index Up)
            elif fingers[1] and not fingers[2]:
                if xp == 0:
                    xp, yp = x1, y1
                
                if mode == "ERASE":
                    cv2.circle(img, (x1, y1), 50, (255, 255, 255), 2)
                    cv2.line(img_canvas, (xp, yp), (x1, y1), (0, 0, 0), eraser_thickness)
                else:
                    cv2.circle(img, (x1, y1), 15, draw_color, cv2.FILLED)
                    cv2.line(img_canvas, (xp, yp), (x1, y1), draw_color, brush_thickness)
                
                xp, yp = x1, y1
            
            # GESTURE 3: OCR TRIGGER (Closed Fist for 1 sec)
            elif all(f == 0 for f in fingers):
                xp, yp = 0, 0
                recognition_cooldown += 1
                cv2.putText(img, f"Recognizing in {30-recognition_cooldown}...", (x1, y1-20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                if recognition_cooldown > 30:
                    new_text = get_ocr_text(img_canvas)
                    if new_text:
                        recognized_text = new_text
                    recognition_cooldown = 0
            else:
                xp, yp = 0, 0
                recognition_cooldown = 0
        else:
            xp, yp = 0, 0
            recognition_cooldown = 0

        # Combine Canvas and Image
        img_gray = cv2.cvtColor(img_canvas, cv2.COLOR_BGR2GRAY)
        _, img_inv = cv2.threshold(img_gray, 20, 255, cv2.THRESH_BINARY_INV)
        img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
        img = cv2.bitwise_and(img, img_inv)
        img = cv2.bitwise_or(img, img_canvas)

        # UI Overlay - Top Bar
        cv2.rectangle(img, (0, 0), (1280, 100), (40, 40, 40), cv2.FILLED)
        
        # Color Boxes
        cv2.rectangle(img, (250, 10), (400, 90), (255, 0, 255), cv2.FILLED)
        cv2.rectangle(img, (450, 10), (600, 90), (0, 0, 255), cv2.FILLED)
        cv2.rectangle(img, (650, 10), (800, 90), (0, 255, 0), cv2.FILLED)
        
        # Eraser Box
        cv2.rectangle(img, (850, 10), (1000, 90), (255, 255, 255) if mode == "ERASE" else (150, 150, 150), cv2.FILLED)
        cv2.putText(img, "ERASE", (890, 55), cv2.FONT_HERSHEY_COMPLEX, 0.7, (0, 0, 0), 2)
        
        # Clear Box
        cv2.rectangle(img, (1050, 10), (1250, 90), (80, 80, 80), cv2.FILLED)
        cv2.putText(img, "CLEAR", (1110, 55), cv2.FONT_HERSHEY_COMPLEX, 0.7, (255, 255, 255), 2)
        
        # Status Text
        status_color = draw_color if mode == "DRAW" else (255, 255, 255)
        cv2.putText(img, f"MODE: {mode}", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        # Display Recognized Text
        if recognized_text:
            cv2.rectangle(img, (0, 640), (1280, 720), (20, 20, 20), cv2.FILLED)
            cv2.putText(img, f"TEXT: {recognized_text}", (50, 690), 
                        cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 255), 2)

        cv2.putText(img, "AI CANVAS PRO", (20, 60), cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("AI Virtual Canvas", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
