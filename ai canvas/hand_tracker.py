import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

class HandTracker:
    def __init__(self, model_path='hand_landmarker.task', num_hands=1, detection_con=0.5, presence_con=0.5, track_con=0.5):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=num_hands,
            min_hand_detection_confidence=detection_con,
            min_hand_presence_confidence=presence_con,
            min_tracking_confidence=track_con
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.results = None
        self.lm_list = []
        self.tip_ids = [4, 8, 12, 16, 20]
        
        # Smoothing variables
        self.p_loc_x, self.p_loc_y = 0, 0
        self.smoothing = 5 # More stable

    def find_hands(self, img, draw=True):
        image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        
        self.results = self.detector.detect(mp_image)
        
        if self.results.hand_landmarks:
            for hand_landmarks in self.results.hand_landmarks:
                if draw:
                    h, w, c = img.shape
                    # Define hand connections
                    connections = [
                        (0, 1), (1, 2), (2, 3), (3, 4), # Thumb
                        (0, 5), (5, 6), (6, 7), (7, 8), # Index
                        (5, 9), (9, 10), (10, 11), (11, 12), # Middle
                        (9, 13), (13, 14), (14, 15), (15, 16), # Ring
                        (13, 17), (17, 18), (18, 19), (19, 20), # Pinky
                        (0, 17) # Palm bottom
                    ]
                    
                    # Draw landmarks
                    for lm in hand_landmarks:
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)
                    
                    # Draw connections
                    for start_idx, end_idx in connections:
                        start_lm = hand_landmarks[start_idx]
                        end_lm = hand_landmarks[end_idx]
                        start_pt = (int(start_lm.x * w), int(start_lm.y * h))
                        end_pt = (int(end_lm.x * w), int(end_lm.y * h))
                        cv2.line(img, start_pt, end_pt, (255, 255, 255), 2)
        return img

    def find_position(self, img, hand_no=0, draw=False):
        self.lm_list = []
        if self.results and self.results.hand_landmarks:
            if hand_no < len(self.results.hand_landmarks):
                my_hand = self.results.hand_landmarks[hand_no]
                h, w, c = img.shape
                for id, lm in enumerate(my_hand):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    self.lm_list.append([id, cx, cy])
                    if draw:
                        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)
        return self.lm_list

    def fingers_up(self):
        """Returns a list of 5 integers (1 for up, 0 for down) for [Thumb, Index, Middle, Ring, Pinky]"""
        fingers = []
        if not self.lm_list:
            return [0, 0, 0, 0, 0]
            
        # Thumb
        # Compare thumb tip with thumb IP joint (horizontally for normalized hand)
        if self.lm_list[self.tip_ids[0]][1] > self.lm_list[self.tip_ids[0]-1][1]:
            fingers.append(1)
        else:
            fingers.append(0)
            
        # 4 Fingers
        for id in range(1, 5):
            if self.lm_list[self.tip_ids[id]][2] < self.lm_list[self.tip_ids[id]-2][2]:
                fingers.append(1)
            else:
                fingers.append(0)
        return fingers

    def is_open_palm(self):
        """Returns True if all 5 fingers are up (Open Palm gesture)"""
        fingers = self.fingers_up()
        return all(f == 1 for f in fingers)
    
    def get_smooth_coords(self, x, y):
        """Applies smoothing to coordinates to reduce jitter"""
        c_loc_x = self.p_loc_x + (x - self.p_loc_x) / self.smoothing
        c_loc_y = self.p_loc_y + (y - self.p_loc_y) / self.smoothing
        
        self.p_loc_x, self.p_loc_y = c_loc_x, c_loc_y
        return int(c_loc_x), int(c_loc_y)
