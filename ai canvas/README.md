# AI Virtual Canvas

A touch-free, real-time drawing application using MediaPipe Hand Tracking and OpenCV.

## Features
- **Real-time Hand Tracking**: Uses MediaPipe to detect and track 21 hand landmarks.
- **Two Interaction Modes**:
  - **Selection Mode**: Raise both Index and Middle fingers to select colors or the eraser from the top menu.
  - **Drawing Mode**: Raise ONLY the Index finger to draw on the canvas.
- **Eraser Support**: Select the eraser to remove parts of your drawing.
- **Clean UI**: Minimalist header with color indicator and project title.

## Prerequisites
- Python 3.8+
- Webcam

## Installation
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
1. Run the main script:
   ```bash
   python main.py
   ```
2. **Select Color**: Move two fingers (Index + Middle) to the top header and hover over a color box.
3. **Draw**: Lower your Middle finger so only the Index finger is up. Move it to paint.
4. **Exit**: Press `q` to close the application.

## Gestures
- **Index Finger Up**: Drawing / Erasing.
- **Index + Middle Fingers Up**: Selection (No drawing).
- **Other Fingers**: Ignore.
