# meme_gesture

A webcam meme detector — make a face or a hand gesture and the matching meme pops up in a second window. Built with OpenCV and MediaPipe.

## How it works

- Opens your webcam (640×480, 30 FPS, mirrored) in a **"Tu Camara"** window.
- MediaPipe **FaceMesh** (1 face, refined landmarks) and **Hands** (up to 2 hands) track you in real time.
- Every frame is checked against 6 gestures. A rolling vote over the last 10 frames needs **6 matching votes** before the displayed meme switches, so it doesn't flicker on a single noisy frame.
- The matched meme is shown cover-fit in the **"Meme Detectado"** window (a dark-grey placeholder shows until the first match). Press **ESC** to quit.

## Calibration (on start)

Before detecting anything, the app calibrates to your face:

- Look straight ahead with a neutral face for **45 frames** — an on-screen progress bar counts up.
- It measures your eye, brow and mouth distances and sets **personal thresholds** (median + margin), so the eyebrow and tongue detections adapt to your face instead of using fixed values.

## Gestures → memes

Checked in this order, first match wins:

| Gesture | Meme shown |
| --- | --- |
| Both hands raised above nose level | `Sonic.jpeg` |
| Both open palms framing your face (wrists in the lower half of the frame, hands apart) | `cara.jpeg` |
| Index or middle fingertip touching your mouth | `cristiano.png` |
| Tongue out — mouth open, tongue tip past the lower lip | `gato1.png` |
| Raised eyebrow(s) | `perro.jpeg` |
| One hand, peace / V sign (index + middle up, the rest down) | `rata.jpeg` |

## Requirements

- Python 3 and a webcam
- `opencv-python`, `mediapipe==0.10.14`, `numpy` (see `requirements.txt`)

## Setup & run

```bash
pip install -r requirements.txt
python main.py
```

Press **ESC** to quit. Camera capture tries macOS AVFoundation indexes 0 then 1 first, then falls back to plain OpenCV capture (`VideoCapture(0)` / `(1)`), and prints `Error: no se pudo abrir la camara` if no camera opens.

Note: the on-screen text is in Spanish ("Tu Camara", "Meme Detectado", "Mira al frente cara neutral").

## Project structure

```
meme_gesture/
├── main.py            # everything: capture, calibration, gesture detection, display
├── requirements.txt   # opencv-python, mediapipe==0.10.14, numpy
├── Sonic.jpeg         # both-hands-up meme
├── cara.jpeg          # face-frame meme
├── cristiano.png      # finger-to-mouth meme
├── gato1.png          # tongue-out meme
├── perro.jpeg         # raised-eyebrow meme
└── rata.jpeg          # peace-sign meme
```

## Author

Karan Kumar Pradhan — https://pradhan.runs-on.dev/
