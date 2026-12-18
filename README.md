# OpenCV Learning Repository

Personal OpenCV practice projects: short scripts for image/video basics and
advanced operations, plus three small end-to-end mini-projects. The repo also
includes the sample images, videos, and image datasets used by those scripts.

## Repository layout

```text
OpenCV/
├── ReadingImageAndVideos/
│   ├── basics/                 # read, draw, rescale, transform, contours, basic functions
│   ├── advanced/               # color spaces, thresholding, blur, bitwise ops, masking, channels, edges
│   └── Faces/
│       ├── face_detect.py      # Haar cascade face detection in a video
│       ├── face_recognition.py # empty placeholder
│       └── face_train.py       # empty placeholder
│       └── haar_face.xml       # Haar cascade data
├── Projects/
│   ├── Project1/               # HSV color detection in a live video/webcam feed
│   ├── Project2/               # MediaPipe face detection in images and video
│   └── Project3/               # Dog/cat image classification with img2vec-pytorch
├── .gitignore
└── README.md
```

## What each project does

| Project | Entry point | What it demonstrates | Dependencies |
|---|---|---|---|
| `Projects/Project1` | `main.py`, `util.py` | Converts a BGR target color to HSV limits and masks matching pixels in the webcam/video stream | `opencv-python`, `numpy`, `Pillow` |
| `Projects/Project2` | `main.py`, `main_img.py` | MediaPipe face detection and bounding boxes on an image or a video | `opencv-python`, `mediapipe` |
| `Projects/Project3` | `main.py`, `main.ipynb` | Extracts CNN embeddings with `img2vec-pytorch`, tunes RandomForest/SVC/XGBoost with Optuna, and saves `best_image_classifier.pkl` | see `Projects/Project3/requirements.txt` |

`Projects/Project3` also includes `training_set/`, `validation_set/`, and
`test_set/` (dog/cat images). `Projects/Project2` includes sample media
(`image.png`, `video.mp4`, `output.png`). `ReadingImageAndVideos` includes
`image.png`, `video.mp4`, and `Faces/haar_face.xml`.

## Installation and usage

Each project has its own `requirements.txt`:

```bash
# Basics / advanced / Faces scripts
pip install opencv-python numpy matplotlib

# Project 1
cd Projects/Project1 && pip install -r requirements.txt

# Project 2
cd Projects/Project2 && pip install -r requirements.txt

# Project 3
cd Projects/Project3 && pip install -r requirements.txt
```

Scripts use relative paths for images, videos, CSV data, and the Haar cascade.
Run them from the directory that contains those files, for example:

```bash
cd ReadingImageAndVideos/basics && python read.py
cd ReadingImageAndVideos/Faces && python face_detect.py
cd Projects/Project1 && python main.py
```

- `Projects/Project2/main.py` accepts command-line options for image vs video
  mode (see `--help`).
- `Projects/Project3/main.py` expects to be run from `Projects/Project3/`
  because it reads `./training_set` and `./test_set` and writes
  `best_image_classifier.pkl` in the current directory.

## Known issues and limitations

- **Project 3 needs CUDA:** `main.py` creates `Img2Vec(cuda=True)` and runs the
  dataset feature extraction and 50 Optuna trials at module top level, so it
  starts training as soon as it is imported/run and fails without a CUDA GPU.
- **Project 3 dataset size:** the committed image datasets make the clone large
  (around 260 MB). `validation_set/` is included but not used by `main.py`.
- **Empty placeholder files:** `ReadingImageAndVideos/Faces/face_recognition.py`
  and `face_train.py` are 0-byte placeholders; only `face_detect.py` has code.
- **Relative paths:** most scripts are written to run from their own folder and
  will not find media files from the repo root.
- **No automated tests** are included.
- **License:** no license file is present; this is a personal learning repo.

## Requirements

- Python 3.x
- Packages listed per project above (`opencv-python`, `numpy`, `mediapipe`,
  `img2vec-pytorch`, `torch`, `scikit-learn`, `optuna`, `xgboost`, etc.)
