import os
import sys
import shutil
import platform
import subprocess
import cv2
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from omegaconf import OmegaConf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.join(BASE_DIR, "auto_avsr")
sys.path.append(REPO_DIR)

from lightning_av import ModelModule
from datamodule.transforms import AudioTransform, VideoTransform
from preparation.detectors.mediapipe.video_process import VideoProcess

app = FastAPI()

MODEL_PATH = os.path.join(BASE_DIR, "models", "avsr_base.pth")

class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for k, v in self.items():
            if isinstance(v, dict):
                self[k] = AttrDict(v)
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)
    def __setattr__(self, key, value):
        self[key] = value

# 1. Load YAML configs directly using OmegaConf
configs_dir = os.path.join(REPO_DIR, "configs")
cfg = OmegaConf.load(os.path.join(configs_dir, "config.yaml"))
cfg.data = OmegaConf.load(os.path.join(configs_dir, "data", "default.yaml"))
cfg.data.dataset = OmegaConf.load(os.path.join(configs_dir, "data", "dataset", "lrs3.yaml"))
cfg.model = OmegaConf.load(os.path.join(configs_dir, "model", "default.yaml"))
cfg.model.audiovisual_backbone = OmegaConf.load(
    os.path.join(configs_dir, "model", "audiovisual_backbone", "resnet_conformer.yaml")
)
cfg.decode = OmegaConf.load(os.path.join(configs_dir, "decode", "default.yaml"))
cfg.optimizer = OmegaConf.load(os.path.join(configs_dir, "optimizer", "adamw.yaml"))
cfg.trainer = OmegaConf.load(os.path.join(configs_dir, "trainer", "train.yaml"))

cfg.data.modality = "audiovisual"
cfg.pretrained_model_path = MODEL_PATH
cfg.transfer_frontend = False
cfg.transfer_encoder = False

cfg_dict = AttrDict(OmegaConf.to_container(cfg, resolve=True))

# Auto-detect best available hardware (NVIDIA CUDA on Colab -> Apple MPS on Mac -> CPU)
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# Temporarily switch to REPO_DIR so TextTransform finds spm/unigram5000.model
os.chdir(REPO_DIR)
modelmodule = ModelModule(cfg_dict)
modelmodule.eval()
modelmodule = modelmodule.to(device)
os.chdir(BASE_DIR)

# 2. Pure-OpenCV replacement for LandmarksDetector (works on both macOS and Linux/Colab)
class OpenCVLandmarksDetector:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )

    def __call__(self, video_frames: np.ndarray):
        landmarks = []
        for frame in video_frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
            if len(faces) == 0:
                landmarks.append(None)
                continue

            x, y, w, h = max(faces, key=lambda b: b[2] + b[3])
            face_roi = gray[y : y + int(h * 0.55), x : x + w]
            eyes = self.eye_cascade.detectMultiScale(face_roi, scaleFactor=1.1, minNeighbors=3)

            if len(eyes) >= 2:
                eyes_sorted = sorted(eyes, key=lambda e: e[0])[:2]
                right_eye = [int(x + eyes_sorted[0][0] + eyes_sorted[0][2] / 2),
                             int(y + eyes_sorted[0][1] + eyes_sorted[0][3] / 2)]
                left_eye = [int(x + eyes_sorted[1][0] + eyes_sorted[1][2] / 2),
                            int(y + eyes_sorted[1][1] + eyes_sorted[1][3] / 2)]
            else:
                right_eye = [int(x + 0.33 * w), int(y + 0.37 * h)]
                left_eye = [int(x + 0.67 * w), int(y + 0.37 * h)]

            nose_tip = [int(x + 0.50 * w), int(y + 0.58 * h)]
            mouth_center = [int(x + 0.50 * w), int(y + 0.78 * h)]

            landmarks.append(np.array([right_eye, left_eye, nose_tip, mouth_center]))

        assert any(l is not None for l in landmarks), "Cannot detect any faces in the video"
        return landmarks

landmarks_detector = OpenCVLandmarksDetector()
video_process = VideoProcess(convert_gray=False)
video_transform = VideoTransform(subset="test")
audio_transform = AudioTransform(subset="test")

def load_video_cv2(file_path: str, target_fps: float = 25.0) -> np.ndarray:
    cap = cv2.VideoCapture(file_path)
    orig_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()

    # Resample frames to 25 FPS so video frame count matches 16kHz audio
    if orig_fps > 0 and abs(orig_fps - target_fps) > 0.1 and len(frames) > 0:
        duration_sec = len(frames) / orig_fps
        target_count = int(round(duration_sec * target_fps))
        indices = np.linspace(0, len(frames) - 1, target_count).astype(int)
        frames = [frames[i] for i in indices]

    return np.array(frames)

def run_avsr_mp4(mp4_path: str) -> str:
    # 1. Extract video frames at 25 FPS and crop mouth ROI
    video = load_video_cv2(mp4_path)
    landmarks = landmarks_detector(video)
    video = video_process(video, landmarks)
    video = torch.tensor(video).permute((0, 3, 1, 2))
    video = video_transform(video)

    # 2. Extract 16kHz mono WAV (afconvert on macOS, ffmpeg on Linux/Colab)
    wav_path = mp4_path + ".wav"
    try:
        if platform.system() == "Darwin":
            cmd = ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", mp4_path, wav_path]
        else:
            cmd = ["ffmpeg", "-y", "-i", mp4_path, "-ar", "16000", "-ac", "1", wav_path]
        subprocess.run(cmd, check=True, capture_output=True)
        audio_data, _ = sf.read(wav_path, dtype="float32")
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)

    # 3. Strictly synchronize video frames and audio samples (640 samples per 25fps frame)
    audio_frames = len(audio_data) // 640
    min_frames = min(video.shape[0], audio_frames)
    if min_frames == 0:
        raise ValueError("Video or audio track is empty after alignment.")

    video = video[:min_frames]
    audio_data = audio_data[: min_frames * 640]

    audio = torch.tensor(audio_data).unsqueeze(-1)
    audio = audio_transform(audio)

    # 4. Run combined Audio-Visual inference on GPU/CPU
    with torch.no_grad():
        transcript = modelmodule(video.to(device), audio.to(device))
    return transcript

@app.get("/")
def health_check():
    return {"status": "online", "modality": "audiovisual", "device": str(device)}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    uploads_dir = os.path.join(BASE_DIR, "uploads")
    os.makedirs(uploads_dir, exist_ok=True)
    temp_path = os.path.join(uploads_dir, file.filename)

    try:
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        transcript = run_avsr_mp4(temp_path)
        return {"transcript": transcript}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
