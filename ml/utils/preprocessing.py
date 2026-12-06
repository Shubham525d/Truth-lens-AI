import os
import cv2
import csv
import argparse
import subprocess
import mediapipe as mp
from tqdm import tqdm

# ======================================
# PATH CONFIGURATION
# ======================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DIR = os.path.join(BASE_DIR, "dataset", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "dataset", "processed")
METADATA_DIR = os.path.join(PROCESSED_DIR, "metadata")
METADATA_FILE = os.path.join(METADATA_DIR, "master_metadata.csv")

# Ensure processed directories exist
MODALITIES = ["audio", "faces", "lips"]
CLASSES = ["real", "fake"]

for mod in MODALITIES:
    for cls in CLASSES:
        os.makedirs(os.path.join(PROCESSED_DIR, mod, cls), exist_ok=True)
os.makedirs(METADATA_DIR, exist_ok=True)

# ======================================
# MEDIAPIPE INITIALIZATION
# ======================================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True)


def to_posix_relpath(path):
    """Return a cross-platform forward-slash relative path for CSV storage."""
    if not path:
        return ""
    return os.path.relpath(path, BASE_DIR).replace("\\", "/")


# ======================================
# EXTRACTION FUNCTIONS
# ======================================

def extract_audio(video_path, audio_out_path, skip_existing=True):
    """Extract 16kHz mono PCM audio from media using ffmpeg."""
    if skip_existing and os.path.exists(audio_out_path) and os.path.getsize(audio_out_path) > 0:
        return True
    command = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        audio_out_path
    ]
    try:
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return os.path.exists(audio_out_path) and os.path.getsize(audio_out_path) > 0
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def extract_face_and_lips(video_path, face_out_path, lip_out_path, skip_existing=True):
    """Extract a face crop and a lip crop, trying multiple frames if detection fails."""
    if (
        skip_existing
        and os.path.exists(face_out_path) and os.path.getsize(face_out_path) > 0
        and os.path.exists(lip_out_path) and os.path.getsize(lip_out_path) > 0
    ):
        return True

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return False

    # Sample 5 uniformly spaced frames
    frame_indices = [
        total_frames // 6,
        total_frames // 3,
        total_frames // 2,
        (total_frames * 2) // 3,
        (total_frames * 5) // 6
    ]

    success = False
    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            continue  # Try next frame

        h, w, _ = frame.shape
        landmarks = results.multi_face_landmarks[0]

        # Face Bounding Box
        x_coords = [lm.x * w for lm in landmarks.landmark]
        y_coords = [lm.y * h for lm in landmarks.landmark]

        margin = 50
        x_min, x_max = max(0, int(min(x_coords)) - margin), min(w, int(max(x_coords)) + margin)
        y_min, y_max = max(0, int(min(y_coords)) - margin), min(h, int(max(y_coords)) + margin)

        face_crop = frame[y_min:y_max, x_min:x_max]
        if face_crop.size == 0:
            continue

        # Lip Bounding Box
        lip_indices = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409]
        lip_x = [landmarks.landmark[i].x * w for i in lip_indices]
        lip_y = [landmarks.landmark[i].y * h for i in lip_indices]

        lip_margin = 15
        l_xmin, l_xmax = max(0, int(min(lip_x)) - lip_margin), min(w, int(max(lip_x)) + lip_margin)
        l_ymin, l_ymax = max(0, int(min(lip_y)) - lip_margin), min(h, int(max(lip_y)) + lip_margin)

        lip_crop = frame[l_ymin:l_ymax, l_xmin:l_xmax]
        if lip_crop.size == 0:
            continue

        cv2.imwrite(face_out_path, face_crop)
        cv2.imwrite(lip_out_path, lip_crop)
        success = True
        break  # Successfully extracted, stop trying more frames

    cap.release()
    return success


# ======================================
# DATASET PARSERS
# ======================================

def process_video_file(file_path, dataset_name, cls, unique_stem, metadata_records, manip_type, skip_existing=True):
    label = 0 if cls == "real" else 1
    audio_out = os.path.join(PROCESSED_DIR, "audio", cls, f"{dataset_name}_{unique_stem}.wav")
    face_out = os.path.join(PROCESSED_DIR, "faces", cls, f"{dataset_name}_{unique_stem}.jpg")
    lip_out = os.path.join(PROCESSED_DIR, "lips", cls, f"{dataset_name}_{unique_stem}.jpg")

    has_audio = extract_audio(file_path, audio_out, skip_existing=skip_existing)
    has_visual = extract_face_and_lips(file_path, face_out, lip_out, skip_existing=skip_existing)

    if not has_visual:
        face_out = ""
        lip_out = ""
    if not has_audio:
        audio_out = ""

    if audio_out or face_out or lip_out:
        metadata_records.append({
            "dataset": dataset_name,
            "label": label,
            "manipulation_type": manip_type,
            "face_path": to_posix_relpath(face_out),
            "lip_path": to_posix_relpath(lip_out),
            "audio_path": to_posix_relpath(audio_out)
        })
        return True
    return False


def parse_celeb_df(dataset_path, metadata_records, max_per_subset, skip_existing=True):
    print("Parsing Celeb-DF-v2...")
    for folder in ["Celeb-real", "YouTube-real", "Celeb-synthesis"]:
        folder_path = os.path.join(dataset_path, folder)
        if not os.path.isdir(folder_path):
            continue
        cls = "real" if "real" in folder else "fake"
        manip_type = 0 if cls == "real" else 1  # Face Swap

        files = sorted([f for f in os.listdir(folder_path) if f.endswith('.mp4')])
        count = 0
        for file_name in tqdm(files, desc=f"Celeb-DF ({folder})"):
            path = os.path.join(folder_path, file_name)
            base = os.path.splitext(file_name)[0]
            unique_stem = f"{folder}_{base}"
            if process_video_file(path, "Celeb-DF", cls, unique_stem, metadata_records, manip_type, skip_existing):
                count += 1
            if count >= max_per_subset:
                break


def parse_faceforensics(dataset_path, metadata_records, max_per_subset, skip_existing=True):
    print("Parsing FaceForensics++...")
    subdirs = {
        "original": ("real", 0),
        "Deepfakes": ("fake", 1),          # Face Swap
        "DeepFakeDetection": ("fake", 1),  # Face Swap
        "Face2Face": ("fake", 2),          # Face Reenactment
        "FaceShifter": ("fake", 1),        # Face Swap
        "FaceSwap": ("fake", 1),           # Face Swap
        "NeuralTextures": ("fake", 2)      # Face Reenactment
    }
    for folder, (cls, manip_type) in subdirs.items():
        folder_path = os.path.join(dataset_path, folder)
        if not os.path.isdir(folder_path):
            continue

        files = sorted([f for f in os.listdir(folder_path) if f.endswith('.mp4')])
        count = 0
        for file_name in tqdm(files, desc=f"FF++ ({folder})"):
            path = os.path.join(folder_path, file_name)
            base = os.path.splitext(file_name)[0]
            # Include subset folder name to prevent collisions across FF++ methods (e.g. 000_003.mp4)
            unique_stem = f"{folder}_{base}"
            if process_video_file(path, "FaceForensics", cls, unique_stem, metadata_records, manip_type, skip_existing):
                count += 1
            if count >= max_per_subset:
                break


def parse_fakeavceleb(dataset_path, metadata_records, max_per_subset, skip_existing=True):
    print("Parsing FakeAVCeleb...")
    subsets = {
        "RealVideo-RealAudio": ("real", 0),
        "FakeVideo-FakeAudio": ("fake", 3),  # Audio-Visual / Lip-Sync
        "FakeVideo-RealAudio": ("fake", 1),  # Face Swap
        "RealVideo-FakeAudio": ("fake", 4),  # Voice Clone
    }
    for folder, (cls, manip_type) in subsets.items():
        folder_path = os.path.join(dataset_path, folder)
        if not os.path.isdir(folder_path):
            continue

        all_files = []
        for root, _, files in os.walk(folder_path):
            for file_name in files:
                if file_name.endswith('.mp4'):
                    all_files.append((root, file_name))
        all_files.sort()

        count = 0
        for root, file_name in tqdm(all_files, desc=f"FakeAVCeleb ({folder})"):
            path = os.path.join(root, file_name)
            base = os.path.splitext(file_name)[0]
            actor_id = os.path.basename(root)
            unique_stem = f"{folder}_{actor_id}_{base}"
            if process_video_file(path, "FakeAVCeleb", cls, unique_stem, metadata_records, manip_type, skip_existing):
                count += 1
            if count >= max_per_subset:
                break


def parse_asvspoof(dataset_path, metadata_records, max_per_subset, skip_existing=True):
    print("Parsing ASVspoof2019...")
    audio_dir = os.path.join(dataset_path, "ASVspoof2019_LA_train", "flac")
    protocol_file = os.path.join(dataset_path, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.train.trn.txt")

    if not os.path.exists(audio_dir) or not os.path.exists(protocol_file):
        print("  Missing ASVspoof directories or protocols.")
        return

    real_count = 0
    fake_count = 0

    with open(protocol_file, 'r') as f:
        lines = f.readlines()

    for line in tqdm(lines, desc="ASVspoof2019"):
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        file_id = parts[1]
        label_str = parts[4]  # 'bonafide' or 'spoof'

        cls = "real" if label_str == "bonafide" else "fake"
        manip_type = 0 if cls == "real" else 4  # Voice Clone

        if cls == "real" and real_count >= max_per_subset:
            continue
        if cls == "fake" and fake_count >= max_per_subset:
            continue

        flac_path = os.path.join(audio_dir, f"{file_id}.flac")
        if not os.path.exists(flac_path):
            flac_path = os.path.join(audio_dir, f"{file_id}.wav")
            if not os.path.exists(flac_path):
                continue

        audio_out = os.path.join(PROCESSED_DIR, "audio", cls, f"ASVspoof_{file_id}.wav")

        if not extract_audio(flac_path, audio_out, skip_existing=skip_existing):
            continue

        metadata_records.append({
            "dataset": "ASVspoof",
            "label": 0 if cls == "real" else 1,
            "manipulation_type": manip_type,
            "face_path": "",
            "lip_path": "",
            "audio_path": to_posix_relpath(audio_out)
        })

        if cls == "real":
            real_count += 1
        else:
            fake_count += 1

        if real_count >= max_per_subset and fake_count >= max_per_subset:
            break


def run_pipeline(max_per_subset=float('inf'), skip_existing=True):
    metadata_records = []

    if not os.path.exists(RAW_DIR):
        print(f"Raw directory not found: {RAW_DIR}")
        return

    print(f"Starting specialized dataset preprocessing pipeline (max_per_subset={max_per_subset})...")

    parse_celeb_df(os.path.join(RAW_DIR, "Celeb-DF-v2"), metadata_records, max_per_subset, skip_existing)
    parse_faceforensics(os.path.join(RAW_DIR, "FaceForensics++_C23"), metadata_records, max_per_subset, skip_existing)
    parse_fakeavceleb(os.path.join(RAW_DIR, "FakeAVCeleb_v1.2"), metadata_records, max_per_subset, skip_existing)
    parse_asvspoof(os.path.join(RAW_DIR, "ASVspoof2019_LA"), metadata_records, max_per_subset, skip_existing)

    # Write Metadata
    with open(METADATA_FILE, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "label", "manipulation_type", "face_path", "lip_path", "audio_path"])
        writer.writeheader()
        writer.writerows(metadata_records)

    print(f"\nPreprocessing complete! {len(metadata_records)} total records written to {METADATA_FILE}")

    # Advanced Audit logic
    print("\n--- DATASET AUDIT ---")
    print(f"{'Dataset':<20} {'Real':<10} {'Fake':<10}")
    print("-" * 40)

    totals = {"real": 0, "fake": 0}
    for dataset in ["Celeb-DF", "FaceForensics", "FakeAVCeleb", "ASVspoof"]:
        d_real = sum(1 for r in metadata_records if r["dataset"] == dataset and r["label"] == 0)
        d_fake = sum(1 for r in metadata_records if r["dataset"] == dataset and r["label"] == 1)
        totals["real"] += d_real
        totals["fake"] += d_fake
        print(f"{dataset:<20} {d_real:<10} {d_fake:<10}")

    print("-" * 40)
    print(f"{'TOTAL':<20} {totals['real']:<10} {totals['fake']:<10}")
    print("-" * 40)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TruthLens AI Dataset Preprocessing Pipeline")
    parser.add_argument("--max-per-subset", type=int, default=None, help="Optional cap per subset (default: process all)")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract files even if already present")
    args = parser.parse_args()

    cap = float('inf') if args.max_per_subset is None else args.max_per_subset
    run_pipeline(max_per_subset=cap, skip_existing=not args.overwrite)