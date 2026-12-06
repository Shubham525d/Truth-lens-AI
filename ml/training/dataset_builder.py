import os
import csv
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import librosa
import numpy as np


class TruthLensDataset(Dataset):
    def __init__(self, metadata_csv, base_dir, modality='all', transform=None, audio_target_length=16000):
        """
        modality: 'face', 'lip', 'audio', or 'all'
        """
        self.base_dir = base_dir
        self.modality = modality
        self.audio_target_length = audio_target_length
        self.records = []

        # Default Transforms
        self.transform = transform if transform else transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.lip_transform = transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        with open(metadata_csv, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if modality == 'face' and not row.get('face_path'):
                    continue
                if modality == 'lip' and not row.get('lip_path'):
                    continue
                if modality == 'audio' and not row.get('audio_path'):
                    continue
                self.records.append(row)

    def _resolve_path(self, rel_path):
        normalized = rel_path.strip().replace("\\", "/")
        return os.path.join(self.base_dir, *normalized.split("/"))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        label = int(record['label'])
        raw_manip = str(record.get('manipulation_type', '')).strip()
        manip_type = int(raw_manip) if raw_manip.isdigit() else 0

        result = {
            'label': torch.tensor(label, dtype=torch.float32),
            'manip_type': torch.tensor(manip_type, dtype=torch.long)
        }

        if self.modality in ['face', 'all']:
            face_rel = record.get('face_path', '').strip()
            face_tensor = torch.zeros(3, 224, 224, dtype=torch.float32)
            has_face = False
            if face_rel:
                path = self._resolve_path(face_rel)
                if os.path.exists(path):
                    try:
                        img = Image.open(path).convert('RGB')
                        face_tensor = self.transform(img)
                        has_face = True
                    except Exception:
                        pass
            result['face'] = face_tensor
            result['has_face'] = torch.tensor(has_face, dtype=torch.bool)

        if self.modality in ['lip', 'all']:
            lip_rel = record.get('lip_path', '').strip()
            lip_tensor_seq = torch.zeros(3, 16, 112, 112, dtype=torch.float32)
            has_lip = False
            if lip_rel:
                path = self._resolve_path(lip_rel)
                if os.path.exists(path):
                    try:
                        img = Image.open(path).convert('RGB')
                        lip_tensor = self.lip_transform(img)  # (3, 112, 112)
                        lip_tensor_seq = lip_tensor.unsqueeze(1).repeat(1, 16, 1, 1)  # (3, 16, 112, 112)
                        has_lip = True
                    except Exception:
                        pass
            result['lip'] = lip_tensor_seq
            result['has_lip'] = torch.tensor(has_lip, dtype=torch.bool)

        if self.modality in ['audio', 'all']:
            audio_rel = record.get('audio_path', '').strip()
            wav = np.zeros(self.audio_target_length, dtype=np.float32)
            has_audio = False
            if audio_rel:
                path = self._resolve_path(audio_rel)
                if os.path.exists(path):
                    try:
                        loaded, _ = librosa.load(path, sr=16000)
                        if len(loaded) > 0:
                            wav = loaded
                            has_audio = True
                    except Exception:
                        pass

            if len(wav) < self.audio_target_length:
                pad_len = self.audio_target_length - len(wav)
                wav = np.pad(wav, (0, pad_len), 'constant')
            else:
                wav = wav[:self.audio_target_length]
            result['audio'] = torch.tensor(wav, dtype=torch.float32)
            result['has_audio'] = torch.tensor(has_audio, dtype=torch.bool)

        return result


def get_dataloader(csv_path, base_dir, modality, batch_size=16, shuffle=True, num_workers=0, pin_memory=False, drop_last=False):
    dataset = TruthLensDataset(csv_path, base_dir, modality)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last
    )
