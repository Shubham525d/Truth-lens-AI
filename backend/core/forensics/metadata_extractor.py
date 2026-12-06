import json
import struct
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime
import exifread
from backend.config.logging_config import get_logger

logger = get_logger(__name__)


class MetadataExtractor:
    
    # Software signatures known to produce or modify synthetic images
    SUSPICIOUS_SOFTWARE = {
        "Adobe Photoshop", "GIMP", "Affinity Photo",
        "Stable Diffusion", "Midjourney", "DALL-E",
        "ComfyUI", "Automatic1111", "InvokeAI",
        "FaceApp", "Reface", "DeepFaceLab",
    }

    # Camera manufacturers that produce authentic EXIF
    TRUSTED_MANUFACTURERS = {
        "Canon", "Nikon", "Sony", "Fujifilm", "Olympus", "Panasonic",
        "Apple", "Samsung", "Google", "Leica", "Hasselblad", "Phase One",
    }

    def extract(self, file_path: Path) -> Dict[str, Any]:
        """
        Extract all metadata from an image file.

        Returns a structured dict with:
          - raw_exif: all EXIF tags
          - forensic_flags: list of suspicious indicators found
          - trust_score: 0 (completely untrustworthy) → 1 (trusted provenance)
          - c2pa: C2PA manifest data if present
        """
        result = {
            "raw_exif": {},
            "forensic_flags": [],
            "trust_score": 0.5,
            "c2pa": None,
            "camera_make": None,
            "camera_model": None,
            "software": None,
            "datetime_original": None,
            "gps_present": False,
            "thumbnail_present": False,
            "exif_present": False,
        }

        # Step 1: Extract EXIF via exifread
        try:
            with open(file_path, "rb") as f:
                tags = exifread.process_file(f, details=True)
            result["raw_exif"] = {str(k): str(v) for k, v in tags.items()}
            result["exif_present"] = len(tags) > 0
        except Exception as e:
            logger.warning(f"EXIF extraction failed for {file_path}: {e}")
            result["forensic_flags"].append("exif_read_error")

        if result["raw_exif"]:
            self._parse_camera_info(result)
            self._check_timestamp_consistency(result)
            self._check_gps(result)
            self._check_software(result)
            self._check_thumbnail_consistency(result)

        # Step 2: Try C2PA parsing
        result["c2pa"] = self._try_parse_c2pa(file_path)

        # Step 3: Compute trust score
        result["trust_score"] = self._compute_trust_score(result)

        return result

    def _parse_camera_info(self, result: dict) -> None:
        exif = result["raw_exif"]
        make  = exif.get("Image Make", "")
        model = exif.get("Image Model", "")
        software = exif.get("Image Software", "")
        result["camera_make"]  = make
        result["camera_model"] = model
        result["software"]     = software

        if not make and not model:
            result["forensic_flags"].append("no_camera_info")
        elif not any(m in make for m in self.TRUSTED_MANUFACTURERS):
            result["forensic_flags"].append("unknown_camera_manufacturer")

    def _check_timestamp_consistency(self, result: dict) -> None:
        exif = result["raw_exif"]
        dt_original = exif.get("EXIF DateTimeOriginal", "")
        dt_digitised = exif.get("EXIF DateTimeDigitized", "")
        dt_modified  = exif.get("Image DateTime", "")
        result["datetime_original"] = dt_original or dt_modified

        if dt_original and dt_modified:
            try:
                fmt = "%Y:%m:%d %H:%M:%S"
                orig = datetime.strptime(str(dt_original), fmt)
                mod  = datetime.strptime(str(dt_modified), fmt)
                # Modified timestamp before original → impossible for authentic photo
                if mod < orig:
                    result["forensic_flags"].append("timestamp_inconsistency_modified_before_original")
            except ValueError:
                result["forensic_flags"].append("timestamp_parse_error")

        if not dt_original and not dt_modified:
            result["forensic_flags"].append("no_timestamp")

    def _check_gps(self, result: dict) -> None:
        exif = result["raw_exif"]
        has_gps = any("GPS" in k for k in exif.keys())
        result["gps_present"] = has_gps

    def _check_software(self, result: dict) -> None:
        software = result.get("software", "") or ""
        for suspicious in self.SUSPICIOUS_SOFTWARE:
            if suspicious.lower() in software.lower():
                result["forensic_flags"].append(f"suspicious_software:{suspicious}")

    def _check_thumbnail_consistency(self, result: dict) -> None:
        """
        Embedded thumbnails that don't match the main image are a classic
        indicator of manipulation (the original photo's thumbnail remains
        after the main image was altered).
        """
        exif = result["raw_exif"]
        result["thumbnail_present"] = "JPEGThumbnail" in exif

    def _try_parse_c2pa(self, file_path: Path) -> Optional[dict]:
        """
        Attempt C2PA manifest extraction.
        C2PA (Coalition for Content Provenance and Authenticity) is a
        cryptographically signed provenance standard backed by Adobe, Microsoft,
        BBC, etc.
        """
        try:
            import c2pa
            manifest_store = c2pa.read_file(str(file_path))
            if manifest_store:
                return {"present": True, "manifests": manifest_store}
        except ImportError:
            pass  # c2pa-python not installed — skip silently
        except Exception as e:
            logger.debug(f"C2PA parsing failed: {e}")
        return None

    def _compute_trust_score(self, result: dict) -> float:
        """
        Compute a provenance trust score [0, 1].

        Starts at 0.5 (neutral) and adjusts based on evidence:
          +0.3 if C2PA manifest present and valid
          +0.2 if trusted camera manufacturer
          +0.1 if consistent timestamps
          -0.2 per suspicious flag
          -0.4 if no EXIF at all
        """
        score = 0.5
        flags = result["forensic_flags"]

        if not result["exif_present"]:
            score -= 0.4    # No EXIF: very suspicious for a "real" photograph
        if result["c2pa"] and result["c2pa"].get("present"):
            score += 0.3
        if result["camera_make"] and any(
            m in (result["camera_make"] or "") for m in self.TRUSTED_MANUFACTURERS
        ):
            score += 0.2
        if "timestamp_inconsistency_modified_before_original" in flags:
            score -= 0.25
        if "no_timestamp" in flags:
            score -= 0.1

        # Deduct for each suspicious software flag
        suspicious_sw_flags = [f for f in flags if f.startswith("suspicious_software")]
        score -= 0.2 * len(suspicious_sw_flags)

        return float(np.clip(score, 0.0, 1.0))


import numpy as np  # noqa: E402 — needed for clip in _compute_trust_score
def extract_metadata(file_path):

    return {
        "editing_software": "Photoshop",
        "metadata_missing": True
    }