"""Unit tests for MetadataExtractor."""
import json
import pytest
import cv2
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock
from backend.core.forensics.metadata_extractor import MetadataExtractor


@pytest.fixture
def extractor():
    return MetadataExtractor()


@pytest.fixture
def jpeg_file(tmp_path):
    """Write a real JPEG file with no embedded EXIF (simulating an AI-generated image)."""
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    path = tmp_path / "test_no_exif.jpg"
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path


@pytest.fixture
def png_file(tmp_path):
    """PNG file — lossless, typically no EXIF."""
    img = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    path = tmp_path / "test.png"
    cv2.imwrite(str(path), img)
    return path


class TestMetadataExtractor:

    def test_extract_returns_dict(self, extractor, jpeg_file):
        result = extractor.extract(jpeg_file)
        assert isinstance(result, dict)

    def test_required_keys_present(self, extractor, jpeg_file):
        result = extractor.extract(jpeg_file)
        required = {
            "raw_exif", "forensic_flags", "trust_score",
            "c2pa", "exif_present", "gps_present",
        }
        assert required.issubset(result.keys())

    def test_trust_score_in_range(self, extractor, jpeg_file):
        result = extractor.extract(jpeg_file)
        assert 0.0 <= result["trust_score"] <= 1.0

    def test_no_exif_lowers_trust(self, extractor, jpeg_file):
        """Image with no EXIF should have trust_score < 0.5."""
        result = extractor.extract(jpeg_file)
        # Our test JPEG has no embedded EXIF
        if not result["exif_present"]:
            assert result["trust_score"] < 0.5, (
                f"No-EXIF image has trust_score={result['trust_score']}, expected < 0.5"
            )

    def test_forensic_flags_is_list(self, extractor, jpeg_file):
        result = extractor.extract(jpeg_file)
        assert isinstance(result["forensic_flags"], list)

    def test_png_file_does_not_crash(self, extractor, png_file):
        result = extractor.extract(png_file)
        assert isinstance(result, dict)
        assert 0.0 <= result["trust_score"] <= 1.0

    def test_suspicious_software_detected(self, extractor, tmp_path):
        """Simulate EXIF with Photoshop software tag."""
        jpeg = tmp_path / "photoshop.jpg"
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        cv2.imwrite(str(jpeg), img)

        mock_tags = {"Image Software": "Adobe Photoshop 2024"}
        with patch("exifread.process_file", return_value=mock_tags):
            result = extractor.extract(jpeg)

        suspicious = [f for f in result["forensic_flags"] if "suspicious_software" in f]
        assert len(suspicious) > 0, "Photoshop software should trigger suspicious_software flag"

    def test_trusted_manufacturer_raises_trust(self, extractor, tmp_path):
        jpeg = tmp_path / "canon.jpg"
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        cv2.imwrite(str(jpeg), img)

        mock_tags = {
            "Image Make": "Canon",
            "Image Model": "EOS R5",
            "EXIF DateTimeOriginal": "2024:06:15 10:30:00",
            "Image DateTime": "2024:06:15 10:30:00",
        }
        with patch("exifread.process_file", return_value=mock_tags):
            result = extractor.extract(jpeg)

        assert result["trust_score"] >= 0.5

    def test_timestamp_inconsistency_flagged(self, extractor, tmp_path):
        """Modified timestamp before original timestamp should be flagged."""
        jpeg = tmp_path / "bad_timestamp.jpg"
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        cv2.imwrite(str(jpeg), img)

        mock_tags = {
            "Image Make": "Nikon",
            "EXIF DateTimeOriginal": "2024:06:15 10:30:00",
            "Image DateTime": "2024:01:01 00:00:00",   # Modified BEFORE original
        }
        with patch("exifread.process_file", return_value=mock_tags):
            result = extractor.extract(jpeg)

        assert "timestamp_inconsistency_modified_before_original" in result["forensic_flags"]

    def test_missing_file_raises(self, extractor, tmp_path):
        missing = tmp_path / "does_not_exist.jpg"
        with pytest.raises(Exception):
            extractor.extract(missing)

    def test_c2pa_none_when_library_missing(self, extractor, jpeg_file):
        """Should gracefully return None for C2PA when library not installed."""
        with patch.dict("sys.modules", {"c2pa": None}):
            result = extractor.extract(jpeg_file)
        assert result["c2pa"] is None
