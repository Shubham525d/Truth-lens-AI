from pydantic import BaseModel
from typing import List

class ForensicReport(BaseModel):
    media_type: str
    filename: str
    prediction: str
    confidence: float
    risk_level: str
    detected_indicators: List[str]
    recommendation: str
    processing_time: float
    timestamp: str