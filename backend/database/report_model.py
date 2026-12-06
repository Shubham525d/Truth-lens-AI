from sqlalchemy import Column
from sqlalchemy import Integer
from sqlalchemy import String
from sqlalchemy import Float

from backend.database.base import Base


class ReportModel(Base):

    __tablename__ = "reports"

    id = Column(Integer, primary_key=True)

    filename = Column(String)

    prediction = Column(String)

    confidence = Column(Float)

    risk_level = Column(String)

    pdf_path = Column(String)

    heatmap_path = Column(String)
    