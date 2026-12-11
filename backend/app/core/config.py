import os
from pathlib import Path
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent.parent
WORKSPACE_DIR = BASE_DIR.parent

STORAGE_DIR = WORKSPACE_DIR / "storage"
GENERATED_DIR = WORKSPACE_DIR / "generated"

STORAGE_DIR.mkdir(parents=True, exist_ok=True)
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

class Settings(BaseModel):
    PROJECT_NAME: str = "CNC Handwriting Studio"
    API_V1_STR: str = "/api"
    DEFAULT_PAGE_WIDTH_MM: float = 210.0  # A4
    DEFAULT_PAGE_HEIGHT_MM: float = 297.0
    DEFAULT_WORK_AREA_X_MAX: float = 300.0
    DEFAULT_WORK_AREA_Y_MAX: float = 220.0
    DEFAULT_FEED_RATE_DRAW: float = 1800.0  # mm/min
    DEFAULT_FEED_RATE_TRAVEL: float = 3000.0  # mm/min
    DEFAULT_PEN_UP_Z: float = 5.0
    DEFAULT_PEN_DOWN_Z: float = 0.0
    DEFAULT_SERVO_UP_PWM: int = 1500
    DEFAULT_SERVO_DOWN_PWM: int = 1000

settings = Settings()
