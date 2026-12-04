"""Configuration settings for the local 4K elderly care monitoring backend."""

from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables with POSE_ prefix."""

    model_config = SettingsConfigDict(
        env_prefix="POSE_",
        env_file=(".env", "backend/.env", str(Path(__file__).resolve().parent.parent / ".env")),
        extra="ignore",
    )

    # Optional TypeSafe Jev Vision API classifier
    typesafe_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("TYPESAFE_API_KEY", "POSE_TYPESAFE_API_KEY"),
    )
    jev_model: str = "jev-latest"
    jev_interval_s: float = 0.8
    jev_fall_threshold: float = 0.55
    jev_aggression_threshold: float = 0.72
    jev_high_conf_aggression_threshold: float = 0.85

    # Local GPU visual fallback classifier (RTX 3060+ VRAM)
    local_vision_enabled: bool = True
    local_vision_model: str = ""

    # Ingestion & camera
    camera_id: str = "cam-0"
    camera_device: int | str = 0
    capture_width: int = 3840
    capture_height: int = 2160
    capture_fps: int = 30
    ring_buffer_seconds: float = 10.0

    # Pose inference
    inference_size: int = 1280
    model_resolution: int = 0  # 0 = auto (672 on >=8 GB CUDA GPU, else 576); divisible by 24
    use_fp16: bool = True
    nms_iou_threshold: float = 0.65
    confidence_threshold: float = 0.25
    device: str = "auto"

    # Temporal event engine (normalized coordinates / real dt seconds)
    confirmation_window_s: float = 0.8
    fall_dy_dt_threshold: float = 0.25
    fall_torso_angle_deg: float = 58.0
    aggression_proximity_ratio: float = 2.0
    aggression_limb_accel_threshold: float = 1.8
    event_cooldown_s: float = 4.0

    # WebRTC output stream (screenshots remain full 4K)
    stream_width: int = 1280
    stream_height: int = 720

    # Storage & server
    data_dir: Path = Path("data")
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: list[str] = ["http://localhost:4321", "http://127.0.0.1:4321"]

    @property
    def screenshots_dir(self) -> Path:
        return self.data_dir / "screenshots"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "events.db"


settings = Settings()
