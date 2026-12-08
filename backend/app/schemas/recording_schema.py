from typing import Optional
from pydantic import BaseModel


# ================= START =================
class StartRecordingRequest(BaseModel):
    session_id: str
    recording_format: Optional[str] = None


# ================= STOP =================
class StopRecordingRequest(BaseModel):
    session_id: str