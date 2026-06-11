from dataclasses import dataclass
from typing import Any, Optional
from .enums import EventType

@dataclass
class TaskEvent:
    event_type: EventType
    task_id:    str
    result:     Any             = None
    error:      Optional[str]   = None
    timestamp:  float           = 0.0   # set by worker at emit time
