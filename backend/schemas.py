from pydantic import BaseModel, Field
from typing import List, Optional

class Region(BaseModel):
    # Normalized coordinates: values between 0 and 1
    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)
    x2: float = Field(ge=0, le=1)
    y2: float = Field(ge=0, le=1)
    reason: str = "Unclear visual detail"
    priority: float = Field(default=0.5, ge=0, le=1)

class Component(BaseModel):
    id: str
    type: str
    terminals: List[str] = Field(default_factory=list)
    state: Optional[str] = None
    label: Optional[str] = None
    confidence: float = Field(default=0.5, ge=0, le=1)
    evidence: Optional[str] = None

class CircuitGraph(BaseModel):
    nodes: List[str] = Field(default_factory=list)
    components: List[Component] = Field(default_factory=list)
    battery_positive_node: Optional[str] = None
    battery_negative_node: Optional[str] = None
    notes: List[str] = Field(default_factory=list)

class InspectionResult(BaseModel):
    summary: str
    uncertain_regions: List[Region] = Field(default_factory=list)
    observations: List[str] = Field(default_factory=list)

class PipelineResult(BaseModel):
    status: str
    inspection: dict
    zooms: list
    circuit_graph: dict
    verification: dict
    explanation: str
    warnings: list
