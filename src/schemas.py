from typing import List
from pydantic import BaseModel, Field


class Deliverable(BaseModel):
    """One row in the project scope table."""
    task_name: str
    category: str
    assigned_role: str
    estimated_hours: float = Field(ge=0)
    hourly_rate: float = Field(ge=0)
    rationale: str


class ProposalScope(BaseModel):
    """The full structured scope the AI returns for one client."""
    client_name: str
    project_summary: str
    deliverables: List[Deliverable]
    timeline_weeks: int = Field(ge=1)
    assumptions: List[str]
    scope_creep_risks: List[str]
    clarifying_questions_for_client: List[str]