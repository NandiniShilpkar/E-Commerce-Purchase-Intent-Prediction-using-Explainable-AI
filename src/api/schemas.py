"""API request and response schemas."""

from typing import Literal

from pydantic import BaseModel, Field


class SessionRequest(BaseModel):
    Administrative: int = Field(ge=0)
    Administrative_Duration: float = Field(ge=0)
    Informational: int = Field(ge=0)
    Informational_Duration: float = Field(ge=0)
    ProductRelated: int = Field(ge=0)
    ProductRelated_Duration: float = Field(ge=0)
    BounceRates: float = Field(ge=0, le=1)
    ExitRates: float = Field(ge=0, le=1)
    PageValues: float = Field(ge=0)
    SpecialDay: float = Field(ge=0, le=1)
    Month: str
    OperatingSystems: int
    Browser: int
    Region: int
    TrafficType: int
    VisitorType: Literal["Returning_Visitor", "New_Visitor", "Other"]
    Weekend: bool


class Contributor(BaseModel):
    feature: str
    contribution: float


class PredictionResponse(BaseModel):
    prediction: Literal["Purchase", "No Purchase"]
    converted: int
    conversion_probability: float
    confidence: Literal["High", "Medium", "Low"]
    threshold: float
    top_contributing_features: list[Contributor]
