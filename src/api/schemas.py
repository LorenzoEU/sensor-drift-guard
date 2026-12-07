import math

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SensorReadingRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    unit_id: str = Field(default="engine-001", max_length=64)
    s_2: float = Field(..., description="LPC outlet temperature (R)")
    s_3: float = Field(..., description="HPC outlet temperature (R)")
    s_4: float = Field(..., description="LPT outlet temperature (R)")
    s_7: float = Field(..., description="HPC outlet pressure (psia)")
    s_8: float = Field(..., description="Physical fan speed (rpm)")
    s_9: float = Field(..., description="Physical core speed (rpm)")
    s_11: float = Field(..., description="HPC outlet static pressure (psia)")
    s_12: float = Field(..., description="Ratio of fuel flow to Ps30 (pps/psi)")
    s_13: float = Field(..., description="Corrected fan speed (rpm)")
    s_14: float = Field(..., description="Corrected core speed (rpm)")
    s_15: float = Field(..., description="Bypass ratio")
    s_17: float = Field(..., description="Bleed enthalpy")
    s_20: float = Field(..., description="HPT coolant bleed (lbm/s)")
    s_21: float = Field(..., description="LPT coolant bleed (lbm/s)")

    # Intercetta campi prima di validazione
    @field_validator("*", mode="before")
    @classmethod
    def reject_nan_or_inf(cls, value, info):
        if info.field_name == "unit_id":
            return value
        if isinstance(value, (int, float)) and not math.isfinite(value):
            raise ValueError(f"Il sensore {info.field_name} contiene NaN o Inf.")
        return value


# Definisce i campi del predittore
class PredictionResponse(BaseModel):
    unit_id: str
    predicted_rul: float
    model_version: str
    latency_ms: float
    shadow_executed: bool
