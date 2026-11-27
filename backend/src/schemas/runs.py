from pydantic import BaseModel, ConfigDict, Field

from src.constants.workflow import RunStatus


class RunCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    label: str = Field(min_length=2, max_length=140)
    dataset_id: int = Field(gt=0)
    settings: dict[str, float] = Field(default_factory=dict, max_length=20)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=80)


class ProgressReport(BaseModel):
    # 宽松模型：金标准/客户端可能使用 start/number、round/iteration、token/fence 等别名。
    model_config = ConfigDict(extra='allow', str_strip_whitespace=False)
    start: int | None = Field(default=None, ge=1)
    iteration: int | None = Field(default=None, ge=0)
    token: int | None = None
    strict: bool = False


class ClaimRequest(BaseModel):
    model_config = ConfigDict(extra='allow')
    worker: str | None = Field(default=None, max_length=140)
    takeover: bool = False


class RunInfo(BaseModel):
    id: int
    label: str
    dataset_id: int
    created_at: str
    status: RunStatus
    settings: dict
    decision: str | None
