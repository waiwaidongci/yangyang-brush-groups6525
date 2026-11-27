from sqlalchemy import JSON, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class Run(Base):
    __tablename__ = 'analysis_runs'

    id: Mapped[int] = mapped_column(primary_key=True)
    label: Mapped[str] = mapped_column(String(140))
    dataset_id: Mapped[int] = mapped_column(ForeignKey('datasets.id'), index=True)
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), index=True)
    settings: Mapped[dict] = mapped_column(JSON)
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text)

    # --- 多起点续跑 / 并发围栏 / 幂等 ---
    # 幂等键：同键重试返回首次运行，不产生第二条运行结果。
    idempotency_key: Mapped[str | None] = mapped_column(String(80), unique=True,
                                                         nullable=True, index=True)
    # 围栏纪元：每次认领/接手单调 +1；旧纪元的进度上报被拒绝。
    epoch: Mapped[int] = mapped_column(Integer, default=0, nullable=False, server_default='0')
    owner: Mapped[str | None] = mapped_column(String(140), nullable=True)
    # CheckpointBook 的 JSON 快照（含每个起点最后保存的一轮）。
    progress_state: Mapped[dict | None] = mapped_column('progress', JSON, nullable=True)
    selected_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
