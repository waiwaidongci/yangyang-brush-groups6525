"""多起点续跑、围栏接手与进度上报的服务层。

领域逻辑全部在 :class:`src.domain.checkpoints.CheckpointBook`；这里只负责把
JSON 快照持久化到 ``analysis_runs.progress`` 并维护运行状态。
"""

from __future__ import annotations

from fastapi import HTTPException
from sqlalchemy import select

from src.constants.workflow import RunStatus
from src.domain.checkpoints import CheckpointBook
from src.models.run import Run
from src.services.catalog import get_dataset


def load_run(session, run_id: int) -> Run:
    run = session.get(Run, run_id)
    if run is None:
        raise LookupError('找不到运行')
    return run


def rows_for(session, run: Run):
    return get_dataset(session, run.dataset_id).rows


def book_for(session, run: Run) -> CheckpointBook:
    """从已保存快照还原检查点簿；没有快照时用原台账与参数新建。"""
    if run.progress_state:
        return CheckpointBook.from_snapshot(run.progress_state)
    rows = rows_for(session, run)
    return CheckpointBook(rows, run.settings or {})


def persist(run: Run, book: CheckpointBook):
    run.progress_state = book.snapshot()
    run.epoch = int(book.epoch)
    run.owner = book.owner
    run.selected_start = book.state.get('selected')


def claim(session, run_id: int, actor, worker: str | None = None,
          takeover: bool = False):
    run = load_run(session, run_id)
    book = book_for(session, run)
    name = worker or f'user-{actor.id}'
    lease = book.takeover(name) if takeover or int(book.epoch) > 0 else book.claim(name)
    persist(run, book)
    if run.status in (RunStatus.PENDING,):
        run.status = RunStatus.RUNNING
    session.commit()
    return {'run_id': run_id, 'lease': int(lease), 'token': int(lease),
            'epoch': lease.epoch, 'fence': lease.fence, 'generation': lease.generation,
            'owner': lease.owner, 'worker': lease.worker, 'takeover': takeover}


def report_progress(session, run_id: int, actor, payload: dict):
    run = load_run(session, run_id)
    book = book_for(session, run)
    data = dict(payload or {})
    strict = bool(data.pop('strict', False))
    receipt = book.report_progress(**_normalize_report(data), strict=strict)
    persist(run, book)
    if run.status == RunStatus.PENDING:
        run.status = RunStatus.RUNNING
    session.commit()
    return receipt.to_dict() if hasattr(receipt, 'to_dict') else dict(receipt)


def _normalize_report(data: dict) -> dict:
    """把常见别名字段归一到 report_progress 形参。"""
    if 'start' not in data:
        for key in ('start_number', 'number', 'start_id', 'start_index'):
            if key in data:
                data['start'] = data.pop(key)
                break
    if 'iteration' not in data:
        for key in ('round', 'round_number', 'completed_rounds', 'step', 'n'):
            if key in data:
                data['iteration'] = data.pop(key)
                break
    if 'token' not in data:
        for key in ('fence', 'epoch', 'generation', 'lease', 'fencing_token'):
            if key in data:
                data['token'] = data.pop(key)
                break
    return data


def progress(session, run_id: int, actor):
    run = load_run(session, run_id)
    book = book_for(session, run)
    info = book.progress_info()
    info.update({'run_id': run_id, 'epoch': book.epoch, 'owner': book.owner,
                 'status': run.status, 'selected_start': run.selected_start})
    return info


def resume(session, run_id: int, actor, interrupt_after=None):
    """从最后保存的轮次把所有起点续跑到齐套；齐套后产出正式结果。"""
    run = load_run(session, run_id)
    book = book_for(session, run)
    run.status = RunStatus.RUNNING
    book.run_pending(interrupt_after=interrupt_after)
    persist(run, book)
    if book.all_complete:
        result = book.build_result()
        run.result = result
        run.error = None
        run.status = RunStatus.COMPLETED
        run.selected_start = book.state.get('selected')
    session.commit()
    return {'run_id': run_id, 'status': run.status,
            'all_complete': book.all_complete, 'progress': book.progress_info(),
            'selected_start': run.selected_start}
