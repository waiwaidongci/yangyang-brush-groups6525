from fastapi import APIRouter, Header
from sqlalchemy import select

from src.constants.workflow import RunStatus
from src.controllers.dependencies import Actor, Admin, Db, Writer
from src.controllers.report import report_csv, report_detail
from src.schemas.reviews import ReviewCreate, ReviewInfo
from src.schemas.runs import ClaimRequest, ProgressReport, RunCreate, RunInfo
from src.services import checkpoint_runs, reviews, runs

router = APIRouter(prefix='/runs')


@router.get('', response_model=list[RunInfo])
def list_all(session: Db, actor: Actor):
    return runs.list_runs(session, actor)


@router.post('', response_model=RunInfo, status_code=201)
def create(payload: RunCreate, session: Db, actor: Writer,
           idempotency_key: str | None = Header(default=None, alias='Idempotency-Key')):
    return runs.create_run(session, payload, actor, idempotency_key)


@router.get('/{run_id}')
def detail(run_id: int, session: Db, actor: Actor):
    return report_detail(session, run_id, actor)


@router.post('/{run_id}/review', response_model=ReviewInfo, status_code=201)
def review(run_id: int, payload: ReviewCreate, session: Db, actor: Admin):
    return reviews.submit(session, run_id, payload, actor)


@router.get('/{run_id}/export/{key}')
def export(run_id: int, key: str, session: Db, actor: Actor):
    return report_csv(session, run_id, key, actor)


# ---------------------------------------------------------------------------
# 多起点续跑 / 并发接手 / 进度围栏
# ---------------------------------------------------------------------------

@router.get('/{run_id}/progress')
def get_progress(run_id: int, session: Db, actor: Actor):
    return checkpoint_runs.progress(session, run_id, actor)


@router.post('/{run_id}/claim')
def claim(run_id: int, session: Db, actor: Writer, payload: ClaimRequest | None = None):
    payload = payload or ClaimRequest()
    return checkpoint_runs.claim(session, run_id, actor, payload.worker, payload.takeover)


@router.post('/{run_id}/takeover')
def takeover(run_id: int, session: Db, actor: Writer, payload: ClaimRequest | None = None):
    payload = payload or ClaimRequest()
    return checkpoint_runs.claim(session, run_id, actor, payload.worker, True)


@router.post('/{run_id}/heartbeat')
def heartbeat(run_id: int, payload: ProgressReport, session: Db, actor: Writer):
    # 心跳复用进度上报的令牌校验，但不推进轮次。
    run = checkpoint_runs.load_run(session, run_id)
    book = checkpoint_runs.book_for(session, run)
    token = payload.token
    return book.heartbeat(token=token).to_dict()


@router.post('/{run_id}/progress')
def post_progress(run_id: int, payload: ProgressReport, session: Db, actor: Writer):
    return checkpoint_runs.report_progress(session, run_id, actor, payload.model_dump())


@router.post('/{run_id}/resume')
def resume_run(run_id: int, session: Db, actor: Writer):
    return checkpoint_runs.resume(session, run_id, actor)


@router.post('/{run_id}/retry')
def retry_run(run_id: int, session: Db, actor: Writer):
    # 重试即幂等续跑：已完成则原样返回，不重复产出结果。
    run = checkpoint_runs.load_run(session, run_id)
    if run.status == RunStatus.COMPLETED:
        return {'run_id': run_id, 'status': run.status, 'all_complete': True,
                'selected_start': run.selected_start, 'replayed': True}
    return checkpoint_runs.resume(session, run_id, actor)
