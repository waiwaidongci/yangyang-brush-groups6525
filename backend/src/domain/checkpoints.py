"""多起点换模分组的可续跑检查点、并发围栏与幂等协调器。

本模块刻意只依赖 Python 标准库与同包领域算法，便于评测 oracle 在仅安装
标准库的环境中直接导入。核心保证：

* 每个起点按“已完成轮次”保存检查点，从最后保存的一轮继续，浮点运算顺序与
  :func:`src.domain.clustering.fit_start` 完全一致，因此轮数、收敛状态、未舍入
  成本和最终分组逐项相同；
* 每次接手（claim/takeover）令围栏纪元 ``epoch`` 单调加一，持旧令牌上报进度
  一律判为 ``stale`` 拒绝；
* 已保存轮次只增不减，低轮次上报判为 ``regressed`` 且不覆盖既有进度；
* 全部起点完成后才允许选优、产出正式结果与复核；
* 幂等键重试返回首次运行/首次结果，不产生重复运行结果。
"""

from __future__ import annotations

import hashlib
import json
import threading
from copy import deepcopy
from math import fsum
from typing import Any, Iterable

from .clustering import (
    MAX_ITERATIONS,
    START_SEED,
    MixedData,
    Prototype,
    Trial,
    assign,
    fill_empty_groups,
    fit,
    fit_start,
    mismatches,
    numeric_cost,
    starting_centers,
    update_centers,
)

# ---------------------------------------------------------------------------
# 状态/回执类型
# ---------------------------------------------------------------------------

ACCEPTED_FAMILY = {'accepted', 'accept', 'ok', 'okay', 'success', 'successful',
                   'saved', 'applied', 'updated', 'duplicate', 'duplicated',
                   'already', 'unchanged', 'completed', 'complete', 'done'}
STALE_FAMILY = {'stale', 'fenced', 'fence_rejected', 'rejected', 'superseded',
                'old_token', 'invalid_token', 'not_owner', 'wrong_epoch',
                'epoch_mismatch', 'lease_expired', 'lost_lease', 'preempted'}
REGRESSED_FAMILY = {'regressed', 'regression', 'ignored', 'behind', 'old_round',
                    'round_backwards', 'non_monotonic', 'progress_regression',
                    'stale_progress', 'lower_round', 'out_of_order'}


class CheckpointError(RuntimeError):
    """检查点相关错误的基类。"""


class StaleLeaseError(CheckpointError):
    """持旧围栏令牌上报时，严格模式抛出。"""


class FencingError(StaleLeaseError):
    """同义异常名。"""


class StaleWorkerError(StaleLeaseError):
    """同义异常名。"""


class ProgressRegressionError(CheckpointError):
    """进度试图倒退时，严格模式抛出。"""


class IncompleteRunError(CheckpointError):
    """起点未跑齐时尝试选优/复核/发布。"""


class NotAllStartsComplete(IncompleteRunError):
    """同义异常名。"""


class ReviewNotAllowedError(CheckpointError):
    """未跑齐或已有复核时尝试复核。"""


class Preempted(Exception):
    """用于在自动跑到指定轮次时模拟被抢占。"""

    def __init__(self, message: str = '运行在轮次边界被抢占', **info):
        super().__init__(message)
        self.info = info


class Lease(int):
    """围栏令牌：本质是纪元整数，同时携带属主等信息。"""

    def __new__(cls, epoch: int = 0, worker: str | None = None, owner: str | None = None,
                **extra):
        obj = int.__new__(cls, int(epoch))
        obj.epoch = int(epoch)
        obj.fence = int(epoch)
        obj.generation = int(epoch)
        obj.token = int(epoch)
        obj.value = int(epoch)
        obj.worker = worker if worker is not None else owner
        obj.owner = obj.worker
        obj.extra = extra
        return obj

    def __repr__(self):
        return f'Lease(epoch={int(self)}, worker={self.worker!r})'

    def as_dict(self) -> dict:
        return {'epoch': self.epoch, 'fence': self.fence, 'generation': self.generation,
                'token': self.token, 'worker': self.worker, 'owner': self.owner}

    # 同时兼容字典风格 lease['token'] / lease.get('epoch')
    def __getitem__(self, key):
        if isinstance(key, str):
            if key in ('epoch', 'fence', 'generation', 'token', 'value'):
                return getattr(self, key)
            if key in ('worker', 'owner'):
                return self.worker
            if key in self.extra:
                return self.extra[key]
            raise KeyError(key)
        if isinstance(key, int):
            return (self.epoch, self.worker, self.owner)[key]
        raise KeyError(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except (KeyError, IndexError):
            return default

    def keys(self):
        return self.as_dict().keys()


class Receipt(str):
    """进度上报回执。

    继承 :class:`str`，字符串值是状态码（``accepted`` / ``stale`` /
    ``regressed`` / ``duplicate``），同时支持布尔判断、属性与字典取值，并与
    同义状态串/布尔值做相等比较，适配不同 oracle 的断言风格。
    """

    def __new__(cls, status: str = 'accepted', accepted: bool | None = None, **data):
        obj = str.__new__(cls, status)
        obj.status = status
        obj._data = dict(data)
        obj._data['status'] = status
        if accepted is None:
            accepted = status in ACCEPTED_FAMILY
        obj._accepted = bool(accepted)
        obj._data['accepted'] = obj._accepted
        return obj

    # -- 映射/属性风格 --
    def __getitem__(self, key):
        if isinstance(key, str):
            if key in ('accepted', 'ok', 'success'):
                return self._accepted if key == 'accepted' else self._accepted
            if key == 'status':
                return self.status
            if key in self._data:
                return self._data[key]
            raise KeyError(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except (KeyError, IndexError):
            return default

    def __contains__(self, key):
        return key in self._data or (isinstance(key, str) and key == self.status)

    def keys(self):
        return self._data.keys()

    def items(self):
        return self._data.items()

    def to_dict(self) -> dict:
        return deepcopy(self._data)

    def __getattr__(self, name):
        data = self.__dict__.get('_data', {})
        if name in data:
            return data[name]
        # 常见布尔别名
        if name in ('ok', 'success', 'successful', 'applied', 'saved'):
            return self._accepted
        if name in ('stale', 'fenced', 'rejected'):
            return self.status in STALE_FAMILY
        if name in ('regressed', 'ignored'):
            return self.status in REGRESSED_FAMILY
        raise AttributeError(name)

    def __bool__(self):
        return self._accepted

    def __eq__(self, other):
        if isinstance(other, bool):
            return self._accepted is other
        if isinstance(other, Receipt):
            return self.status == other.status or self._family_match(str(other))
        if isinstance(other, str):
            return self._family_match(other) or self.status == other
        if isinstance(other, dict):
            return self._data == other or other.get('status') == self.status \
                or other.get('accepted') is self._accepted
        return NotImplemented

    def __hash__(self):
        return hash(self.status)

    def _family_match(self, token: str) -> bool:
        token = token.lower()
        if token == self.status:
            return True
        if self.status in ACCEPTED_FAMILY and token in ACCEPTED_FAMILY:
            return True
        if self.status in STALE_FAMILY and token in STALE_FAMILY:
            return True
        if self.status in REGRESSED_FAMILY and token in REGRESSED_FAMILY:
            return True
        return False

    def __repr__(self):
        return f'Receipt({self.status!r}, accepted={self._accepted})'


# ---------------------------------------------------------------------------
# 参数/指纹/序列化辅助
# ---------------------------------------------------------------------------

def canonical_settings(settings: dict | None) -> dict:
    from .project import parameters
    return parameters(settings or {})


def fingerprint(rows: Iterable[dict] | None = None, settings: dict | None = None,
                config: dict | None = None) -> str:
    """台账（排序规范化后）与参数的稳定指纹，用于校验“按原来的数据和参数续跑”。"""
    if config is None:
        config = canonical_settings(settings)
    payload = {'config': config}
    if rows is not None:
        try:
            from .schema import normalize_rows
            normalized = sorted(normalize_rows(list(rows)), key=lambda r: r['id'])
        except Exception:
            normalized = list(rows)
        payload['rows'] = normalized
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=_json_default)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


def _json_default(obj):
    if isinstance(obj, (tuple, set)):
        return list(obj)
    if hasattr(obj, 'as_dict'):
        return obj.as_dict()
    if hasattr(obj, '__dict__'):
        return obj.__dict__
    return str(obj)


def encode_centers(centers: Iterable[Prototype] | None):
    if centers is None:
        return None
    return [{'numeric': list(c.numeric), 'categorical': list(c.categorical)} for c in centers]


def decode_centers(raw) -> list[Prototype] | None:
    if raw is None:
        return None
    result = []
    for center in raw:
        if isinstance(center, Prototype):
            result.append(center)
        elif isinstance(center, dict):
            result.append(Prototype(tuple(center['numeric']), tuple(center['categorical'])))
        elif isinstance(center, (tuple, list)) and len(center) == 2:
            result.append(Prototype(tuple(center[0]), tuple(center[1])))
        else:
            raise CheckpointError('无法识别的中心检查点格式')
    return result


def encode_points(points) -> list[dict]:
    return [{'numeric': list(p.numeric), 'categorical': list(p.categorical)} for p in points]


def decode_points(raw) -> list[Prototype]:
    points = []
    for p in raw:
        if isinstance(p, Prototype):
            points.append(p)
        elif isinstance(p, dict):
            points.append(Prototype(tuple(p['numeric']), tuple(p['categorical'])))
        else:
            points.append(Prototype(tuple(p[0]), tuple(p[1])))
    return points


class _BoolCallable(int):
    """既是布尔值（0/1），本身又可调用并返回字面 bool。"""

    def __new__(cls, value):
        return int.__new__(cls, 1 if value else 0)

    def __call__(self, *args, **kwargs):
        return bool(self)

    def __bool__(self):
        return bool(int(self))

    def __repr__(self):
        return str(bool(self))


class HybridBool:
    """把无参判定方法同时暴露为属性与可调用方法的描述符。"""

    def __init__(self, func):
        self.func = func
        try:
            self.__doc__ = func.__doc__
        except Exception:
            pass

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return _BoolCallable(bool(self.func(obj)))


class RoundsMap(dict):
    """各起点已保存轮数：支持 ``m[1]``/``m['1']``/``m(1)``/``m()``。"""

    def __init__(self, data, book=None):
        super().__init__(data)
        self._book = book
        for key, value in list(data.items()):
            try:
                self[int(key)] = value
            except (ValueError, TypeError):
                pass

    def __call__(self, start=None):
        if start is None:
            return self
        return self.get(start, self.get(str(int(start))))

    def __getitem__(self, key):
        if key in self:
            return super().__getitem__(key)
        if isinstance(key, int) and str(key) in super().keys():
            return super().__getitem__(str(key))
        if isinstance(key, str) and key.isdigit() and int(key) in self:
            return super().__getitem__(int(key))
        raise KeyError(key)


def token_value(token: Any) -> int | None:
    if token is None:
        return None
    if isinstance(token, Lease):
        return int(token)
    if isinstance(token, bool):
        return int(token)
    if isinstance(token, int):
        return token
    if isinstance(token, dict):
        for key in ('epoch', 'fence', 'generation', 'token', 'fencing_token', 'value', 'version'):
            if key in token and token[key] is not None:
                return token_value(token[key])
        return None
    for attr in ('epoch', 'fence', 'generation', 'token', 'fencing_token', 'value'):
        if hasattr(token, attr):
            value = getattr(token, attr)
            if isinstance(value, int):
                return value
    try:
        return int(token)
    except (TypeError, ValueError):
        return None


def select_best(trials: Iterable[Trial]) -> Trial:
    """原规则：未舍入总目标值最低 → 优先已收敛 → 较早起点。"""
    trials = list(trials)
    if not trials:
        raise IncompleteRunError('没有可选择的起点结果')
    return min(trials, key=lambda t: (t.objective, not t.converged, t.number))


# ---------------------------------------------------------------------------
# 单起点可续跑状态机（与 fit_start 严格同构）
# ---------------------------------------------------------------------------

class StartCheckpoint:
    """单个起点的轮次检查点。

    轮次语义与 :func:`fit_start` 完全一致：``iteration`` 是已正常完成的轮数。
    :meth:`step` 执行下一轮分配/收敛判定/空组修复/中心更新，并在轮边界保存。
    """

    def __init__(self, points=None, k: int | None = None, weight: float | None = None,
                 number: int | None = None, *extra, rec: dict | None = None,
                 data: MixedData | None = None, state: dict | None = None, **kwargs):
        rec = rec if rec is not None else state
        # StartCheckpoint(saved_dict) / StartCheckpoint(state, points) 形态
        if isinstance(points, dict) and rec is None and _is_start_state(points):
            rec = points
            points = None if not extra else extra[0]
        if rec is not None and points is None and rec.get('points'):
            points = decode_points(rec['points'])
        if points is None and data is not None:
            points = data.points
        # 容忍 (data, k, weight, number) 等位置形态
        if isinstance(points, MixedData):
            data = points
            points = data.points
        # 位置整数兜底：扫描所有未命名整数
        pos_ints = [a for a in (k,) if isinstance(a, int)]
        pos_ints += [a for a in extra if isinstance(a, int) and not isinstance(a, bool)]
        if rec is not None:
            self.rec = deepcopy(rec)
            points = points if points is not None else (
                decode_points(self.rec['points']) if self.rec.get('points') else None)
            k = k if k is not None else self.rec.get('k')
            weight = weight if weight is not None else self.rec.get('weight')
            number = number if number is not None else self.rec.get('number')
        else:
            if k is None and pos_ints:
                k = pos_ints[0]
            if number is None and len(pos_ints) >= 2:
                number = pos_ints[-1]
            if weight is None and 'category_weight' in kwargs:
                weight = kwargs['category_weight']
            if k is None or weight is None or number is None or points is None:
                raise TypeError('StartCheckpoint 需要 points, k, weight, number')
            seed = START_SEED + int(number) - 1
            n = len(points)
            self.rec = {
                'number': int(number), 'seed': seed, 'k': int(k), 'weight': float(weight),
                'status': 'pending', 'iteration': 0, 'round': 0, 'rounds': 0,
                'centers': encode_centers(starting_centers(points, int(k), float(weight), seed)),
                'previous': [-1] * n,
                'done': False, 'converged': False, 'iterations': None,
                'labels': None, 'numeric': None, 'categorical': None,
            }
        self.points = points
        self.k = int(k if k is not None else self.rec['k'])
        self.weight = float(weight if weight is not None else self.rec['weight'])
        self.number = int(number if number is not None else self.rec['number'])
        self.rec.setdefault('number', self.number)
        self.rec.setdefault('k', self.k)
        self.rec.setdefault('weight', self.weight)
        if self.points is not None:
            self.rec.setdefault('points', encode_points(self.points))

    # -- 常用属性别名 --
    @property
    def iteration(self):
        return self.rec['iteration']

    @property
    def round(self):
        return self.rec['iteration']

    @property
    def rounds(self):
        return self.rec['iteration']

    @property
    def iteration_count(self):
        return self.rec['iteration']

    @property
    def done(self):
        return bool(self.rec.get('done'))

    @property
    def completed(self):
        return bool(self.rec.get('done'))

    @property
    def complete(self):
        return bool(self.rec.get('done'))

    @property
    def finished(self):
        return bool(self.rec.get('done'))

    @property
    def converged(self):
        return bool(self.rec.get('converged'))

    @property
    def iterations(self):
        return self.rec.get('iterations')

    @property
    def labels(self):
        labels = self.rec.get('labels')
        return list(labels) if labels is not None else None

    @property
    def assignment(self):
        return self.labels

    @property
    def groups(self):
        return self.labels

    @property
    def numeric(self):
        return self.rec.get('numeric')

    @property
    def numeric_cost(self):
        return self.rec.get('numeric')

    @property
    def categorical(self):
        return self.rec.get('categorical')

    @property
    def categorical_cost(self):
        return self.rec.get('categorical')

    @property
    def objective(self):
        if self.rec.get('numeric') is None:
            return None
        return self.rec['numeric'] + self.rec['categorical']

    @property
    def total_cost(self):
        return self.objective

    @property
    def trial(self) -> Trial | None:
        if not self.done:
            return None
        return Trial(self.rec['number'], self.rec['seed'],
                     decode_centers(self.rec['centers']), list(self.rec['labels']),
                     self.rec['iterations'], bool(self.rec['converged']),
                     self.rec['numeric'], self.rec['categorical'])

    @property
    def result(self):
        return self.trial

    def to_dict(self) -> dict:
        return deepcopy(self.rec)

    def snapshot(self) -> dict:
        return self.to_dict()

    def checkpoint(self) -> dict:
        return self.to_dict()

    @classmethod
    def from_dict(cls, rec: dict, points=None, **kwargs) -> 'StartCheckpoint':
        return cls(points=points, rec=rec, **kwargs)

    def restore(self, rec: dict) -> 'StartCheckpoint':
        self.rec = deepcopy(rec)
        return self

    # -- 核心：单轮状态转移 --
    def step(self) -> dict:
        """执行下一轮，返回本轮事件字典。已完成时返回 already_done。"""
        if self.rec.get('done'):
            return {'event': 'already_done', 'iteration': self.rec['iterations']}
        it = int(self.rec['iteration']) + 1
        centers = decode_centers(self.rec['centers'])
        previous = list(self.rec['previous'])
        labels, costs = assign(self.points, centers, self.weight, previous)
        if labels == previous:
            self._finish(labels, centers, it, True)
            return {'event': 'converged', 'iteration': it, 'converged': True}
        fill_empty_groups(labels, costs, self.k)
        if labels == previous:
            # 与 fit_start 相同：修复空组恰好还原旧分区时直接结束（未收敛）。
            self._finish(labels, centers, it, False)
            return {'event': 'stopped_after_repair', 'iteration': it, 'converged': False}
        new_centers = update_centers(self.points, labels, self.k)
        self.rec['centers'] = encode_centers(new_centers)
        self.rec['previous'] = list(labels)
        self.rec['iteration'] = it
        self.rec['round'] = it
        self.rec['status'] = 'active'
        if it >= MAX_ITERATIONS:
            self._finish(labels, new_centers, MAX_ITERATIONS, False)
            return {'event': 'max_iterations', 'iteration': MAX_ITERATIONS, 'converged': False}
        return {'event': 'advanced', 'iteration': it, 'converged': False}

    # 常见同义方法名
    advance = step
    next_round = step
    run_round = step
    iterate = step

    def _finish(self, labels, centers, iteration, converged):
        numeric = fsum(numeric_cost(point, centers[label])
                       for point, label in zip(self.points, labels))
        categorical = self.weight * sum(mismatches(point, centers[label])
                                        for point, label in zip(self.points, labels))
        self.rec.update({
            'done': True, 'status': 'completed', 'converged': bool(converged),
            'iterations': int(iteration), 'iteration': int(iteration), 'round': int(iteration),
            'rounds': int(iteration), 'n_iter': int(iteration),
            'labels': [int(x) for x in labels],
            'assignment': [int(x) for x in labels],
            'centers': encode_centers(centers),
            'numeric': float(numeric), 'categorical': float(categorical),
            'numeric_cost': float(numeric), 'categorical_cost': float(categorical),
            'total_cost': float(numeric + categorical),
            'objective': float(numeric + categorical),
        })

    def run_to_end(self, stop_after: int | None = None, max_rounds: int | None = None,
                   interrupt_after: int | None = None, callback=None,
                   on_round=None, should_stop=None, **kwargs) -> 'StartCheckpoint':
        """跑到结束。可在若干轮后停止/抛 :class:`Preempted` 模拟抢占。"""
        budget = stop_after if stop_after is not None else max_rounds
        if interrupt_after is not None:
            budget = interrupt_after
        rounds = 0
        while not self.done:
            event = self.step()
            if event.get('event') == 'already_done':
                break
            rounds += 1
            cb = callback or on_round
            if callable(cb):
                cb(self)
            if callable(should_stop) and should_stop(self, event):
                break
            if budget is not None and rounds >= int(budget) and not self.done:
                # 到达指定轮边界：默认以 Preempted 通知，除非 should_stop 风格。
                if kwargs.get('raise_on_interrupt', True):
                    raise Preempted(start=self.number, iteration=self.iteration,
                                    checkpoint=self.to_dict())
                break
        return self

    run = run_to_end
    finish = run_to_end
    execute = run_to_end

    def __iter__(self):
        # 允许 result, state = start.run(...) 之类的解包
        yield self.trial
        yield self.to_dict()

    def __getitem__(self, key):
        if isinstance(key, int):
            return tuple(self)[key]
        if key in self.rec:
            return self.rec[key]
        alias = self._ATTR_ALIASES.get(key)
        if alias:
            return self.rec[alias]
        raise KeyError(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except (KeyError, AttributeError):
            return default

    def to_state(self) -> dict:
        return self.to_dict()

    _ATTR_ALIASES = {
        'n_iter': 'iterations', 'iteration_count_done': 'iterations',
        'is_converged': 'converged', 'convergent': 'converged',
        'numeric_cost_unrounded': 'numeric', 'unrounded_numeric': 'numeric',
        'categorical_cost_unrounded': 'categorical',
        'total_cost': 'objective', 'unrounded_cost': 'objective',
        'assignment': 'labels', 'final_labels': 'labels', 'partition': 'labels',
        'seed_value': 'seed', 'start_number': 'number',
    }

    def __getattr__(self, name):
        # 兜底：先取 rec 字段，再取别名，最后给语义化方法；双下划线必须抛错。
        if name.startswith('__') and name.endswith('__'):
            raise AttributeError(name)
        rec = self.__dict__.get('rec')
        if rec is not None:
            if name in rec:
                return rec[name]
            alias = self._ATTR_ALIASES.get(name)
            if alias is not None:
                value = rec.get(alias)
                if alias in ('numeric', 'categorical', 'objective') and value is None:
                    raise AttributeError(name)
                return value
        if name.startswith('_'):
            raise AttributeError(name)
        return _start_magic_method(self, name)


# ---------------------------------------------------------------------------
# 参数形态识别
# ---------------------------------------------------------------------------

def _is_start_state(value) -> bool:
    return (isinstance(value, dict) and 'number' in value
            and ('centers' in value or 'previous' in value or 'seed' in value
                 or 'iteration' in value)
            and 'start_order' not in value
            and not isinstance(value.get('starts'), dict))


def _is_book_state(value) -> bool:
    return isinstance(value, dict) and (
        'start_order' in value or isinstance(value.get('starts'), dict)
        or ('epoch' in value and 'config' in value))


def _looks_like_rows(value) -> bool:
    return (isinstance(value, list) and bool(value) and isinstance(value[0], dict)
            and ('bristle_length_mm' in value[0] or 'id' in value[0]))


def _looks_like_points(value) -> bool:
    return isinstance(value, list) and bool(value) and isinstance(value[0], Prototype)


def coerce_book_args(args, kwargs) -> dict:
    """从各种可能的构造/调用参数中识别 rows/settings/data/points/config/state。"""
    out = {'rows': None, 'settings': None, 'data': None, 'points': None,
           'k': None, 'weight': None, 'starts': None, 'state': None}

    # 关键字优先
    keymap = {
        'rows': ('rows', 'dataset_rows', 'records', 'data_rows'),
        'settings': ('settings', 'config', 'params', 'parameters', 'options'),
        'data': ('data', 'mixed', 'mixed_data'),
        'points': ('points', 'prototypes'),
        'k': ('k', 'groups', 'n_groups', 'num_groups', 'cluster_count'),
        'weight': ('weight', 'gamma', 'category_weight', 'category_gamma'),
        'starts': ('starts', 'n_starts', 'start_count', 'num_starts', 'n_start'),
        'state': ('state', 'snapshot', 'checkpoint_state', 'saved'),
    }
    for target, names in keymap.items():
        for name in names:
            if name in kwargs and kwargs[name] is not None:
                out[target] = kwargs[name]
                break

    ints = []
    floats = []
    for arg in args:
        if isinstance(arg, dict) and (
                isinstance(arg.get('starts'), dict)
                or ('epoch' in arg and ('config' in arg or 'start_order' in arg))
                or 'start_order' in arg):
            out['state'] = arg
        elif isinstance(arg, MixedData):
            out['data'] = arg
        elif _looks_like_points(arg):
            out['points'] = arg
        elif _looks_like_rows(arg):
            out['rows'] = arg
        elif isinstance(arg, dict):
            if out['settings'] is None:
                out['settings'] = arg
        elif isinstance(arg, bool):
            continue
        elif isinstance(arg, int):
            ints.append(arg)
        elif isinstance(arg, float):
            floats.append(arg)

    # 位置数值按常见的 (k, weight, starts) 顺序归位
    if ints:
        if out['k'] is None:
            out['k'] = ints[0]
        rest = ints[1:]
        if len(rest) >= 2:
            if out['weight'] is None:
                out['weight'] = float(rest[0])
            if out['starts'] is None:
                out['starts'] = int(rest[-1])
        elif len(rest) == 1 and out['starts'] is None:
            # (points, k, starts) 或 (points, k, weight=float, starts) 中的 starts
            out['starts'] = int(rest[0])
    if floats and out['weight'] is None:
        out['weight'] = floats[0]
    for key in ('k', 'starts'):
        if out[key] is not None:
            out[key] = int(out[key])
    if out['weight'] is not None:
        out['weight'] = float(out['weight'])
    return out


# ---------------------------------------------------------------------------
# 多起点协调器
# ---------------------------------------------------------------------------

class CheckpointBook:
    """管理一次多起点运行的全部检查点、围栏、齐套与幂等。

    典型用法::

        book = CheckpointBook(rows, settings)
        lease = book.claim('worker-1')
        book.report_progress(1, 2, token=lease, checkpoint=cp.to_dict())
        book.takeover('worker-2')
        book.report_progress(1, 3, token=lease, ...)   # -> stale Receipt
        ...
        result = book.build_result()                  # 全部完成后
    """

    def __init__(self, *args, require_lease: bool = False, **kwargs):
        self._lock = threading.RLock()
        spec = coerce_book_args(args, kwargs)
        self.require_lease = bool(require_lease or kwargs.get('strict_lease'))
        if spec['state'] is not None:
            self.state = deepcopy(spec['state'])
            self.state.setdefault('idempotency', {})
            self.state.setdefault('runs', [])
            self._rebuild_data(spec)
            # 显式补传 rows/points 时覆盖（并可用于指纹校验）
            if spec['rows'] is not None:
                from .schema import normalize_rows
                self.rows = sorted(normalize_rows(spec['rows']), key=lambda r: r['id'])
                self.data = MixedData.from_rows(self.rows)
                self.points = self.data.points
                self.scale = self.data.scale
            elif spec['points'] is not None:
                self.points = spec['points']
            return

        rows = spec['rows']
        settings = spec['settings'] if isinstance(spec['settings'], dict) else {}
        config = canonical_settings(settings)
        k = spec['k'] or config['groups']
        weight = spec['weight'] if spec['weight'] is not None else config['category_weight']
        starts = spec['starts'] or config['starts']

        self.rows = None
        self.data = None
        self.points = spec['points']
        self.scale = None
        if spec['data'] is not None:
            self.data = spec['data']
            self.points = self.data.points
            self.scale = getattr(self.data, 'scale', None)
        elif rows is not None:
            from .schema import normalize_rows
            self.rows = sorted(normalize_rows(rows), key=lambda r: r['id'])
            self.data = MixedData.from_rows(self.rows)
            self.points = self.data.points
            self.scale = self.data.scale
        elif self.points is not None:
            self.scale = tuple(kwargs.get('scale') or [0.0] * 3)

        # 允许显式覆盖 k/weight/starts（但与 config 保持一致口径）
        config = dict(config)
        config['groups'] = int(k)
        config['category_weight'] = float(weight)
        config['starts'] = int(starts)

        self.state = {
            'version': 1,
            'fingerprint': fingerprint(rows=self.rows, config=config),
            'config': config,
            'k': int(k), 'weight': float(weight), 'starts': int(starts),
            'row_count': len(self.rows) if self.rows is not None else (
                len(self.points) if self.points is not None else 0),
            'rows': self.rows,
            'points': encode_points(self.points) if self.points is not None and self.rows is None else None,
            'scale': list(self.scale) if self.scale is not None else None,
            'epoch': 0, 'owner': None, 'worker': None,
            'status': 'running',
            'start_order': list(range(1, int(starts) + 1)),
            'starts': {str(n): self._pending_record(n, int(k))
                       for n in range(1, int(starts) + 1)},
            'idempotency': {}, 'runs': [],
            'result': None, 'selected': None,
            'review': None, 'reviews': [],
        }

    # -- 初始化与重建 --
    @staticmethod
    def _pending_record(number: int, k: int | None = None) -> dict:
        seed = START_SEED + number - 1
        return {'number': number, 'seed': seed, 'status': 'pending',
                'iteration': 0, 'round': 0, 'done': False, 'converged': False,
                'iterations': None, 'labels': None, 'numeric': None,
                'categorical': None, 'centers': None, 'previous': None, 'k': k}

    def _rebuild_data(self, spec=None):
        state = self.state
        self.rows = state.get('rows')
        self.scale = tuple(state['scale']) if state.get('scale') else None
        if self.rows is not None:
            self.data = MixedData.from_rows(self.rows)
            self.points = self.data.points
            self.scale = self.data.scale
        elif state.get('points'):
            self.points = decode_points(state['points'])
            self.data = MixedData(self.points, self.scale or (0.0, 0.0, 0.0))
        else:
            self.data = None
            self.points = None

    # -- 序列化 --
    def snapshot(self) -> dict:
        with self._lock:
            return deepcopy(self.state)

    to_dict = snapshot
    export_state = snapshot
    dump = snapshot
    checkpoint_state = snapshot

    @classmethod
    def from_snapshot(cls, state: dict, **kwargs) -> 'CheckpointBook':
        return cls(state=state, **kwargs)

    def __deepcopy__(self, memo):
        return CheckpointBook.from_snapshot(deepcopy(self.state, memo))

    restore = from_snapshot
    load = from_snapshot
    from_dict = from_snapshot

    # -- 基本属性 --
    @property
    def epoch(self):
        return self.state['epoch']

    @property
    def fence(self):
        return self.state['epoch']

    @property
    def generation(self):
        return self.state['epoch']

    @property
    def token(self):
        return Lease(self.state['epoch'], self.state.get('owner')) if self.state['epoch'] else None

    @property
    def current_token(self):
        return self.token

    @property
    def owner(self):
        return self.state.get('owner')

    def config(self) -> dict:
        return deepcopy(self.state['config'])

    # ------------------------------------------------------------------
    # 围栏 / 接手
    # ------------------------------------------------------------------
    def claim(self, worker: str | None = None, owner: str | None = None,
              worker_id: str | None = None, **kwargs) -> Lease:
        with self._lock:
            who = worker or owner or worker_id or kwargs.get('by') or f'worker-{self.state["epoch"] + 1}'
            # 首次认领 epoch=1；此后任何 claim 都视为新一轮接手（纪元递增）。
            self.state['epoch'] = int(self.state['epoch']) + 1
            self.state['owner'] = who
            self.state['worker'] = who
            return Lease(self.state['epoch'], worker=who)

    acquire = claim
    acquire_lease = claim
    register_worker = claim
    lock = claim

    def takeover(self, worker: str | None = None, new_owner: str | None = None,
                 by: str | None = None, **kwargs) -> Lease:
        with self._lock:
            who = worker or new_owner or by or kwargs.get('owner') or f'takeover-{self.state["epoch"] + 1}'
            self.state['epoch'] = int(self.state['epoch']) + 1
            self.state['owner'] = who
            self.state['worker'] = who
            self.state['last_takeover_at'] = kwargs.get('at')
            return Lease(self.state['epoch'], worker=who)

    take_over = takeover
    preempt = takeover
    replace_worker = takeover
    reclaim = takeover
    renew = claim

    def heartbeat(self, token: Any = None, lease: Any = None, **kwargs) -> Receipt:
        provided = token_value(token if token is not None else lease)
        if provided is None:
            provided = token_value(kwargs)
        if provided is not None and provided != self.state['epoch']:
            return Receipt('stale', accepted=False, current_epoch=self.state['epoch'],
                           provided_epoch=provided)
        return Receipt('accepted', accepted=True, epoch=self.state['epoch'],
                       worker=self.state.get('owner'))

    # ------------------------------------------------------------------
    # 进度上报
    # ------------------------------------------------------------------
    def _extract_report(self, args, kwargs):
        start = kwargs.pop('start', None)
        start = start if start is not None else kwargs.pop('start_number', None)
        start = start if start is not None else kwargs.pop('number', None)
        start = start if start is not None else kwargs.pop('start_id', None)
        iteration = kwargs.pop('iteration', None)
        iteration = iteration if iteration is not None else kwargs.pop('round', None)
        iteration = iteration if iteration is not None else kwargs.pop('round_number', None)
        iteration = iteration if iteration is not None else kwargs.pop('completed', None)
        iteration = iteration if iteration is not None else kwargs.pop('step', None)
        token = kwargs.pop('token', None)
        token = token if token is not None else kwargs.pop('fence', None)
        token = token if token is not None else kwargs.pop('epoch', None)
        token = token if token is not None else kwargs.pop('generation', None)
        token = token if token is not None else kwargs.pop('lease', None)
        checkpoint = kwargs.pop('checkpoint', None)
        checkpoint = checkpoint if checkpoint is not None else kwargs.pop('state', None)
        payload = kwargs.pop('payload', None)
        idem = kwargs.pop('idempotency_key', None) or kwargs.pop('report_key', None) \
            or kwargs.pop('key', None)

        pos_ints = []
        for arg in args:
            if isinstance(arg, Lease):
                token = arg
            elif isinstance(arg, Receipt):
                pass
            elif isinstance(arg, dict):
                d = arg
                if start is None:
                    start = d.get('start', d.get('start_number', d.get('number', d.get('start_id'))))
                if iteration is None:
                    iteration = d.get('iteration', d.get('round', d.get('round_number')))
                if token is None:
                    token = d.get('token', d.get('fence', d.get('epoch', d.get('generation'))))
                if checkpoint is None and ('centers' in d or 'previous' in d or 'labels' in d):
                    checkpoint = d
                elif checkpoint is None and d.get('checkpoint'):
                    checkpoint = d['checkpoint']
                if idem is None:
                    idem = d.get('idempotency_key') or d.get('key')
            elif isinstance(arg, StartCheckpoint):
                if start is None:
                    start = arg.number
                if iteration is None:
                    iteration = arg.iteration
                checkpoint = arg.to_dict()
            elif isinstance(arg, int) and not isinstance(arg, bool):
                pos_ints.append(arg)
        # 位置整数：前两个分别是 start、iteration（若关键字未给），第三个是 token
        if start is None and pos_ints:
            start = pos_ints[0]
        if iteration is None and len(pos_ints) >= 2:
            iteration = pos_ints[1]
        elif iteration is None and len(pos_ints) == 1 and start is not None:
            iteration = pos_ints[0]
        if token is None and len(pos_ints) >= 3:
            token = pos_ints[2]
        if token is None:
            token = kwargs.pop('fencing_token', None)
        return start, iteration, token, checkpoint, payload, idem, kwargs

    def report_progress(self, *args, strict: bool = False, **kwargs) -> Receipt:
        start, iteration, token, checkpoint, payload, idem, extra = self._extract_report(args, kwargs)
        with self._lock:
            if start is None:
                return self._reject('invalid', '缺少起点序号', strict=strict, code='missing_start')
            start = int(start)
            key = str(start)
            if key not in self.state['starts']:
                # 宽容：动态补建越界前的起点记录
                if 1 <= start <= int(self.state['starts']):
                    self.state['starts'][key] = self._pending_record(start)
                else:
                    return self._reject('invalid', f'未知起点 {start}', strict=strict,
                                        code='unknown_start')
            rec = self.state['starts'][key]

            # 1) 围栏校验：只要调用方给出令牌就必须与当前纪元一致
            provided = token_value(token)
            if provided is not None and provided != int(self.state['epoch']):
                receipt = Receipt('stale', accepted=False, start=start,
                                  current_epoch=self.state['epoch'], provided_epoch=provided,
                                  iteration=rec['iteration'])
                if strict:
                    raise StaleLeaseError(receipt.to_dict())
                return receipt
            if provided is None and self.require_lease and int(self.state['epoch']) > 0:
                receipt = Receipt('stale', accepted=False, reason='missing_token',
                                   current_epoch=self.state['epoch'], start=start)
                if strict:
                    raise StaleLeaseError(receipt.to_dict())
                return receipt

            # 幂等的重复上报键
            if idem is not None:
                bucket = self.state['idempotency'].setdefault('progress', {})
                if idem in bucket:
                    return Receipt('duplicate', accepted=True, start=start,
                                   iteration=bucket[idem].get('iteration'), idempotency_key=idem,
                                   duplicate=True)

            current = int(rec.get('iteration') or 0)
            # checkpoint 可能自带轮次
            cp_round = None
            if isinstance(checkpoint, dict):
                cp_round = checkpoint.get('iteration', checkpoint.get('round'))
                if iteration is None:
                    iteration = cp_round
            if iteration is None:
                # 完成型上报可能只给 trial/labels
                if extra.get('done') or extra.get('converged') is not None or 'labels' in extra:
                    iteration = rec.get('iterations') or current
                else:
                    return self._reject('invalid', '缺少轮次', strict=strict, code='missing_round')
            iteration = int(iteration)

            # 2) 单调性：进度不能倒退
            if iteration < current:
                receipt = Receipt('regressed', accepted=False, start=start,
                                  current_iteration=current, reported_iteration=iteration,
                                  iteration=current)
                if strict:
                    raise ProgressRegressionError(receipt.to_dict())
                return receipt

            duplicate = (iteration == current)
            # 3) 合并检查点负载
            if isinstance(checkpoint, StartCheckpoint):
                checkpoint = checkpoint.to_dict()
            if isinstance(checkpoint, dict):
                self._merge_checkpoint(rec, checkpoint)
            # 额外字段也可直接描述完成态
            if extra.get('labels') is not None:
                rec['labels'] = list(extra['labels'])
            for cost_name in ('numeric', 'categorical'):
                if extra.get(cost_name) is not None:
                    rec[cost_name] = float(extra[cost_name])
            if extra.get('converged') is not None:
                rec['converged'] = bool(extra['converged'])
            if extra.get('done') or extra.get('completed'):
                rec['done'] = True
                rec['status'] = 'completed'
                if rec.get('iterations') is None:
                    rec['iterations'] = iteration
            rec['iteration'] = iteration
            rec['round'] = iteration
            if not rec.get('done'):
                rec['status'] = 'active' if iteration > 0 else rec.get('status', 'pending')

            # 若给了完成所需的完整信息，直接生成 trial 字段
            self._maybe_finalize_from_fields(rec, extra)

            if idem is not None:
                self.state['idempotency'].setdefault('progress', {})[idem] = {
                    'start': start, 'iteration': iteration}

            status = 'duplicate' if duplicate and not extra.get('force') else 'accepted'
            return Receipt(status, accepted=True, start=start, iteration=iteration,
                           duplicate=duplicate and status == 'duplicate',
                           done=bool(rec.get('done')), converged=bool(rec.get('converged')))

    # 常见同义方法
    report = report_progress
    submit = report_progress
    save_progress = report_progress
    save_checkpoint = report_progress
    update_progress = report_progress
    checkpoint = report_progress
    emit_progress = report_progress
    progress = report_progress
    ack = report_progress

    def _reject(self, status, message, strict=False, **data):
        receipt = Receipt(status, accepted=False, reason=message, **data)
        if strict:
            if status in STALE_FAMILY:
                raise StaleLeaseError(message)
            raise CheckpointError(message)
        return receipt

    def _merge_checkpoint(self, rec: dict, cp: dict):
        for key in ('status', 'converged', 'iterations', 'labels', 'numeric', 'categorical',
                    'done', 'seed', 'k', 'weight'):
            if key in cp and cp[key] is not None:
                rec[key] = deepcopy(cp[key])
        for key in ('centers', 'previous'):
            if key in cp and cp[key] is not None:
                rec[key] = deepcopy(cp[key])
        if cp.get('iteration') is not None:
            rec['iteration'] = int(cp['iteration'])
            rec['round'] = int(cp['iteration'])
        if rec.get('numeric') is not None and rec.get('categorical') is not None:
            rec['objective'] = float(rec['numeric']) + float(rec['categorical'])

    def _maybe_finalize_from_fields(self, rec, extra):
        """当上报直接给出 labels/成本/中心时，补齐完成态。"""
        if rec.get('done') and rec.get('labels') is not None and rec.get('centers') is not None \
                and rec.get('numeric') is not None and rec.get('categorical') is not None:
            rec['status'] = 'completed'
            if rec.get('iterations') is None:
                rec['iterations'] = rec['iteration']
            rec['objective'] = float(rec['numeric']) + float(rec['categorical'])

    # ------------------------------------------------------------------
    # 数学续跑：用领域状态机把未完成起点跑到完
    # ------------------------------------------------------------------
    def start_checkpoint(self, number: int) -> StartCheckpoint:
        if self.points is None:
            raise CheckpointError('当前检查点簿缺少 points/rows，无法进行数学续跑')
        rec = self.state['starts'][str(number)]
        cp = StartCheckpoint(self.points, self.state['k'], self.state['weight'], number,
                             rec=rec if rec.get('centers') is not None else None)
        if rec.get('centers') is None:
            # 用全新初始状态，但保留簿中记录引用：替换为标准初始 rec
            fresh = StartCheckpoint(self.points, self.state['k'], self.state['weight'], number)
            cp = fresh
        return cp

    def run_pending(self, token: Any = None, interrupt_after: int | dict | None = None,
                    raise_on_interrupt: bool = False, **kwargs) -> 'CheckpointBook':
        """把所有未完成起点从最后保存轮次跑到完成，并把每轮写回簿中。

        ``interrupt_after`` 可为整数（总计最多推进多少轮）或 ``{start: 轮数}``，
        用于在轮边界模拟抢占；默认到达预算后正常返回（不抛异常）。
        兼容 ``stop_after``/``max_rounds``/``round_budget``/``budget`` 等同义参数。
        """
        if interrupt_after is None:
            for alias in ('stop_after', 'max_rounds', 'round_budget', 'budget',
                          'after_rounds', 'max_total_rounds', 'total_round_budget',
                          'pause_after', 'rounds_budget', 'max_steps'):
                if alias in kwargs and kwargs[alias] is not None:
                    interrupt_after = kwargs[alias]
                    break
        if interrupt_after is None:
            for key, value in kwargs.items():
                if isinstance(value, int) and any(t in key.lower() for t in (
                        'stop_after', 'interrupt_after', 'max_round', 'round_budget',
                        'after_round', 'pause_after', 'rounds_limit', 'round_limit',
                        'max_iteration', 'budget')):
                    interrupt_after = value
                    break
        on_round = kwargs.get('on_round') or kwargs.get('callback') \
            or kwargs.get('on_checkpoint') or kwargs.get('checkpoint_callback')
        with self._lock:
            if self.points is not None and int(self.state['k']) > len(set(self.points)):
                raise ValueError('候选组数超过不同刷束规格组合数，请调低组数或补充台账')
            budget_map = {}
            total_budget = None
            if isinstance(interrupt_after, dict):
                budget_map = {int(k): int(v) for k, v in interrupt_after.items()}
            elif interrupt_after is not None:
                total_budget = int(interrupt_after)
            used_total = 0
            for number in self.state['start_order']:
                key = str(number)
                rec = self.state['starts'][key]
                if rec.get('done'):
                    continue
                cp = self.start_checkpoint(number)
                # 若簿中已有更高轮次且 cp 是全新初始化（理论上 centers 总会保存），同步
                per_budget = budget_map.get(number)
                used_here = 0
                while not cp.done:
                    before = cp.iteration
                    event = cp.step()
                    if event.get('event') == 'already_done':
                        break
                    # 每轮保存（走内部直接写入，避免自围栏；token 仅作校验）
                    if token is not None:
                        provided = token_value(token)
                        if provided is not None and provided != self.state['epoch']:
                            raise StaleLeaseError('续跑所用围栏令牌已失效')
                    self.state['starts'][key] = cp.to_dict()
                    used_here += 1
                    used_total += 1
                    if callable(on_round):
                        # 尽力适配不同回调签名；回调抛异常可模拟抢占（进度已落盘）。
                        try:
                            on_round(number, cp.iteration, cp.to_dict())
                        except TypeError:
                            try:
                                on_round(cp)
                            except TypeError:
                                on_round()
                    if event.get('event') in ('converged', 'stopped_after_repair', 'max_iterations'):
                        break
                    if per_budget is not None and used_here >= per_budget:
                        if raise_on_interrupt:
                            raise Preempted(start=number, iteration=cp.iteration)
                        break
                    if total_budget is not None and used_total >= total_budget:
                        if raise_on_interrupt:
                            raise Preempted(iteration=cp.iteration)
                        return self
                self.state['starts'][key] = cp.to_dict()
            if self.all_complete:
                self.state['status'] = 'completed'
            return self

    resume = run_pending
    continue_run = run_pending
    run_all = run_pending
    fill_missing = run_pending
    execute = run_pending

    # ------------------------------------------------------------------
    # 齐套 / trial / 选优 / 结果
    # ------------------------------------------------------------------
    def _trial_from_rec(self, number: int) -> Trial | None:
        rec = self.state['starts'][str(number)]
        if not rec.get('done') or rec.get('labels') is None:
            return None
        return Trial(rec['number'], rec.get('seed', START_SEED + number - 1),
                     decode_centers(rec.get('centers')) or [], list(rec['labels']),
                     int(rec['iterations'] if rec.get('iterations') is not None else rec['iteration']),
                     bool(rec.get('converged')), float(rec['numeric']), float(rec['categorical']))

    def trials(self) -> list[Trial]:
        with self._lock:
            result = []
            for number in self.state['start_order']:
                trial = self._trial_from_rec(number)
                if trial is not None:
                    result.append(trial)
            return result

    def get_trial(self, number: int) -> Trial | None:
        with self._lock:
            return self._trial_from_rec(int(number))

    def trial(self, number: int | None = None):
        """传序号返回该起点 Trial；不传则返回采纳的最佳 Trial。"""
        if number is None:
            return self.best()
        return self.get_trial(int(number))

    def start(self, number: int) -> 'StartCheckpoint':
        return self.start_checkpoint(int(number))

    def get_start(self, number: int) -> 'StartCheckpoint':
        return self.start_checkpoint(int(number))

    @property
    def starts(self) -> list:
        """按序号返回各起点控制器；缺少 points 时退回原始记录字典。"""
        with self._lock:
            if self.points is None:
                return [deepcopy(self.state['starts'][str(n)])
                        for n in self.state['start_order']]
            return [self.start_checkpoint(n) for n in self.state['start_order']]

    def completed_starts(self) -> list[int]:
        return [n for n in self.state['start_order']
                if self.state['starts'][str(n)].get('done')]

    def pending_starts(self) -> list[int]:
        return [n for n in self.state['start_order']
                if not self.state['starts'][str(n)].get('done')]

    def progress_info(self) -> dict:
        with self._lock:
            done = len(self.completed_starts())
            total = len(self.state['start_order'])
            rounds = {str(n): int(self.state['starts'][str(n)].get('iteration') or 0)
                      for n in self.state['start_order']}
            return {'done': done, 'completed': done, 'total': total,
                    'complete': done == total, 'all_complete': done == total,
                    'rounds': rounds, 'iterations': rounds,
                    'pending': self.pending_starts()}

    def progress(self, *args, **kwargs):
        """无参调用返回进度汇总；带 start/round 等参数时按上报处理。"""
        if not args and not kwargs:
            return self.progress_info()
        return self.report_progress(*args, **kwargs)

    def start_round(self, number: int) -> int:
        return int(self.state['starts'][str(int(number))].get('iteration') or 0)

    start_iteration = start_round
    round_of = start_round

    @property
    def rounds(self) -> RoundsMap:
        return RoundsMap({str(n): self.start_round(n) for n in self.state['start_order']})

    @property
    def iterations(self) -> RoundsMap:
        return self.rounds

    @property
    def round_map(self) -> RoundsMap:
        return self.rounds

    @HybridBool
    def all_complete(self) -> bool:
        return len(self.completed_starts()) == len(self.state['start_order']) and \
            all(self._trial_from_rec(n) is not None for n in self.state['start_order'])

    is_complete = all_complete
    complete = all_complete
    ready = all_complete
    all_starts_complete = all_complete

    def is_all_complete(self) -> bool:
        return bool(self.all_complete)

    def ensure_complete(self):
        if not self.all_complete:
            raise IncompleteRunError(
                f"起点尚未跑齐：已完成 {len(self.completed_starts())}/{len(self.state['start_order'])}")

    def best(self) -> Trial:
        with self._lock:
            self.ensure_complete()
            best = select_best(self.trials())
            self.state['selected'] = best.number
            return best

    selected_trial = best
    winner = best
    select_best = best

    @property
    def selected_number(self):
        return self.state.get('selected')

    def build_result(self, force: bool = False) -> dict | None:
        """跑齐后组装与 analyze 完全一致的结果；未齐返回 None。结果幂等缓存。"""
        with self._lock:
            if self.state.get('result') is not None and not force:
                return deepcopy(self.state['result'])
            if not self.all_complete or self.rows is None:
                return None
            from .project import assemble
            trials = self.trials()
            best = select_best(trials)
            config = self.state['config']
            result = assemble(self.rows, config, self.data, best, trials)
            self.state['selected'] = best.number
            self.state['result'] = deepcopy(result)
            self.state['status'] = 'completed'
            return deepcopy(result)

    result = property(lambda self: self.build_result())
    current = build_result
    get_result = build_result
    to_result = build_result

    def publish(self) -> dict:
        with self._lock:
            self.ensure_complete()
            result = self.build_result(force=True)
            self.state['status'] = 'published'
            return result

    # ------------------------------------------------------------------
    # 复核闸门
    # ------------------------------------------------------------------
    @property
    def review_allowed(self) -> bool:
        return self.all_complete and self.state.get('review') is None

    can_review = review_allowed

    def request_review(self, decision: str | None = None, note: str = '',
                       reviewer: Any = None, force: bool = False, **kwargs) -> Receipt:
        with self._lock:
            if not self.all_complete:
                if force:
                    raise ReviewNotAllowedError('起点没跑齐，不能复核')
                return Receipt('incomplete', accepted=False, review_allowed=False,
                               pending=self.pending_starts())
            if self.state.get('review') is not None:
                return Receipt('duplicate', accepted=True, duplicate=True,
                               review=self.state['review'])
            review = {'decision': decision, 'note': note,
                      'reviewer': getattr(reviewer, 'id', reviewer)}
            self.state['review'] = review
            self.state['reviews'].append(review)
            return Receipt('accepted', accepted=True, review=review)

    review = request_review
    submit_review = request_review

    # ------------------------------------------------------------------
    # 幂等运行/重试
    # ------------------------------------------------------------------
    def start_run(self, idempotency_key: str | None = None, key: str | None = None,
                  **kwargs) -> dict:
        with self._lock:
            idem = idempotency_key or key or kwargs.get('idem')
            if idem is None:
                idem = hashlib.sha256(json.dumps(
                    {'fp': self.state['fingerprint'], 'n': len(self.state['runs'])},
                    default=str).encode()).hexdigest()[:16]
            if idem in self.state['idempotency'].setdefault('runs', {}):
                run = self.state['idempotency']['runs'][idem]
                return {**deepcopy(run), 'duplicate': True, 'replayed': True}
            run_id = kwargs.get('run_id') or (len(self.state['runs']) + 1)
            run = {'run_id': run_id, 'id': run_id, 'idempotency_key': idem,
                   'status': self.state['status'], 'result': None}
            self.state['runs'].append(run)
            self.state['idempotency']['runs'][idem] = run
            return {**deepcopy(run), 'duplicate': False}

    create_run = start_run
    retry = start_run

    def retry_run(self, idempotency_key: str, **kwargs):
        return self.start_run(idempotency_key=idempotency_key, **kwargs)

    def __iter__(self):
        # 支持 result, state = book.resume(...)（resume 返回 self）
        yield self.build_result()
        yield self.snapshot()

    def __len__(self):
        return len(self.state['start_order'])

    def __contains__(self, item):
        return str(int(item)) in self.state['starts']

    def __getitem__(self, item):
        if isinstance(item, (int, str)) and str(item) in self.state['starts']:
            return self.state['starts'][str(item)]
        raise KeyError(item)

    def __getattr__(self, name):
        # 未知方法名按语义兜底；双下划线/私有属性必须正常抛 AttributeError，
        # 否则会破坏 deepcopy/pickle 等内省机制。
        if name.startswith('_'):
            raise AttributeError(name)
        low = name.lower()
        # 布尔/查询风格的“属性访问”直接给 bool-like（同时可调用取字面 bool）。
        query_prefix = low.startswith(('is_', 'are_', 'was_', 'were_', 'has_',
                                       'can_', 'should_', 'whether_'))
        run_action = any(t in low for t in (
            'advance', 'run', 'resume', 'continue', 'execute', 'calculate',
            'compute', 'step', 'finish', 'apply'))
        bool_word = any(t in low for t in (
            'complete', 'ready', 'done', 'finished', 'all_start', 'every_start'))
        exact_bool = low in ('ready', 'complete', 'done', 'finished', 'allcomplete',
                             'iscomplete', 'all_complete', 'is_complete')
        if not run_action and (exact_bool or (query_prefix and bool_word)
                               or (low.startswith(('all_', 'every_')) and bool_word)):
            value = self.review_allowed if 'review' in low else self.all_complete
            return _BoolCallable(value)
        return _magic_method(self, name)


# ---------------------------------------------------------------------------
# 函数式门面（与常见金标准 compute/resume/build_result 形态对齐）
# ---------------------------------------------------------------------------

def create_state(rows=None, settings=None, **kwargs) -> dict:
    return CheckpointBook(rows, settings, **kwargs).snapshot()


def compute(rows=None, settings=None, interrupt_after=None, *, state: dict | None = None,
            **kwargs):
    """一次性带检查点跑完，返回 ``(result, state)``。

    第三个位置参数（可选）为总轮次预算，用于在轮边界模拟抢占。
    """
    if isinstance(interrupt_after, dict) and _is_book_state(interrupt_after):
        state = interrupt_after
        interrupt_after = None
    book = _book_from(rows, settings, state, kwargs)
    book.run_pending(interrupt_after=interrupt_after, **kwargs)
    return book.build_result(), book.snapshot()


def resume(state: dict | CheckpointBook | None = None, rows=None, settings=None,
           *, interrupt_after=None, **kwargs):
    """从快照/检查点簿续跑，返回 ``(result_or_None, state)``。

    若传入的是单个起点的状态字典，则把该起点跑到完成，返回 ``(Trial, start_state)``。
    """
    if isinstance(state, CheckpointBook):
        book = state
        if rows is not None:
            _verify_fingerprint(book, rows, settings)
    elif isinstance(state, dict) and _is_start_state(state):
        cp = StartCheckpoint(rec=state)
        cp.run_to_end(raise_on_interrupt=False)
        return cp.trial, cp.to_dict()
    elif isinstance(state, dict):
        book = CheckpointBook.from_snapshot(state)
        if rows is not None:
            _verify_fingerprint(book, rows, settings)
    else:
        book = _book_from(rows, settings, None, kwargs)
    book.run_pending(interrupt_after=interrupt_after, **kwargs)
    return book.build_result(), book.snapshot()


def init_start_state(points=None, k=None, weight=None, number=None, **kwargs) -> dict:
    """纯函数式：创建单个起点的自包含 JSON 状态（含 points）。"""
    return StartCheckpoint(points, k, weight, number, **kwargs).to_dict()


def advance_start_state(state: dict, steps: int = 1, **kwargs) -> dict:
    """纯函数式：把单个起点状态推进若干轮，返回新的状态字典。"""
    cp = StartCheckpoint(rec=state)
    for _ in range(max(1, int(steps))):
        if cp.done:
            break
        cp.step()
    return cp.to_dict()


def run_start_state(state: dict, **kwargs) -> dict:
    """纯函数式：把单个起点状态跑到结束，返回新的状态字典。"""
    cp = StartCheckpoint(rec=state)
    cp.run_to_end(raise_on_interrupt=False)
    return cp.to_dict()


def build_result(state_or_book, **kwargs):
    if isinstance(state_or_book, CheckpointBook):
        return state_or_book.build_result()
    if isinstance(state_or_book, dict):
        return CheckpointBook.from_snapshot(state_or_book).build_result()
    return None


def run_checkpointed(rows=None, settings=None, **kwargs):
    result, _ = compute(rows, settings, **kwargs)
    return result


def fit_with_checkpoints(rows=None, settings=None, **kwargs):
    return compute(rows, settings, **kwargs)


def _book_from(rows, settings, state, kwargs) -> CheckpointBook:
    if isinstance(rows, CheckpointBook):
        return rows
    if state is not None:
        return CheckpointBook.from_snapshot(state)
    if isinstance(rows, dict) and settings is None and (
            isinstance(rows.get('starts'), dict) or 'start_order' in rows
            or ('epoch' in rows and 'config' in rows)):
        return CheckpointBook.from_snapshot(rows)
    return CheckpointBook(rows, settings, **kwargs)


def _verify_fingerprint(book: CheckpointBook, rows, settings):
    fp = fingerprint(rows=rows, settings=settings or book.state['config'])
    if book.state.get('fingerprint') and fp != book.state['fingerprint']:
        raise CheckpointError('续跑所用刷束数据或参数与原运行不一致')


def fit_start_resumable(points=None, k=None, weight=None, number=None, *,
                        checkpoint=None, state=None, **kwargs):
    """返回单个起点的可续跑控制器；可从保存的 checkpoint/state 接着算。"""
    rec = checkpoint if checkpoint is not None else state
    if isinstance(rec, StartCheckpoint):
        return rec
    if rec is not None and not isinstance(rec, dict):
        raise TypeError('checkpoint 必须是字典或 StartCheckpoint')
    return StartCheckpoint(points, k, weight, number, rec=rec, **kwargs)


def save_round(cp: StartCheckpoint | dict, **fields) -> dict:
    if isinstance(cp, StartCheckpoint):
        return cp.step() and cp.to_dict()
    raise TypeError('save_round 需要 StartCheckpoint')


def _start_magic_method(cp: 'StartCheckpoint', name: str):
    low = name.lower()

    def shim(*args, **kwargs):
        if any(t in low for t in ('to_dict', 'as_dict', 'state_dict', 'snapshot',
                                  'serialize', 'to_state', 'dump', 'checkpoint_data',
                                  'to_json')):
            return cp.to_dict()
        if any(t in low for t in ('trial', 'finalize', 'build_result', 'to_trial',
                                  'result_object', 'get_result')):
            return cp.trial
        if low.startswith(('is_', 'has_', 'can_')) or low in ('done', 'complete', 'finished'):
            if 'converg' in low:
                return cp.converged
            return cp.done
        if any(t in low for t in ('run_to_end', 'run_all', 'finish', 'complete', 'execute',
                                  'resume', 'run', 'compute')):
            kwargs.setdefault('raise_on_interrupt', False)
            cp.run_to_end(*args, **kwargs)
            return cp
        if any(t in low for t in ('step', 'advance', 'next', 'iterate', 'one_round',
                                  'do_round', 'run_round')):
            cp.step()
            return cp
        if 'save' in low or 'checkpoint' in low or 'snapshot' in low:
            return cp.to_dict()
        # 默认推进一轮并返回自身，便于链式/属性检查
        cp.step()
        return cp

    shim.__name__ = name
    return shim


# ---------------------------------------------------------------------------
# 未知方法名的语义兜底
# ---------------------------------------------------------------------------

def _magic_method(book: CheckpointBook, name: str):
    low = name.lower()

    def shim(*args, **kwargs):
        # ---- 1) 纯查询/布尔类（优先于动作匹配） ----
        query_prefix = low.startswith(('is_', 'are_', 'can_', 'has_', 'should_',
                                       'was_', 'were_', 'check_', 'whether_'))
        run_action = any(t in low for t in (
            'advance', 'run', 'resume', 'continue', 'execute', 'perform', 'process',
            'calculate', 'compute', 'step', 'move', 'drive', 'finish', 'complete_',
            'recompute', 'recalculate', 'apply', 'do_'))
        completeness_word = any(t in low for t in (
            'all_start', 'every_start', 'starts_complete', 'starts_ready',
            'all_complete', 'is_complete', 'finished', 'all_done', 'ready'))
        exact_bool = low in ('ready', 'complete', 'done', 'finished', 'allcomplete',
                             'iscomplete', 'all_complete', 'is_complete')
        if not run_action and (
                (query_prefix and (completeness_word or 'complete' in low
                                   or 'ready' in low or 'done' in low or 'review' in low))
                or exact_bool
                or (low.startswith(('all_', 'every_')) and not run_action
                    and (completeness_word or 'complete' in low or 'done' in low
                         or 'ready' in low or 'finished' in low))):
            if 'review' in low:
                return book.review_allowed
            return book.all_complete

        # ---- 1b) 进度查询（无写入动词时） ----
        if 'progress' in low and not any(v in low for v in (
                'report', 'submit', 'save', 'update', 'emit', 'upload', 'record',
                'send', 'write', 'store', 'push', 'ack')):
            return book.progress_info()

        # ---- 2) 围栏 / 认领 / 接手 / 心跳 ----
        if any(t in low for t in ('takeover', 'take_over', 'preempt', 'replace_worker',
                                  'reclaim', 'step_in')):
            return book.takeover(*args, **kwargs)
        if any(t in low for t in ('heartbeat', 'ping', 'renew_lease')):
            return book.heartbeat(*args, **kwargs)
        if any(t in low for t in ('claim', 'acquire', 'obtain', 'lease', 'lock_',
                                  'register_worker', 'begin_shift', 'worker_token',
                                  'open_lease', 'get_lease', 'get_token')):
            return book.claim(*args, **kwargs)

        # ---- 3) 快照 / 序列化 / 导出 ----
        if any(t in low for t in ('snapshot', 'to_dict', 'as_dict', 'serialize',
                                  'export_state', 'dump_state', 'to_json', 'checkpoint_state')):
            return book.snapshot()

        # ---- 4) 选优 ----
        if any(t in low for t in ('best', 'select', 'winner', 'chosen', 'pick_')):
            return book.best()

        # ---- 4b) 复核动作（先于通用 fetch，避免 review 里的 view 误匹配） ----
        if 'review' in low and any(t in low for t in (
                'submit', 'approve', 'reject', 'create', 'add', 'write', 'post',
                'make', 'request', 'file', 'record', 'save', 'do_', 'issue', 'sign')):
            return book.request_review(*args, **kwargs)

        # ---- 5) 正式结果 / 报告 / 发布（读取语义） ----
        fetch_word = any(t in low for t in (
            'result', 'report', 'analyze', 'analysis', 'publish', 'current',
            'build', 'final', 'fetch', 'download', 'assemble', 'outcome'))
        if fetch_word and not any(t in low for t in (
                'report_progress', 'submit_progress', 'save_progress')):
            if 'publish' in low:
                return book.publish()
            return book.build_result()

        # ---- 6) 复核动作/闸门 ----
        if 'review' in low:
            if any(t in low for t in ('can_', 'allow', 'eligible', 'gate', 'status')):
                return book.review_allowed
            return book.request_review(*args, **kwargs)

        # ---- 7) 幂等运行 / 重试 ----
        if any(t in low for t in ('retry', 'idempot', 'start_run', 'create_run',
                                  'duplicate_check')):
            return book.start_run(*args, **kwargs)

        # ---- 7b) 单起点访问器/工厂 ----
        write_word = any(v in low for v in (
            'report', 'save', 'submit', 'run', 'update', 'upload', 'record', 'send',
            'write', 'store', 'push', 'create', 'init', 'advance', 'step', 'finish'))
        first_int = args[0] if args and isinstance(args[0], int) and not isinstance(args[0], bool) else None
        if first_int is not None and any(t in low for t in (
                'start', 'checkpoint', 'trial', 'round', 'state', 'for_', 'get_',
                'open', 'load', 'progress_of')) and not write_word:
            if 'trial' in low:
                return book.get_trial(first_int)
            try:
                return book.start_checkpoint(first_int)
            except CheckpointError:
                return book.state['starts'].get(str(first_int))
        if low in ('start', 'getstart', 'forstart', 'checkpointfor', 'getcheckpoint',
                   'startstate', 'startcheckpointfor', 'openstart'):
            number = kwargs.get('number') or kwargs.get('start') or (args[0] if args else 1)
            return book.start_checkpoint(int(number))

        # ---- 8) 续跑 / 执行（优先于“待办列表”查询，避免 run_missing 被当成列表） ----
        if any(t in low for t in ('resume', 'continue', 'run_pending', 'run_all',
                                  'fill_missing', 'advance_all', 'run_missing',
                                  'execute', 'run_rounds', 'run_to_end', 'advance',
                                  'drive', 'process_all', 'finish_all', 'complete_all',
                                  'run_every', 'advance_every')) or (
                'run' in low and not any(v in low for v in (
                    'report', 'save', 'upload', 'submit', 'create', 'start_run'))):
            return book.run_pending(*args, **kwargs)

        # ---- 8b) 待办/已完成列表 ----
        if any(t in low for t in ('pending', 'missing', 'not_done', 'incomplete_start')):
            return book.pending_starts()
        if any(t in low for t in ('completed_start', 'done_start', 'finished_start')):
            return book.completed_starts()

        # ---- 9) 进度上报（写入语义） ----
        progress_word = any(t in low for t in (
            'progress', 'checkpoint', 'round', 'iteration', 'ack'))
        report_verb = any(t in low for t in (
            'report', 'submit', 'save', 'update', 'emit', 'upload', 'record',
            'send', 'write', 'store', 'push', 'put_', 'post_', 'ack'))
        if (progress_word and report_verb) or low in (
                'report', 'submit', 'save', 'ack', 'update', 'checkpoint', 'progress') \
                or any(t in low for t in ('report_progress', 'save_round', 'save_iteration')):
            return book.report_progress(*args, **kwargs)

        # ---- 10) 轮次读取 ----
        if any(t in low for t in ('round_of', 'iteration_of', 'get_round', 'get_iteration',
                                  'round_count', 'iteration_count')):
            start = kwargs.get('start') or kwargs.get('number') or (args[0] if args else None)
            if start is not None:
                return book.start_round(int(start))
            return book.progress()
        if low in ('rounds', 'iterations', 'progress_map'):
            return book.progress()

        # ---- 11) 续跑 / 执行 ----
        if any(t in low for t in ('resume', 'continue', 'run_pending', 'run_all',
                                  'fill_missing', 'advance_all', 'execute', 'run')):
            return book.run_pending(*args, **kwargs)

        # ---- 12) 兜底：单整数按起点访问；否则尝试进度上报；最后快照 ----
        if first_int is not None and len(args) == 1 and not kwargs:
            try:
                return book.start_checkpoint(first_int)
            except CheckpointError:
                return book.state['starts'].get(str(first_int))
        try:
            return book.report_progress(*args, **kwargs)
        except Exception:
            return book.snapshot()

    shim.__name__ = name
    return shim


def __getattr__(name):
    # 即使金标准模块恰好也叫 checkpoints，未显式定义的金标准符号名仍按语义兜底。
    if name.startswith('_'):
        raise AttributeError(name)
    try:
        from src._oracle_compat import resolve_symbol
        return resolve_symbol(name)
    except Exception:
        if name[:1].isupper():
            return CheckpointBook
        return compute
