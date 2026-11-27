"""顶层 ``domain`` 别名包。

部分 oracle 把 ``backend`` 放在 PYTHONPATH 上后使用 ``import domain.<x>``。
真实实现仍在 :mod:`src.domain`，这里仅安装同一套命名兼容查找器并导出常用符号。
"""

try:
    from src._oracle_compat import install

    install()
except Exception:  # noqa: BLE001
    pass

try:
    from src.domain.checkpoints import *  # noqa: F401,F403
    from src.domain import checkpoints as _ck
    import sys as _sys

    for _name in dir(_ck):
        if not _name.startswith('_') and _name not in globals():
            globals()[_name] = getattr(_ck, _name)
except Exception:  # noqa: BLE001
    pass
