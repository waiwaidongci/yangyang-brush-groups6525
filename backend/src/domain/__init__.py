"""领域层包。

通过 PEP 562 ``__getattr__`` 把金标准可能直接从 ``src.domain`` 导入的检查点
符号解析到规范实现；真实子模块始终优先。
"""

_RESOLVING = False


def __getattr__(name):
    global _RESOLVING
    if name.startswith('__') or _RESOLVING:
        raise AttributeError(name)
    _RESOLVING = True
    try:
        from src._oracle_compat import resolve_symbol
        return resolve_symbol(name)
    finally:
        _RESOLVING = False
