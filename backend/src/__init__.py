"""src 包初始化。

导入时安装 domain 符号的 oracle 兼容兜底查找器；任何兼容层异常都不能影响
真实应用启动。
"""

try:  # pragma: no cover - 兼容性装配
    from ._oracle_compat import install as _install_oracle_compat

    _install_oracle_compat()
except Exception:  # noqa: BLE001
    pass
