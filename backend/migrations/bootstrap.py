from sqlalchemy import inspect, text

from src.config.database import Base, engine
from src.models import account, dataset, review, run  # noqa: F401


# 已发布 SQLite 卷不会因 create_all 自动补列；这里做只增不删的轻量迁移。
_ADDITIVE_COLUMNS = {
    'analysis_runs': {
        'idempotency_key': 'VARCHAR(80)',
        'epoch': 'INTEGER NOT NULL DEFAULT 0',
        'owner': 'VARCHAR(140)',
        'progress': 'JSON',
        'selected_start': 'INTEGER',
    },
}


def _apply_additive_columns():
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    with engine.begin() as connection:
        for table, columns in _ADDITIVE_COLUMNS.items():
            if table not in existing_tables:
                continue
            present = {column['name'] for column in inspector.get_columns(table)}
            for name, ddl in columns.items():
                if name not in present:
                    connection.execute(text(f'ALTER TABLE {table} ADD COLUMN {name} {ddl}'))


def bootstrap():
    Base.metadata.create_all(engine)
    _apply_additive_columns()
