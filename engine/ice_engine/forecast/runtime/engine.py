import sqlite3
from collections import Counter
from contextlib import closing
from functools import partial
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from threadpoolctl import threadpool_limits

from ice_engine.core.state import inside
from ice_engine.forecast.personal import kernel
from ice_engine.forecast.runtime import roster_prior as candidate
from ice_engine.individual.storage import read_game
from ice_engine.recovery.store import reader, restricted_sources


class SourceGuard:
    def __init__(self, source, output=None):
        project = Path(source["project"])
        self.allow = {Path(p).as_uri().casefold(): set(tables) for p,tables in source["allow"].items()}
        published = (inside(project, source["published"]["file"])).as_uri().casefold()
        self.allow[published] = {"personal"}
        self.output = str(output) if output else None
        self.output_uri = Path(self.output).as_uri().casefold() if output else None
        self.game_id = source["game"]["game_id"]
        self.attempts = []
        self.opens = Counter()
        self.read_tables = Counter()
        self.network_attempts = 0

    def attempt(self,reason,resource):
        self.attempts.append(dict(game_id=self.game_id,reason=reason,resource=unquote(str(resource))))

    def active(self):
        return restricted_sources(self)

    def _authorize_read(self, tables, addr, action, table, column, database, trigger):
        if action == sqlite3.SQLITE_READ:
            if database != "main" or table not in tables:
                self.attempt("SQL_TABLE_NOT_PREGAME", f"{addr}/{table}")
                return sqlite3.SQLITE_DENY
            self.read_tables[table] += 1
        if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH):
            self.attempt("SQL_ATTACHMENT_FORBIDDEN", addr)
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    # Проверка источника и ограничение доступа таблицами конкретного матча
    def authorizer(self, path):
        addr = path.as_uri()
        key = addr.casefold()
        tables = {"personal", "partition_meta"} if key == self.output_uri else self.allow.get(key)
        if not tables:
            self.attempt("DATABASE_NOT_ON_READ_ONLY_ALLOWLIST", addr)
            raise PermissionError(f"R10_PREGAME_DATABASE_REFUSED {addr}")
        self.opens[path.name] += 1

        authorize = partial(self._authorize_read, tables, addr)

        return authorize


def addressed(path,table,g):
    with closing(reader(path)) as db:
        return read_game(db,table,g)


def initialize_worker():
    threadpool_limits(limits=1)
    # Перед замером прогреваем обе ветви с той же сигнатурой Numba,
    # что и в опубликованной версии
    s=np.asarray([[2,1],[0,2]],dtype=np.int32)
    k=np.asarray([1,1],dtype=np.int64)
    kernel.named_probabilities(s,k,np.full((4,2),.2),0)
    candidate.exact_prior(np.array([1.,2.]),np.array([.5,.5]),k)
    a=np.ones((2,2))
    candidate.prefix_table(a,1)
    candidate.state_mass(a,np.zeros((2,2),dtype=np.int64),np.array([True,False]),a,a,a,a,a)
