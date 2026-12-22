"""Read-only access over prepared Parquet. File and column names are server-controlled."""

import json
from contextlib import contextmanager
from typing import Literal

import duckdb
from fastapi import APIRouter, HTTPException, Query

from . import replay
from .config import DATA, MODE, REAL

router = APIRouter(prefix="/dataset")
Split = Literal["train", "val"]


@contextmanager
def opened():
    if not (DATA / "split_manifest.json").exists():
        raise HTTPException(503, "Jeu de données non préparé")
    with duckdb.connect(config={"threads": 1, "memory_limit": "128MB"}) as conn:
        yield conn


def page(conn, query, args, cursor, limit):
    result = conn.execute(query + " LIMIT ? OFFSET ?", [*args, limit + 1, cursor])
    names = [col[0] for col in result.description]
    rows = result.fetchall()
    return {
        "items": [dict(zip(names, r)) for r in rows[:limit]],
        "next_cursor": cursor + limit if len(rows) > limit else None,
    }


def file(split: Split) -> str:
    return str(DATA / "interactions" / split / "part.parquet")


def interval(start, end):
    a = start if start is not None else 0
    b = end if end is not None else 10**11
    if not 0 <= a <= b <= 10**11:
        raise HTTPException(422, "Dates invalides")
    return [a, b]


@router.get("/stats")
def stats(split: Split = "train", from_ts: float | None = None, to_ts: float | None = None):
    bounds = interval(from_ts, to_ts)
    with opened() as conn:
        args = [file(split), *bounds]
        restrict = " FROM read_parquet(?) WHERE ts BETWEEN ? AND ?"
        row = conn.execute(
            "SELECT count(*),count(distinct user_id),count(distinct video_id),min(ts),max(ts)" + restrict,
            args,
        ).fetchone()

        def hist(expr):
            return conn.execute(
                f"SELECT {expr},count(*)" + restrict + " GROUP BY 1 ORDER BY 1", args
            ).fetchall()

        categories = conn.execute(
            """
            WITH counts AS (SELECT video_id,count(*) AS n FROM read_parquet(?)
            WHERE ts BETWEEN ? AND ? GROUP BY 1)
            SELECT coalesce(json_extract_string(category_paths,'$[0][0]'),'UNKNOWN') topic, sum(n)::bigint
            FROM counts LEFT JOIN read_parquet(?) USING(video_id)
            GROUP BY 1 ORDER BY 2 DESC,1 LIMIT 20""",
            [*args, str(DATA / "items.parquet")],
        ).fetchall()
        audit = json.loads((DATA / "audit.json").read_text(encoding="utf8"))
        return {
            "mode": MODE,
            "split": split,
            "n": row[0],
            "users": row[1],
            "items": row[2],
            "start": row[3],
            "end": row[4],
            "ratio_hist": hist("least(3,floor(watch_ratio*10)/10)"),
            "normalized_hist": hist("floor(normalized*10)/10"),
            "duration_hist": hist("least(120,floor(video_duration/5000)*5)"),
            "categories": categories,
            "audit": audit,
        }


@router.get("/items")
def items(
    search: str = Query("", max_length=100),
    category: str = Query("", max_length=100),
    cursor: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
):
    with opened() as conn:
        rows = page(
            conn,
            """SELECT video_id,title,duration_ms,popularity,category_paths
             FROM read_parquet(?) WHERE (contains(lower(title),lower(?)) OR contains(video_id::varchar,?))
             AND contains(lower(category_paths),lower(?)) ORDER BY video_id""",
            [str(DATA / "items.parquet"), search, search, category],
            cursor,
            limit,
        )
        for row in rows["items"]:
            row["category_paths"] = json.loads(row["category_paths"])
        return rows


@router.get("/users")
def users(
    supported: bool = False,
    cursor: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    frozen: bool = False,
):
    if REAL and frozen:
        _, mask = replay.require()
        ids = sorted(mask)[cursor : cursor + limit]
        with opened() as conn:
            counts = (
                dict(
                    conn.execute(
                        "SELECT user_id,n FROM read_parquet(?) WHERE user_id IN (SELECT unnest(?))",
                        [str(DATA / "users.parquet"), ids],
                    ).fetchall()
                )
                if ids
                else {}
            )
        if any(counts.get(uid) is None for uid in ids):
            raise HTTPException(503, "Métadonnées absentes pour un profil gelé")
        return {
            "items": [dict(user_id=uid, n=counts[uid], replay_n=len(mask[uid])) for uid in ids],
            "next_cursor": cursor + limit if cursor + limit < len(mask) else None,
        }
    with opened() as conn:
        return page(
            conn,
            "SELECT user_id,n,replay_n FROM read_parquet(?) WHERE replay_n>=? ORDER BY user_id",
            [str(DATA / "users.parquet"), 20 if supported else 0],
            cursor,
            limit,
        )


def supported_user(uid: int) -> bool:
    with opened() as conn:
        return bool(
            conn.execute(
                "SELECT 1 FROM read_parquet(?) WHERE user_id=? and replay_n>=20",
                [str(DATA / "users.parquet"), uid],
            ).fetchone()
        )


@router.get("/users/{uid}/history")
def history(
    uid: int,
    split: Split = "train",
    cursor: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    from_ts: float | None = None,
    to_ts: float | None = None,
):
    with opened() as conn:
        return page(
            conn,
            """SELECT video_id,watch_ratio,normalized,ts,video_duration FROM read_parquet(?)
             WHERE user_id=? AND ts BETWEEN ? AND ? ORDER BY ts,video_id""",
            [file(split), uid, *interval(from_ts, to_ts)],
            cursor,
            limit,
        )
