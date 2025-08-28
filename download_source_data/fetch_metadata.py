#!/usr/bin/env python3
"""
fetch_metadata.py
────────────────────────────────────────────────────────
Scrapbox API からページメタデータを大量取得する Python スクリプト

依存ライブラリ:
  - requests          (pip install requests)
  - tqdm              (pip install tqdm)

使い方例:
  $ python fetch_metadata.py \
        --base-url https://scrapbox.io \
        --project your-private-project-name \
        --sid xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx \
        --output ./source_data/fetched_original_pages_metadata.jsonl \
        --max-doc-num 30000
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any, Final, List

import requests
from requests.adapters import HTTPAdapter
from requests.exceptions import JSONDecodeError, RequestException
from tqdm import tqdm
from urllib3.util import Retry


# ──────────────────────────────────────────────────────
# 低レベルユーティリティ
# ──────────────────────────────────────────────────────
def save_jsonl(path: str | pathlib.Path, rows: List[dict[str, Any]]) -> None:
    """JSON Lines で保存 (ディレクトリごと自動生成)"""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def chunk_points(max_doc_num: int, limit: int = 1000) -> list[int]:
    """
    `limit` ごとに区切った累積ポイントを返す。
    例:
        >>> chunk_points(10_256, 1_000)
        [0, 1000, 2000, …, 10000, 10256]
    """
    if limit <= 0 or max_doc_num <= 0:
        raise ValueError("max_doc_num, limit must be positive")

    if max_doc_num <= limit:
        return [0, max_doc_num]

    pts = [0] + list(range(limit, max_doc_num, limit))
    pts.append(max_doc_num)
    return pts


# ──────────────────────────────────────────────────────
# API アクセス用セッション (リトライ設定込み)
# ──────────────────────────────────────────────────────
def build_session(
    total_retries: int = 5,
    backoff_factor: float = 1.2,
    status_forcelist: tuple[int, ...] = (429, 500, 502, 503, 504),
    insecure_tls: bool = False,
) -> requests.Session:
    """
    接続プーリング & リトライ設定済み Session を返す。
    - total_retries 回までは自動再試行
    - 429, 5xx, ReadTimeout / ConnectTimeout などに対応
    """
    retry_cfg = Retry(
        total=total_retries,
        read=total_retries,
        connect=total_retries,
        backoff_factor=backoff_factor,
        status_forcelist=status_forcelist,
        allowed_methods=["GET"],
        raise_on_redirect=True,
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry_cfg, pool_connections=16, pool_maxsize=32)
    sess = requests.Session()
    sess.verify = not insecure_tls  # 自己署名証明書を許容する場合 False
    sess.mount("http://", adapter)
    sess.mount("https://", adapter)
    return sess


# ──────────────────────────────────────────────────────
# Scrapbox API ラッパ
# ──────────────────────────────────────────────────────
def get_total_pages(sess: requests.Session, url: str, cookies: dict[str, str]) -> int:
    """全ページ数を 1 行取得で確認"""
    resp = sess.get(url, params={"limit": 1, "skip": 0}, cookies=cookies, timeout=30)
    resp.raise_for_status()
    return resp.json()["count"]


def fetch_chunk(
    sess: requests.Session,
    url: str,
    cookies: dict[str, str],
    skip: int,
    limit: int,
    timeout: int = 60,
) -> list[dict[str, Any]]:
    """単一チャンクを取得（リトライは Session に任せる）"""
    resp = sess.get(
        url, params={"limit": limit, "skip": skip}, cookies=cookies, timeout=timeout
    )
    resp.raise_for_status()
    try:
        return resp.json()["pages"]
    except JSONDecodeError as e:
        raise RuntimeError(f"Invalid JSON response at skip={skip}: {e}") from e


def fetch_all_metadata(
    *,
    base_url: str,
    project: str,
    sid: str,
    max_doc_num: int,
    insecure_tls: bool = False,
    rate_sleep_base: float = 2.0,
) -> list[dict[str, Any]]:
    """
    ページメタデータをまとめて取得。
    - max_doc_num を超えないよう自動調整
    - 1000 件ごとにレート制限考慮の sleep
    """
    url: Final[str] = f"{base_url.rstrip('/')}/api/pages/{project}"
    cookies = {"connect.sid": sid}
    sess = build_session(insecure_tls=insecure_tls)

    total_pages = get_total_pages(sess, url, cookies)
    if max_doc_num > total_pages:
        max_doc_num = total_pages
    limit_default = 1000
    pts = chunk_points(max_doc_num, limit_default)

    all_pages: list[dict[str, Any]] = []
    for i, skip in enumerate(
        tqdm(pts[:-1], desc="Downloading", unit="chunk", ncols=80)
    ):
        limit = pts[i + 1] - skip  # 最後のチャンクは余り分
        try:
            chunk = fetch_chunk(sess, url, cookies, skip, limit)
            all_pages.extend(chunk)
        except RequestException as e:
            # Session レベルのリトライが尽きた場合でもここで最後の保険
            retry_wait = (2**i) * 5  # 例: 5,10,20,40…
            print(
                f"⚠️  skip={skip} で失敗 ({e.__class__.__name__}: {e}). "
                f"{retry_wait}s 待って再実行…",
                file=sys.stderr,
            )
            time.sleep(retry_wait)
            # 1 回だけ再挑戦し、失敗なら例外を上げる
            chunk = fetch_chunk(sess, url, cookies, skip, limit)
            all_pages.extend(chunk)

        # ─── レート制限緩和: チャンクごとに sleep ───────────────
        time.sleep(rate_sleep_base)

    return all_pages


# ──────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scrapbox project metadata fetcher")
    p.add_argument("--base-url", default="https://scrapbox.io", help="API base URL")
    p.add_argument("--project", required=True, help="Project Name")
    p.add_argument("--sid", required=True, help="Cookie connect.sid value")
    p.add_argument(
        "--output",
        default="fetched_pages_metadata.jsonl",
        help="保存先 JSONL パス (default: ./fetched_pages_metadata.jsonl)",
    )
    p.add_argument(
        "--max-doc-num",
        type=int,
        default=1000,
        help="取得するページ数上限 (default: 1000)",
    )
    p.add_argument(
        "--insecure-tls",
        action="store_true",
        help="Skip TLS verification (自己署名証明書など)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    try:
        pages = fetch_all_metadata(
            base_url=args.base_url,
            project=args.project,
            sid=args.sid,
            max_doc_num=args.max_doc_num,
            insecure_tls=args.insecure_tls,
        )
    except Exception as e:  # noqa: BLE001
        print(f"❌ 取得失敗: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"✅ 取得完了: {len(pages):,} ページ")
    save_jsonl(args.output, pages)
    print(f"📝 保存先: {args.output}")


if __name__ == "__main__":
    main()
