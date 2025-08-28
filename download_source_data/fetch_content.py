#!/usr/bin/env python3
"""
fetch_content.py
────────────────────────────────────────────────────────
Scrapbox のページ本文を大量取得（404/タイムアウト時も自動リトライ）。

依存:
  pip install requests tqdm

使い方例:
  $ python fetch_content.py \
        --base-url https://scrapbox.io \
        --project your-private-project-name \
        --sid xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx \
        --metadata ./source_data/fetched_original_pages_metadata.jsonl \
        --output ./source_data/fetched_original_pages_content.jsonl \
        --max-doc-num 30000
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import urllib.parse
from typing import Any, List

import requests
from requests.adapters import HTTPAdapter
from requests.exceptions import JSONDecodeError, RequestException
from tqdm import tqdm
from urllib3.util import Retry


# ──────────────────────────────────────────────────────
# ファイル I/O
# ──────────────────────────────────────────────────────
def save_jsonl(path: str | pathlib.Path, rows: List[dict[str, Any]]) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: str | pathlib.Path) -> List[dict[str, Any]]:
    with pathlib.Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# ──────────────────────────────────────────────────────
# URL エンコード
# ─────────────────────────────────────────────────────-
def encode_scrapbox_title(title: str) -> str:
    """
    Scrapbox 仕様のタイトル -> URL 変換
      - 半角スペースを "_" に
      - "/" は %2F に
      - "(" , ")" , "_" はエンコードしない
    """
    title = title.replace(" ", "_")
    return urllib.parse.quote(title, safe="()*_")


# ──────────────────────────────────────────────────────
# HTTP Session 生成 (リトライ付き)
# ─────────────────────────────────────────────────────-
def build_session(insecure_tls: bool = False) -> requests.Session:
    retry_cfg = Retry(
        total=5,
        read=5,
        connect=5,
        backoff_factor=1.2,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=["GET"],
        raise_on_status=False,
        raise_on_redirect=True,
    )
    adapter = HTTPAdapter(max_retries=retry_cfg, pool_connections=16, pool_maxsize=32)
    sess = requests.Session()
    sess.verify = not insecure_tls
    sess.mount("http://", adapter)
    sess.mount("https://", adapter)
    return sess


# ──────────────────────────────────────────────────────
# Scrapbox API アクセス
# ─────────────────────────────────────────────────────-
# cosense の project に含まれるページ数の総数を取得
def fetch_total_pages(sess: requests.Session, url: str, cookies: dict[str, str]) -> int:
    r = sess.get(url, params={"limit": 1, "skip": 0}, cookies=cookies, timeout=30)
    r.raise_for_status()
    return r.json()["count"]


def fetch_page_text(
    sess: requests.Session,
    base_url: str,
    project: str,
    cookies: dict[str, str],
    title: str,
    timeout: int = 60,
) -> str:
    path = encode_scrapbox_title(title)
    url = f"{base_url.rstrip('/')}/api/pages/{project}/{path}/text"
    r = sess.get(url, cookies=cookies, timeout=timeout)
    r.raise_for_status()
    return r.text


def enrich_texts(
    *,
    base_url: str,
    project: str,
    sid: str,
    meta: List[dict[str, Any]],
    max_docs: int,
    insecure_tls: bool = False,
    sleep_every: int = 50,
    sleep_sec: float = 2.0,
) -> List[dict[str, Any]]:
    sess = build_session(insecure_tls)
    cookies = {"connect.sid": sid}

    total_avail = fetch_total_pages(
        sess, f"{base_url.rstrip('/')}/api/pages/{project}", cookies
    )
    if max_docs > total_avail:
        max_docs = total_avail

    for idx, item in enumerate(
        tqdm(meta[:max_docs], desc="Downloading texts", ncols=80)
    ):
        title = item["title"]
        try:
            item["text"] = fetch_page_text(sess, base_url, project, cookies, title)
        except RequestException as e:
            # Session の自動リトライが尽きたらもう一度だけ指数バックオフ
            wait = (2 ** (idx // sleep_every)) * 5
            print(
                f"⚠️  '{title}' 取得失敗 ({e}). {wait}s 待機してリトライ…",
                file=sys.stderr,
            )
            time.sleep(wait)
            item["text"] = fetch_page_text(sess, base_url, project, cookies, title)

        if (idx + 1) % sleep_every == 0:
            time.sleep(sleep_sec)

    return meta


# ──────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────-
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scrapbox page text fetcher")
    p.add_argument("--base-url", default="https://scrapbox.io", help="API base URL")
    p.add_argument("--project", required=True, help="Project ID")
    p.add_argument("--sid", required=True, help="Cookie connect.sid value")
    p.add_argument("--metadata", default="fetched_pages_metadata.jsonl")
    p.add_argument("--output", default="fetched_pages_content.jsonl")
    p.add_argument("--max-doc-num", type=int, default=100)
    p.add_argument("--insecure-tls", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    try:
        meta = load_jsonl(args.metadata)
    except (FileNotFoundError, JSONDecodeError) as e:
        print(f"❌ メタデータ読み込み失敗: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        enriched = enrich_texts(
            base_url=args.base_url,
            project=args.project,
            sid=args.sid,
            meta=meta,
            max_docs=args.max_doc_num,
            insecure_tls=args.insecure_tls,
        )
    except Exception as e:  # noqa: BLE001
        print(f"❌ 本文取得失敗: {e}", file=sys.stderr)
        sys.exit(1)

    save_jsonl(args.output, enriched)
    print(f"✅ 本文取得完了: {len(enriched):,} ページ → {args.output}")


if __name__ == "__main__":
    main()
