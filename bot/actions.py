"""
bot/actions.py
チャット処理・待機キュー・同時実行制御
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import multiprocessing as mp
import os
from collections import deque
from pathlib import Path
from typing import Final
from pydantic_settings import BaseSettings

import app as core_app  # ← BOT_USER_ID を動的参照

# ─── アプリ固有ユーティリティ（同期想定） ─────────────────────────
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError
from slack_sdk.web.async_client import AsyncWebClient

from . import app  # bot/__init__.py が生成
from .middleware import inject_openai_client  # noqa: F401  (副作用 import)

# 環境変数読み込み (.env)
class Settings(BaseSettings):
    SLACK_BOT_TOKEN: str
    SLACK_SIGNING_SECRET: str
    PORT: int
    NGROK_AUTHTOKEN: str | None = None  # ngrok のトークン（オプション）
    SOURCE_JSONL_PATH: str | None = None  # ソース JSONL ファイルのパス（オプション）
    DB_PATH: str = "./vector_db"  # SQL DB のパス
    SAVE_PATH: str = "./results"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings: Final = Settings()

PDF_GUIDE_PATH = Path("./description.pdf")

# ─── Slack クライアント ─────────────────────────────────────────────
client_async = AsyncWebClient(token=os.environ["SLACK_BOT_TOKEN"])
client_sync = WebClient(token=os.environ["SLACK_BOT_TOKEN"])

# ─── 同時実行制御 ──────────────────────────────────────────────────
MAX_CONCURRENT = 4
task_semaphore = asyncio.Semaphore(MAX_CONCURRENT)
queue_waiting: deque[str] = deque()
queue_lock = asyncio.Lock()
processed_events: set[str] = set()
processed_lock = asyncio.Lock()
# キュー管理のグローバル
waiting_message_ts: dict[str, str] = {}  # thread_ts → bot_message_ts

# --- RAG ワーカー起動 ---------------------------------------
# bot/actions.py (ファイルの冒頭または末尾で OK)
rag_process: mp.Process | None = None
rag_q_in: mp.Queue | None = None
rag_q_out: mp.Queue | None = None

RAG_CFG = dict(
    jsonl_path=settings.SOURCE_JSONL_PATH,
    db_dir=settings.DB_PATH,
    model_name="gpt-4.1-mini",
    save_dir=settings.SAVE_PATH,
    api_keys=None,
)
rag_process = rag_q_in = rag_q_out = None  # ← 起動は後で

_next_job_id = itertools.count()  # 応答突合せ用


async def _call_rag_worker(query: str, save_dir: str, api_keys: dict[str]) -> str:
    jid = next(_next_job_id)
    rag_q_in.put((jid, query, save_dir, api_keys))  # 送信

    # 応答を待つ（←ここだけブロッキングにしたくなければ
    #  run_in_executor / asyncio.to_thread でラップ）
    while True:
        rid, ans, err = rag_q_out.get()
        if rid == jid:
            if err:
                raise RuntimeError(err)
            return ans


# ─── 内部ヘルパ ───────────────────────────────────────────────────
def _bot_id() -> str | None:
    """lifespan 後にセットされた BOT_USER_ID を取得"""
    return core_app.BOT_USER_ID


def _mentioned(text: str) -> bool:
    bid = _bot_id()
    return bool(bid and f"<@{bid}>" in text)


async def _post_results_to_slack(
    *,
    channel: str,
    thread_ts: str,
    summary: str,
) -> None:
    """要約を 1 スレッドに投稿"""
    try:
        # 1) 要約
        await client_async.chat_postMessage(
            channel=channel,
            thread_ts=thread_ts,
            text=summary,
        )
    except SlackApiError as e:
        logging.error("Slack upload error: %s", e.response["error"])


# ─── メイン処理コア ───────────────────────────────────────────────
async def _handle_message_core(event: dict, context) -> None:
    channel = event["channel"]
    thread_ts = event.get("thread_ts", event["ts"])
    text_query = event.get("text", "")
    result_save_dir = os.getenv(
        "RESULT_DIR",
        "./results"
    )
    Path(result_save_dir).mkdir(parents=True, exist_ok=True)

    try:
        api_keys = {
            "openai": context.get("openai"),
            "gemini": context.get("gemini"),
            "claude": context.get("claude"),
        }
        summary = await _call_rag_worker(text_query, result_save_dir, api_keys)
        # ④ Slack 投稿
        await _post_results_to_slack(
            channel=channel,
            thread_ts=thread_ts,
            summary=summary,
        )
    except Exception as e:
        logging.exception("Processing error")
        await client_async.chat_postMessage(
            channel=channel,
            thread_ts=thread_ts,
            text=f"処理中にエラーが発生しました: {e}",
        )


# ─── キュー & セマフォ制御 ───────────────────────────────────────
async def queue_and_process(event: dict, context):
    """セマフォで同時実行を MAX_CONCURRENT 本に制限し、順位を通知"""
    channel = event["channel"]
    thread_ts = event.get("thread_ts", event["ts"])
    # イベント固有 ID（重複しなければ何でも可）
    event_id = f"{event['ts']}_{event['channel']}"

    # ① --- キューに登録し順位を計算 -----------------------------------
    # async with queue_lock:
    #     queue_waiting.append(event_id)
    #     position = len(queue_waiting)  # 1 から始まる順位
    #     running_now = MAX_CONCURRENT - task_semaphore._value  # 実行中
    #     total_jobs = running_now + len(queue_waiting)

    #     if position > MAX_CONCURRENT:
    #         await client_async.chat_postMessage(
    #             channel=channel,
    #             thread_ts=thread_ts,
    #             text=(
    #                 "現在処理が混み合っています！"
    #                 f"（全{total_jobs}件）\n"
    #                 "処理が実行されるまで少々お待ちください…🕒"
    #             ),
    #         )
    ####
    ## 待機通知を 1 スレッドにつき 1 つだけ出す
    ####
    async with queue_lock:
        queue_waiting.append(event_id)
        position = len(queue_waiting)
        running_now = MAX_CONCURRENT - task_semaphore._value
        total_jobs = running_now + position  # 実行中job数 + 待機job数

        if total_jobs > MAX_CONCURRENT:
            # すでに通知済みなら update だけ
            if thread_ts in waiting_message_ts:
                bot_msg_ts = waiting_message_ts[thread_ts]
                await client_async.chat_update(
                    channel=channel,
                    ts=bot_msg_ts,
                    text=(
                        "現在処理が混み合っています！"
                        f"（待機 {position} 件 / "
                        f"同時実行 {MAX_CONCURRENT} 件）\n"
                        "処理が開始されるまで少々お待ちください…🕒"
                    ),
                )
            else:
                resp = await client_async.chat_postMessage(
                    channel=channel,
                    thread_ts=thread_ts,
                    text=(
                        "現在処理が混み合っています！"
                        f"（待機 {position} 件 / "
                        f"同時実行 {MAX_CONCURRENT} 件）\n"
                        "処理が開始されるまで少々お待ちください…🕒"
                    ),
                )
                waiting_message_ts[thread_ts] = resp["ts"]

    # ② --- 実行スロットが空くまで待機 -------------------------------
    # async with task_semaphore:
    #     # 処理開始時にキューから自分を抜く
    #     async with queue_lock:
    #         if event_id in queue_waiting:
    #             queue_waiting.remove(event_id)
    #     # 本体処理
    #     await _handle_message_core(event, context)

    # ------------- ③ 実行スロットに入ったあと -----------------------------
    async with task_semaphore:
        # 3-A) まず自分を「待機キュー」から確実に除外する
        async with queue_lock:
            try:
                queue_waiting.remove(event_id)  # deque 用
            except ValueError:
                pass  # 既に無ければ何もしない

        # 3-B) もし “待機中メッセージ” を出していたら
        #      「順番が来ました ✅」に書き換える（または消しても可）
        if thread_ts in waiting_message_ts:
            try:
                await client_async.chat_update(
                    channel=channel,
                    ts=waiting_message_ts[thread_ts],
                    text="✅ 順番が来たので処理を開始します！",
                )
            except SlackApiError as e:
                logging.warning("chat_update failed: %s", e.response["error"])

        # 3-C) --- 本体処理 --------------------------------------------------
        try:
            await _handle_message_core(event, context)
        finally:
            # 3-D) 終了後に待機メッセージを削除（残っている場合のみ）
            if thread_ts in waiting_message_ts:
                try:
                    await client_async.chat_delete(
                        channel=channel,
                        ts=waiting_message_ts.pop(thread_ts),
                    )
                except SlackApiError as e:
                    logging.warning("chat_delete failed: %s", e.response["error"])


# ─── Slack イベントハンドラ ───────────────────────────────────
# @app.event("message")
# async def handle_message_events(body, context, logger):
#     event = body["event"]

#     # BOT 自身の発言・メンション無しは無視
#     if event.get("user") == _bot_id() or not _mentioned(event.get("text", "")):
#         return


#     asyncio.create_task(queue_and_process(event, context))
@app.event("message")
async def handle_message_events(body, context, logger):
    event = body["event"]
    # BOT 自身の発言・メンション無しは無視
    if event.get("user") == _bot_id() or not _mentioned(event.get("text", "")):
        return

    event_id = f"{event['ts']}_{event['channel']}"
    async with processed_lock:
        if event_id in processed_events:
            return  # ❶ 二重実行を完全に防止
        processed_events.add(event_id)

    asyncio.create_task(queue_and_process(event, context))


# ─── Bot 招待時に PDF を送付 ──────────────────────────────────────
@app.event("member_joined_channel")
async def send_setup_pdf_when_bot_joined(body, context, client, logger):
    """
    ボット自身がチャンネルに招待（join）された瞬間に
    初期設定ガイド PDF をアップロードする。
    """
    event = body["event"]

    # ① 参加したのが BOT か確認
    if event.get("user") != _bot_id():
        return  # 人間メンバー join は無視

    channel_id = event["channel"]

    # ② PDF の存在チェック
    if not PDF_GUIDE_PATH.exists():
        logger.error("Guide PDF not found: %s", PDF_GUIDE_PATH)
        return

    # ③ Slack へアップロード
    try:
        await client.files_upload_v2(
            channel=channel_id,
            file=str(PDF_GUIDE_PATH),
            filename=PDF_GUIDE_PATH.name,
            title="Cosense-RAG 初期設定ガイド",
            initial_comment=(
                "ご招待ありがとうございます！🎉\n"
                "まずはこの PDF の説明に従って初回セットアップを完了してください。\n"
                "セットアップが完了したら、以下のような形式でメッセージを送信することで Cosense-RAG を利用できます。\n\n"
                "```\n"
                "@Cosense-RAG\n"
                "BERTのマスク率に関して言及している文書があれば、そのタイトルとともに何が説明されていたのか一言で要約したものを箇条書きで出力してください。\n"
                "```"
            ),
        )
        logger.info("Setup PDF sent to %s", channel_id)
    except SlackApiError as e:
        logger.error("Slack API error while uploading guide PDF: %s", e)
