"""
app.py - FastAPI + Slack Bolt（lifespan API / form-payload 対応）
────────────────────────────────────────
起動（開発）:
    uvicorn app:api --host 0.0.0.0 --port 55568 --reload
"""

import json
import logging
from contextlib import asynccontextmanager
from importlib import import_module
from typing import Final
from urllib.parse import parse_qs

import bot.actions as bot_actions  # ★ 追加
from cosense_rag.worker import launch_worker
from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from pydantic_settings import BaseSettings
from slack_bolt.adapter.fastapi.async_handler import AsyncSlackRequestHandler
from slack_sdk.web.async_client import AsyncWebClient

# ─── 0. グローバル ─────────────────────────────────────────────
BOT_USER_ID: str | None = None


# ─── 1. 環境変数読み込み (.env) ───────────────────────────────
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

# ─── 2. Bolt アプリ & DB ─────────────────────────────────────
from bot import app as slack_app  # noqa: E402
from bot import db as bot_db

# 副作用 import でリスナー登録
for module in ("bot.home", "bot.middleware", "bot.actions"):
    import_module(module)


# ─── 3. lifespan（startup / shutdown）────────────────────────
@asynccontextmanager
async def lifespan(_: FastAPI):
    global BOT_USER_ID

    await bot_db.keystore.init()
    client = AsyncWebClient(token=settings.SLACK_BOT_TOKEN)
    BOT_USER_ID = (await client.auth_test())["user_id"]
    logging.info("✅ BOT_USER_ID = %s", BOT_USER_ID)

    # --- RAG ワーカーをここで起動 -------------------------
    if bot_actions.rag_process is None:  # 二重起動防止
        RAG_CFG = {
            "jsonl_path": settings.SOURCE_JSONL_PATH,
            "db_dir": settings.DB_PATH,
            "model_name": "o4-mini",
            "api_keys": None,  # 環境変数から取得するので None
        }
        bot_actions.rag_process, bot_actions.rag_q_in, bot_actions.rag_q_out = (
            launch_worker(RAG_CFG)
        )
    # ------------------------------------------------------

    yield

    # shutdown 時に安全に停止（任意）
    if bot_actions.rag_process is not None:
        bot_actions.rag_q_in.put(None)
        bot_actions.rag_process.join()


# ─── 4. FastAPI ルーター（Slack エンドポイント）──────────────
api = FastAPI(title="Slack-OpenAI Bridge", lifespan=lifespan)
handler = AsyncSlackRequestHandler(slack_app)


@api.post("/slack/events")
async def slack_events(request: Request):
    """
    Slack からのリクエストを Bolt に委譲。
    JSON と x-www-form-urlencoded の両方をサポート。
    """
    ct = request.headers.get("content-type", "")
    if ct.startswith("application/json"):
        body = await request.json()
    else:  # application/x-www-form-urlencoded → payload=JSON
        raw = await request.body()
        payload = parse_qs(raw.decode()).get("payload", ["{}"])[0]
        body = json.loads(payload)

    # URL Verification はここで早期返却
    if body.get("type") == "url_verification":
        return PlainTextResponse(body["challenge"])

    # Bolt へ渡す
    return await handler.handle(request)


@api.get("/slack/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


# ─── 5. ローカル開発用起動 ───────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    uvicorn.run("app:api", host="0.0.0.0", port=settings.PORT)
