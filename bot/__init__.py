"""
Slack AsyncApp を生成して他モジュールに公開するだけのファイル。
環境変数:
    SLACK_BOT_TOKEN
    SLACK_SIGNING_SECRET
"""

import os

from slack_bolt.async_app import AsyncApp

app = AsyncApp(
    token=os.environ["SLACK_BOT_TOKEN"],
    signing_secret=os.environ["SLACK_SIGNING_SECRET"],
)
