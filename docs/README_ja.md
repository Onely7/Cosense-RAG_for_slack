<div align="center">

# Cosense-RAG
**RAG App for Your Cosense Project through Slack**

[English](../README.md) | 日本語
</div>

<div align="center">
<img src="../images/cosense_rag.png" alt="cosense-rag" width=200px>
</div>

<div align="left">
このアプリを使用することで、Cosense のプロジェクト内に含まれるすべての文書から、表層的かつ意味的類似度に基いて、ユーザーのクエリに関連する文書を抽出することができます。

## 環境構築

```bash
$ git clone https://github.com/Onely7/Cosense-RAG_for_slack.git
$ cd Cosense-RAG_for_slack
```

### 環境変数の指定

プロジェクトディレクトリ配下に `.env` ファイルを作成して、以下のフィールドを埋めてください。

```.env
export SLACK_SIGNING_SECRET="<cf*****>"
export SLACK_BOT_TOKEN="<xo*****>"
export PORT="<8888>"
export NGROK_AUTHTOKEN="<2z*****>"
export SOURCE_JSONL_PATH="<./source_data/fetched_original_pages_content.jsonl>"
export DB_PATH="<./vector_db>"
export SAVE_PATH="<./results>"
```

次に、download_source_data 配下にも `download_source_data/.env` ファイルを作成して、Cosense (Scrapbox) の SID を指定してください。

```download_source_data/.env
export COSENSE_PROJECT_NAME="<my-project>"
export COSENSE_SID="<s%*****>"
export METADATA_FILE_PATH="<./source_data/fetched_original_pages_metadata.jsonl>"
export SOURCE_JSONL_PATH="<./source_data/fetched_original_pages_content.jsonl>"
```

### Python 仮想環境作成

プロジェクトルートディレクトリに移動して、以下を実行してください。

```bash
$ cd Cosense-RAG_for_slack
$ uv python install 3.10.18
$ uv python pin 3.10.18
$ uv sync
```

## データの準備

`download_source_data/fetch_metadata_and_content.sh` ファイルを適宜、適切な値に書き換えて実行してください。<br>
これにより、Cosense (Scrapbox) のプロジェクトに含まれる全ての文書を抽出し、`SOURCE_JSONL_PATH` 環境変数に指定したファイルパスに JSONL 形式で保存されます。

```bash
$ cd Cosense-RAG_for_slack/download_source_data
$ /bin/bash `download_source_data/fetch_metadata_and_content.sh
```

## RAG の実行待ちの状態にする

Slack 側のアプリの設定を適切に行ってください。<br>
また、ngrok を使用することで、ローカルのポートを public URL と紐づけ、ローカルで動作している本アプリを外部からアクセスできるようにします。<br>
以下に示すように、ターミナルを 2 つ展開し、同時に実行した状態にしておいてください。

### ターミナル 1

```bash
# RAG のクエリ投入待ちの状態にする
$ /bin/bash app.sh
```

### ターミナル 2

```bash
# ngrok により、ローカルポートを public URL と紐づける
$ /bin/bash run_ngrok.sh
```

## Slack から、クエリを投げる

まず、Slack のユーザーインターフェース画面から、`./description.pdf` の説明に従って、初期設定を完了してください。<br>
次に、以下のように、 `@Cosense-RAG` へのメンション付きでクエリを送信することで、クエリが RAG アプリに投入され、クエリに関連した文書がまとまった形式で返されます。

```
@Cosense-RAG
BERTのマスク率に関して言及している文書があれば、そのタイトルとともに何が説明されていたのか一言で要約したものを箇条書きで出力してください。
```

## Citation

```bibtex
@software{
  author = {Daiki Shiono},
  month = {Aug},
  title = {{Cosense-RAG}},
  url = {https://github.com/Onely7/Cosense-RAG_for_slack},
  version = {0.1.0},
  year = {2025}
}
```
