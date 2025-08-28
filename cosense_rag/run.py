#!/usr/bin/env python3
"""RAG パイプライン（改良版・バッチサイズ上限対応）

- ベクトル DB (Chroma) への差分インジェスト（SQLite のプレースホルダ上限に合わせて自動バッチ分割）
- 疎 × 密ハイブリッド検索（BM25 + Embeddings）
- RRF でスコア融合し、Cross‑Encoder で再ランク

実行例:

```bash
python run.py \
    --jsonl data/fetched_original_pages_content.jsonl \
    --db  /work00/cosense_rag/vector_db \
    --query "BERTのマスク率に関して言及している文書があれば、そのタイトルとともに何が説明されていたのか一言で要約したものを箇条書きで出力してください。"
```
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import re
import urllib.parse
from itertools import islice
from math import ceil
from typing import Any, List, Final
from pydantic_settings import BaseSettings

from langchain.chains import RetrievalQAWithSourcesChain
from langchain.docstore.document import Document
from langchain.retrievers import (
    ContextualCompressionRetriever,
    EnsembleRetriever,
)
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain.schema import BaseRetriever
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import (
    AIMessagePromptTemplate,
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from tqdm import tqdm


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

# tokenizers の fork 警告対策
os.environ["TOKENIZERS_PARALLELISM"] = "false"

query_example = "視覚言語モデルの画像エンコーダーの問題点に関して言及している文書があれば、そのタイトルとともに何が説明されていたのか一言で要約したものを箇条書きで出力してください。"
before_rewrite = """
=== ANSWER ===
以下、視覚言語モデルの「画像エンコーダーの問題点」に言及している文書と一言要約です。

- ViLBERT: Pretraining Task-Agnostic Visiolinguistic Representations for Vision-and-Language Tasks (NeurIPS 2019)  
  画像トークンの離散化による詳細情報損失・画像と言語の異レベル一括処理・BERT重みの破壊リスクを指摘。

- Oscar: Object-Semantics Aligned Pre-training for Vision-Language Tasks (ECCV 2020)  
  画像特徴とテキスト特徴を単純にconcatするだけでモーダル間アライメントが困難／画像領域が過剰サンプリングされがち。

- MAVIS: Mathematical Visual Instruction Tuning（青木メモ）  
  視覚エンコーダーとLLM間で図と言語が不一致となり、基本的な数学要素の認識・関係説明が不能。

- Large Vision-Language Model LVLMまとめ (吉田・古橋・三浦・塩野, 2025)  
  画像エンコードとキャプション埋め込みが一対一対応せず、情報量の差で学習整合性が難しいと指摘。

=== SOURCES ===
- <https://scrapbox.io/tohoku-nlp/MAVIS%3A_Mathematical_Visual_Instruction_Tuning_%E3%83%A1%E3%83%A2_%E9%9D%92%E6%9C%A8|MAVIS: Mathematical Visual Instruction Tuning メモ 青木>
- <https://scrapbox.io/tohoku-nlp/%E3%83%9F%E3%83%BC%E3%83%86%E3%82%A3%E3%83%B3%E3%82%B0_%E5%90%89%E7%94%B0_2024%2F04%2F17|ミ
  ティング 吉田 2024/04/17>
- <https://scrapbox.io/tohoku-nlp/%E3%83%9F%E3%83%BC%E3%83%86%E3%82%A3%E3%83%B3%E3%82%B0_%E5%90%89%E7%94%B0_2024%2F07%2F05|ミ
  ティング 吉田 2024/07/05>
- <https://scrapbox.io/tohoku-nlp/Lu_et_al._ViLBERT%3A_Pretraining_Task-Agnostic_Visiolinguistic_Representations_for_Vision-and-Language_Tasks._NeurIPS2019|Lu et al. ViLBERT: Pretraining Task-Agnostic Visiolinguistic Representations for Vision-and-Language Tasks. NeurIPS2019>
- <https://scrapbox.io/tohoku-nlp/Li%2B_%2720_Oscar%3A_Object-Semantics_Aligned_Pre-training_for_Vision-Language_Tasks_(ECCV2020)|Li+ '20 Oscar: Object-Semantics Aligned Pre-training for Vision-Language Tasks (ECCV2020)>
- <https://scrapbox.io/tohoku-nlp/2024%2F6%2F20%E3%80%9C%E3%80%80%E5%B2%A9%E5%B7%9D%E3%80%80%E6%B0%97%E3%81%AB%E3%81%AA%E3%82%8B%E8%AB%96%E6%96%87|2024/6/20〜　岩川　気になる論文>
- <https://scrapbox.io/tohoku-nlp/20250414_%E5%90%89%E7%94%B0%E3%83%BB%E5%8F%A4%E6%A9%8B%E3%83%BB%E4%B8%89%E6%B5%A6%E3%83%BB%E5%A1%A9%E9%87%8E|20250414 吉田・古橋・三浦・塩野>
- <https://scrapbox.io/tohoku-nlp/ARC_2024%2F04%2F24|ARC 2024/04/24>
- <https://scrapbox.io/tohoku-nlp/2024-05-14_%E9%BD%8B%E8%97%A4%3A_Generate_visually_rich_documents_through_code_generation|2024-05-14 齋藤: Generate visually rich documents through code generation>
- <https://scrapbox.io/tohoku-nlp/2019-07-04_%E5%8C%97%E5%B1%B1%3A_Towards_Building_Interpretable_and_Controllable_Image_Captioning_System|2019-07-04 北山: Towards Building Interpretable and Controllable Image Captioning System>
""".strip()

after_rewrite = """
以下、視覚言語モデルの「画像エンコーダーの問題点」に言及している文書と一言要約です。

> <https://scrapbox.io/tohoku-nlp/Lu_et_al._ViLBERT%3A_Pretraining_Task-Agnostic_Visiolinguistic_Representations_for_Vision-and-Language_Tasks._NeurIPS2019|Lu et al. ViLBERT: Pretraining Task-Agnostic Visiolinguistic Representations for Vision-and-Language Tasks. NeurIPS2019>
・画像トークンの離散化による詳細情報損失・画像と言語の異レベル一括処理・BERT重みの破壊リスクを指摘。

> <https://scrapbox.io/tohoku-nlp/Li%2B_%2720_Oscar%3A_Object-Semantics_Aligned_Pre-training_for_Vision-Language_Tasks_(ECCV2020)|Li+ '20 Oscar: Object-Semantics Aligned Pre-training for Vision-Language Tasks (ECCV2020)>
・画像特徴とテキスト特徴を単純にconcatするだけでモーダル間アライメントが困難／画像領域が過剰サンプリングされがち。

> <https://scrapbox.io/tohoku-nlp/MAVIS%3A_Mathematical_Visual_Instruction_Tuning_%E3%83%A1%E3%83%A2_%E9%9D%92%E6%9C%A8|MAVIS: Mathematical Visual Instruction Tuning メモ 青木>
・視覚エンコーダーとLLM間で図と言語が不一致となり、基本的な数学要素の認識・関係説明が不能。

> <https://scrapbox.io/tohoku-nlp/20250414_%E5%90%89%E7%94%B0%E3%83%BB%E5%8F%A4%E6%A9%8B%E3%83%BB%E4%B8%89%E6%B5%A6%E3%83%BB%E5%A1%A9%E9%87%8E|20250414 吉田・古橋・三浦・塩野>
・画像エンコードとキャプション埋め込みが一対一対応せず、情報量の差で学習整合性が難しいと指摘。
""".strip()


###############################################################################
# ユーティリティ ##############################################################
###############################################################################
def load_jsonl(filename: str) -> list[dict[str, Any]]:
    """Load data from a JSONL (JSON Lines) file."""
    with open(filename, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save_jsonl(filename: str, data_list: list[dict[str, Any]]) -> None:
    """
    Save data in JSONL (JSON Lines) format.

    Args:
        filename (str): Path to the output file.
        data_list (List[Dict[str, Any]]): List of data (dict) to be saved.

    Example usage:
    >>> save_jsonl("output.jsonl", [{"name": "example"}])
    """
    pathlib.Path(filename).parent.mkdir(parents=True, exist_ok=True)
    with open(filename, "w", encoding="utf-8") as fo:
        for r in data_list:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_examples_jsonl(path: str | None) -> list[dict[str, str]]:
    """few-shot 例を JSONL で読み込む: {"user": "...", "assistant": "..."}"""
    if not path:
        return []
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if "user" in obj and "assistant" in obj:
                examples.append(obj)
    return examples


###############################################################################
# 0. JSON → LangChain Document ################################################
###############################################################################
def load_pages(jsonl_path: str) -> List[Document]:
    """Convert JSONL page list to LangChain Documents (page単位)."""
    data_list = load_jsonl(jsonl_path)
    docs: List[Document] = []
    for page in data_list:
        text = "タイトル: " + page["text"]  # 1 ページ全体を 1 ドキュメントに
        meta = {
            "doc_id": page["id"],
            "title": page["title"],
            "updated": page["updated"],
            "url": page.get("image"),
            "source": page["title"],
        }
        docs.append(Document(page_content=text, metadata=meta))
    return docs


def encode_scrapbox_title(title: str) -> str:
    """
    Scrapbox 仕様のタイトル -> URL 変換
        - 半角スペースを "_" に
        - "/" は %2F に
        - "(" , ")" , "_" はエンコードしない
    """

    title = title.replace(" ", "_")
    return urllib.parse.quote(title, safe="()*_")


def get_titles_and_source_urls(source_docs: Document) -> list[str]:
    titles = []
    source_urls = []
    for d in source_docs:
        title = d.metadata.get("title", "")
        if title:
            path = encode_scrapbox_title(title)
            source_url = f"https://scrapbox.io/tohoku-nlp/{path}"
            titles.append(title)
            source_urls.append(source_url)
    return titles, source_urls


###############################################################################
# 1. チャンク分割 + 一意 ID 付与 #############################################
###############################################################################
def create_chunks(pages: List[Document]) -> List[Document]:
    """ページをチャンクに分割 (256 文字 + 100 文字オーバーラップ)。
    各チャンクに page_id_チャンク番号 のユニーク ID を付与する。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=256,
        chunk_overlap=100,
        separators=["\n\n", "\n", "。", "、", ""],
        keep_separator="end",
    )
    chunks: List[Document] = []
    for page in pages:
        splits = splitter.split_documents([page])
        for idx, chunk in enumerate(splits):
            # メタデータを安全にコピーしてから上書き
            chunk.metadata = dict(chunk.metadata)
            chunk.metadata["doc_id"] = f"{page.metadata['doc_id']}_{idx}"
            chunks.append(chunk)
    return chunks


###############################################################################
# 2. 差分インジェスト (Chroma) ################################################
###############################################################################
def sync_vectorstore(
    chunks: List[Document],
    persist_dir: str,
    batch_size: int = 8192,
    show_pbar: bool = True,
) -> Chroma:
    """更新日を比較して差分だけ upsert。巨大リストはバッチ分割。"""
    embedding_model = HuggingFaceEmbeddings(
        model_name="cl-nagoya/ruri-v3-310m",
        model_kwargs={"device": "cuda"},
        encode_kwargs={"prompt": "検索文書: ", "batch_size": 8192},
        query_encode_kwargs={"prompt": "検索クエリ: "},
        multi_process=True,  # Mac だと semaphore leak 警告が出るので off
        show_progress=False,
    )
    print("Loaded embedding model (cl-nagoya/ruri-v3-310m)")

    vector_store = Chroma(
        collection_name="tohoku-nlp_cosense",
        embedding_function=embedding_model,
        persist_directory=persist_dir,
    )

    # 既存 updated 値を収集
    meta_only = vector_store._collection.get(include=["metadatas"])
    existing = {m["doc_id"]: m["updated"] for m in (meta_only["metadatas"] or [])}

    # 差分抽出
    to_upsert = [
        c for c in chunks if existing.get(c.metadata["doc_id"]) != c.metadata["updated"]
    ]
    print(f"Found {len(to_upsert)} document-chunks to upsert.")

    # 既存分を削除
    ids_to_delete = [
        c.metadata["doc_id"] for c in to_upsert if c.metadata["doc_id"] in existing
    ]
    if ids_to_delete:
        vector_store.delete(ids=ids_to_delete)

    # 追加 & 進捗表示
    if to_upsert:
        total = len(to_upsert)
        n_batches = ceil(total / batch_size)
        pbar = (
            tqdm(total=total, desc="Embedding + upsert", unit="doc")
            if show_pbar
            else None
        )

        for i in range(n_batches):
            batch = to_upsert[i * batch_size : (i + 1) * batch_size]
            vector_store.add_documents(batch, batch_size=batch_size)
            if pbar:
                pbar.update(len(batch))

        if pbar:
            pbar.close()

    return vector_store


###############################################################################
# 2. 差分インジェスト V2 (Chroma)   ---  embed 大バッチ & upsert 5,461 件以下 ---
###############################################################################
UPSERT_LIMIT = 5_461  # SQLite × Chroma のハード上限
EMBED_BATCH = 1_500  # GPU メモリと相談して自由に変更


def sanitize_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Chroma が受け取れるメタデータだけ残す (str/int/float/bool)。
    None → 削除、複合型 → str() に変換。
    """
    cleaned = {}
    for k, v in meta.items():
        if v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            cleaned[k] = v
        else:  # list, dict, set, datetime, etc.
            cleaned[k] = str(v)
    return cleaned


def chunk_iter(iterable, size: int):
    it = iter(iterable)
    while batch := list(islice(it, size)):
        yield batch


def sync_vectorstore_v2(
    chunks: list[Document],
    persist_dir: str,
    show_pbar: bool = True,
) -> Chroma:
    """更新日を比較して差分だけ upsert。
    1) 埋め込みは大バッチで GPU を回す
    2) upsert は 5,461 件以下に小分割する
    """
    # ---------- 1. Embedding model ----------
    embedding_model = HuggingFaceEmbeddings(
        model_name="cl-nagoya/ruri-v3-310m",
        model_kwargs={"device": "cuda"},
        encode_kwargs={
            "prompt": "検索文書: ",
            "batch_size": EMBED_BATCH,
        },
        query_encode_kwargs={"prompt": "検索クエリ: "},
        multi_process=False,
        show_progress=False,
    )
    print("Loaded embedding model (cl-nagoya/ruri-v3-310m)")

    # ---------- 2. Vector store ----------
    vectordb = Chroma(
        collection_name="tohoku-nlp_cosense",
        embedding_function=None,  # ↓手動で埋め込みを渡す
        persist_directory=persist_dir,
    )

    # 既存 updated 値を収集
    meta_only = vectordb._collection.get(include=["metadatas"])
    existing = {m["doc_id"]: m["updated"] for m in (meta_only["metadatas"] or [])}

    # 差分抽出
    to_upsert = [
        c for c in chunks if existing.get(c.metadata["doc_id"]) != c.metadata["updated"]
    ]
    print(f"Found {len(to_upsert)} document-chunks to upsert.")

    # 既存分を削除
    ids_to_delete = [
        c.metadata["doc_id"] for c in to_upsert if c.metadata["doc_id"] in existing
    ]
    if ids_to_delete:
        vectordb.delete(ids=ids_to_delete)

    # 3. 埋め込み計算 (GPU) -----------------------------------------------------
    texts = [d.page_content for d in to_upsert]
    metadatas = [sanitize_metadata(d.metadata) for d in to_upsert]
    ids = [m["doc_id"] for m in metadatas]

    embeds = []
    for batch in tqdm(
        chunk_iter(texts, EMBED_BATCH),
        total=ceil(len(texts) / EMBED_BATCH),
        desc="Embedding on GPU",
        unit="batch",
        disable=not show_pbar,
    ):
        embeds.extend(embedding_model.embed_documents(batch))

    # 4. upsert (≤ 5,461 件) ----------------------------------------------------
    for i in tqdm(
        range(0, len(ids), UPSERT_LIMIT),
        desc="Upsert to Chroma (SQLite)",
        unit="doc",
        disable=not show_pbar,
    ):
        slice_ = slice(i, i + UPSERT_LIMIT)
        vectordb._collection.add(
            ids=ids[slice_],
            documents=texts[slice_],
            embeddings=embeds[slice_],
            metadatas=metadatas[slice_],
        )

    # 再定義
    vectordb = Chroma(
        collection_name="tohoku-nlp_cosense",
        embedding_function=embedding_model,
        persist_directory=persist_dir,
    )

    return vectordb


###############################################################################
# 3. Retriever 構築 ###########################################################
###############################################################################
def create_retriever(
    vectordb: Chroma,
    chunks: List[Document],
    # 埋め込みモデルで取得するドキュメント数
    top_k: int = 50,
    # LLM に渡すドキュメント数
    top_n: int = 10,
) -> BaseRetriever:
    # 密検索: Embedding
    dense_ret = vectordb.as_retriever(search_kwargs={"k": top_k})
    # 疎検索: BM25
    bm25_ret = BM25Retriever.from_documents(chunks, k=top_k)

    # RRF (EnsembleRetriever が内部で reciprocal ranking を使う)
    base_retriever = EnsembleRetriever(
        retrievers=[dense_ret, bm25_ret], weights=[0.6, 0.4]
    )

    # Cross‑Encoder reranker
    ruri_reranker = HuggingFaceCrossEncoder(
        model_name="cl-nagoya/ruri-v3-reranker-310m",
        model_kwargs={"device": "cuda"},
    )
    reranker = CrossEncoderReranker(model=ruri_reranker, top_n=top_n)

    retriever: BaseRetriever = ContextualCompressionRetriever(
        base_retriever=base_retriever,
        base_compressor=reranker,
    )

    return retriever


###############################################################################
# 4. RAG および QA チェーン ###################################################
###############################################################################
def build_qa_chain_with_summary_and_merge(
    retriever: BaseRetriever, llm, examples: list[dict[str, str]] | None = None
) -> RetrievalQAWithSourcesChain:
    if examples:
        ex_prompt = ChatPromptTemplate.from_messages(
            [
                HumanMessagePromptTemplate.from_template("{user}"),
                AIMessagePromptTemplate.from_template("{assistant}"),
            ]
        )
        fewshot = FewShotChatMessagePromptTemplate(
            example_prompt=ex_prompt, examples=examples
        )
        question_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(
                    "あなたは優秀な研究アシスタントです。"
                    "日本語で簡潔に答え、必要なら Markdown で整理してください。"
                ),
                fewshot,
                HumanMessagePromptTemplate.from_template("{context}"),
                HumanMessagePromptTemplate.from_template("{question}"),
            ]
        )
    else:
        question_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(
                    "以下の文脈を参考に質問に答えてください。"
                ),
                HumanMessagePromptTemplate.from_template("{context}"),
                HumanMessagePromptTemplate.from_template("{question}"),
            ]
        )

    combine_prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template(
                "次の文書要約を踏まえて最終回答を作成してください。"
            ),
            HumanMessagePromptTemplate.from_template(
                "要約:\n{summaries}\n\n質問: {question}\n\n回答:"
            ),
        ]
    )

    chain_kwargs = {
        "question_prompt": question_prompt,
        "combine_prompt": combine_prompt,
    }

    return RetrievalQAWithSourcesChain.from_chain_type(
        llm,
        chain_type="map_reduce",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs=chain_kwargs,  # ← 追加
    )


###############################################################################
# 4. RAG  + QA チェーン (要約フェーズなし・stuff 版) ###########################
###############################################################################
def build_qa_chain(
    retriever: BaseRetriever,
    llm,
    examples: list[dict[str, str]] | None = None,
) -> RetrievalQAWithSourcesChain:
    """
    - chain_type='stuff': retriever が返したチャンクをすべて連結し {summaries} に注入
    - few-shot 例があれば Human/AI ペアとして先頭に挿入
    """
    # --------------------------- few-shot ブロック ---------------------------
    if examples:
        example_prompt = ChatPromptTemplate.from_messages(
            [
                HumanMessagePromptTemplate.from_template("{user}"),
                AIMessagePromptTemplate.from_template("{assistant}"),
            ]
        )
        fewshot = FewShotChatMessagePromptTemplate(
            example_prompt=example_prompt,
            examples=examples,
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(
                    "あなたは優秀な研究アシスタントです。"
                    "日本語で簡潔に回答し、必要なら Markdown で整理してください。"
                ),
                fewshot,  # few-shot 例が展開される
                HumanMessagePromptTemplate.from_template("参照文書:\n{summaries}"),
                HumanMessagePromptTemplate.from_template("{question}"),
            ]
        )
    else:
        prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(
                    "以下の参照文書を読み、日本語で質問に答えてください。"
                ),
                HumanMessagePromptTemplate.from_template("参照文書:\n{summaries}"),
                HumanMessagePromptTemplate.from_template("{question}"),
            ]
        )

    # --------------------------- RetrievalQA chain --------------------------
    return RetrievalQAWithSourcesChain.from_chain_type(
        llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},  # prompt キーで正しい
    )


def get_prompt_for_better_output(
    query: str, tmp_ans: str, titles: list[str], source_urls: list[str]
) -> str:
    source_txt = ""
    for title, url in zip(titles, source_urls):
        source_txt += f"- <{url}|{title}>\n"
    prompt = (
        "## 質問\n"
        f"{query}\n"
        "\n"
        "## 修正前\n"
        "=== ANSWER ===\n"
        f"{tmp_ans.strip()}\n"
        "\n"
        "=== SOURCES ===\n"
        f"{source_txt}\n"
        "\n"
        "## 修正後\n"
    )
    return prompt


def rewrite_output_with_llm(original_answer: str, llm) -> str:
    # プロンプトを定義
    prompt = (
        "あなたは優秀なAIアシスタントです。\n"
        "以下に修正例を示すので、それと同様の形式で、与えられた入力を修正してください。\n"
        "ただし、ソースに示された要素の中から最も近いと思われるものをタイトル部分の引用に記載するようにしてください。\n\n"
        "## 質問\n"
        f"{query_example}\n"
        "\n"
        "## 修正前\n"
        f"{before_rewrite}\n"
        "\n"
        "## 修正後\n"
        f"{after_rewrite}\n"
        "\n"
        "--------------------\n"
        f"{original_answer}"
    )
    rewrited_answer = llm.invoke(prompt)
    return rewrited_answer.content.strip()


def convert_titles_angle_brackets(text: str) -> str:
    """
    Slack API 記法が <{url}|{title}> と書くことで、title に url を埋め込めるが、
    title 部分に含まれる '<' / '>' が Slack API で誤って解釈されてしまうため、
    行頭が '> <' で始まり、行末が '>' で終わる
    '> <{url}|{title}>'
    を対象に、title 部分に含まれる '<' / '>' だけを '‹' / '›' に置換する。
    """
    #  ^\s*>\s*       : 行頭の '>'（> の前に空白があっても許容）
    #  <([^|>]+)      :   URL 部分（'|' と '>' は含まれない）
    #  \|(.+)         :   '|' 以降〜行末直前までを title として greedy 取得
    #  >\s*$          :   最後の '>'（リンク終端）＋末尾空白
    pattern = re.compile(r"^(\s*>\s*)<([^|>]+)\|(.+)>(\s*)$", re.MULTILINE)

    def _repl(m: re.Match) -> str:
        prefix, url, title, suffix = m.groups()
        # title 内だけを変換
        title = title.replace("<", "‹").replace(">", "›")
        return f"{prefix}<{url}|{title}>{suffix}"

    return pattern.sub(_repl, text)


def create_chunks_from_source_docs(jsonl_path: str) -> List[Document]:
    # 1. Load & ingest
    pages = load_pages(jsonl_path)  # [:100]  # デバッグ用に最初の100件だけ
    print(f"Loaded {len(pages)} documents from '{jsonl_path}'.")
    chunks = create_chunks(pages)
    print(f"Created {len(chunks)} chunks from documents.")
    """
    # (example): pages[0]
    Document(
        metadata={
            'doc_id': '5bf52fa5b499ef00143e6a22',
            'title': 'README/TOC',
            'updated': 1684812370,
            'url': 'https://gyazo.com/75338c3b7304f944b3eec15cea71b6b1/raw',
            'linked': 0,
            'source': 'README/TOC'
        },
        page_content='README/TOC\n[https://gyazo.com/75338c3b7304f944b3eec15cea71b6b1]\n\n [ryo-t.icon] ↑ pin してるページの内，一番上のページの画像が favicon になる\n\n[*** About/Usage]\n\t[* scrapbox]\n\t\t[はじめに]\n\t\t[/help-jp/記法]\n\t \tlink: `[http://yahoo.com Yahoo!]`\n [* scrapbox/tohoku-nlp]\n \t[論文ページの作り方]\n\n[*** Projects]\n\tworking from home\n\t\t[oVice Feedback] , [oVice Tips]\n\t#SIG_CAUSALITY\n\t#Sig_Arg\n\n[*** Profile]\n [Photos（あえて外部リンクにしています） https://scrapbox.io/tohoku-nlp/研究室メンバー一覧]\n #member my page\n\n[*** Paper]\n\n'
    )

    # チャンク例: chunks[0]
    Document(
        metadata={
            'doc_id': '5bf52fa5b499ef00143e6a22_0',
            'title': 'README/TOC',
            'updated': 1684812370,
            'url': 'https://gyazo.com/75338c3b7304f944b3eec15cea71b6b1/raw',
            'linked': 0,
            'source': 'README/TOC'
        },
        page_content='README/TOC\n[https://gyazo.com/75338c3b7304f944b3eec15cea71b6b1]\n\n [ryo-t.icon] ↑ pin してるページの内，一番上のページの画像が favicon になる\n\n[*** About/Usage]\n\t[* scrapbox]\n\t\t[はじめに]\n\t\t[/help-jp/記法]\n\t \tlink: `[http://yahoo.com Yahoo!]`\n [* scrapbox/tohoku-nlp]\n \t[論文ページの作り方]'
    )
    # チャンク例: chunks[1]
    Document(
        metadata={
            'doc_id': '5bf52fa5b499ef00143e6a22_1',
            'title': 'README/TOC',
            'updated': 1684812370,
            'url': 'https://gyazo.com/75338c3b7304f944b3eec15cea71b6b1/raw',
            'linked': 0,
            'source': 'README/TOC'
        },
        page_content='[*** Projects]\n\tworking from home\n\t\t[oVice Feedback] , [oVice Tips]\n\t#SIG_CAUSALITY\n\t#Sig_Arg\n\n[*** Profile]\n [Photos（あえて外部リンクにしています） https://scrapbox.io/tohoku-nlp/研究室メンバー一覧]\n #member my page\n\n[*** Paper]'
    )
    """
    return chunks


def load_and_sync_vectorstore(chunks: List[Document], db_dir: str) -> Chroma:
    vectordb = sync_vectorstore_v2(chunks, db_dir)
    print(f"Vector store synced to '{db_dir}' with {len(chunks)} chunks.")
    return vectordb


def build_retriever(vectordb: Chroma, chunks: List[Document]) -> BaseRetriever:
    # 2. Build retriever
    retriever = create_retriever(vectordb, chunks)
    print("Retriever built with hybrid search (BM25 + Embeddings).")
    return retriever


def define_llm(llm_model_name: str, api_keys: str):
    llm = ChatOpenAI(model_name=llm_model_name, api_key=api_keys["openai"])
    return llm


def build_qa_chain_with_rewrite(
    retriever: BaseRetriever,
    llm,
    fewshot_jsonl: str = "./configs/few_shot.jsonl",
) -> RetrievalQAWithSourcesChain:
    # load few-shot examples if provided
    few_shot = load_examples_jsonl(fewshot_jsonl)
    qa_chain = build_qa_chain(retriever, llm, few_shot)
    return qa_chain


def save_results(
    query: str,
    result: dict[str, Any],
    titles: list[str],
    source_urls: list[str],
    prompt_for_better_output: str,
    rewrited_answer: str,
    save_dir: str,
):
    def _doc_to_serializable(doc: Document) -> dict:
        return {
            "page_content": doc.page_content,
            "metadata": doc.metadata,
        }

    result["source_documents"] = [
        _doc_to_serializable(d) for d in result["source_documents"]
    ]
    result.update({"query": query})
    result.update({"titles": titles})
    result.update({"source_urls": source_urls})
    result.update({"prompt_for_better_output": prompt_for_better_output})
    result.update({"rewrited_answer": rewrited_answer})
    # save result as jsonl
    now = datetime.datetime.now()
    save_filename = pathlib.Path(save_dir).joinpath(
        f"log_{now.strftime('%Y%m%d_%H%M%S')}.jsonl"
    )
    save_jsonl(save_filename, [result])


###############################################################################
# 5. main #####################################################################
###############################################################################
def generate_llm_response_with_rag(
    query: str,
    jsonl_path: str,
    db_dir: str,
    model_name="o4-mini",
    save_dir=settings.SAVE_PATH,
    api_keys=None,
) -> str:
    # 1. Create chunks
    chunks = create_chunks_from_source_docs(jsonl_path)
    # 2. Load & sync vector store
    vectordb = load_and_sync_vectorstore(chunks, db_dir)
    # 3. Build retriever
    retriever = build_retriever(vectordb, chunks)
    # 4. QA chain
    llm = define_llm(model_name, api_keys["openai"])
    qa_chain = build_qa_chain_with_rewrite(retriever, llm)

    # 5. Create output using RAG
    result = qa_chain.invoke({"question": query}, return_only_outputs=True)
    titles, source_urls = get_titles_and_source_urls(result["source_documents"])
    # 6. Rewrite output
    prompt_for_better_output = get_prompt_for_better_output(
        query, result["answer"], titles, source_urls
    )
    rewrited_answer = rewrite_output_with_llm(prompt_for_better_output, llm)
    rewrited_answer = convert_titles_angle_brackets(rewrited_answer)

    # 7. Save result
    save_results(
        query,
        result,
        titles,
        source_urls,
        prompt_for_better_output,
        rewrited_answer,
        save_dir,
    )

    return rewrited_answer
