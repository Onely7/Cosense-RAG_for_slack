import json
import re
from pathlib import Path
from typing import Any


# DATA LOADING
def load_json(filename: str) -> list[Any]:
    """
    Load data from a JSON file.

    Args:
        filename (str): Path to the JSON file.

    Returns:
        List[Any]: Loaded JSON data.

    Example usage:
    >>> data = load_json("data.json")
    """
    with open(filename, encoding="utf-8") as f:
        return json.load(f)


def save_jsonl(data_list: list[dict[str, Any]], filename: str) -> None:
    """
    Save data in JSONL (JSON Lines) format.

    Args:
        filename (str): Path to the output file.
        data_list (List[Dict[str, Any]]): List of data (dict) to be saved.

    Example usage:
    >>> save_jsonl("output.jsonl", [{"name": "example"}])
    """
    filename = str(filename)
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    with open(filename, "w", encoding="utf-8") as fo:
        for r in data_list:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")


def save_txt(doc: str, filename: str = "output.md"):
    filename = str(filename)
    with open(filename, "w", encoding="utf-8") as f:
        f.write(doc)


def extract_json_string(http_response: str) -> str:
    """
    HTTP レスポンス文字列 http_response から JSON 部分の文字列を返す。
    ヘッダー部とボディ部が空行（\n\n）で区切られていればその後ろを、
    そうでなければ正規表現で {…} を探して抜き出す。
    見つからなければ空文字を返す。
    """
    # 方法1: 空行でスプリット
    parts = http_response.split("\n\n", 1)
    if len(parts) == 2:
        return parts[1].strip()

    # フォールバック: {…} を正規表現で抜き出す
    m = re.search(r"(\{.*\})", http_response, re.DOTALL)
    return m.group(1) if m else ""


def extract_json(http_response: str) -> dict:
    """
    extract_json_string で抜き出した文字列を json.loads にかけて dict に変換する。
    パースに失敗した場合は空 dict を返す。
    """
    json_str = extract_json_string(http_response)
    if not json_str:
        return {}
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        return {}
