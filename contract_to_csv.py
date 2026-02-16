#!/usr/bin/env python3
import argparse
import base64
import csv
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pypdfium2 as pdfium
import requests
from pypdf import PdfReader


DEFAULT_OCR_PROMPT = (
    "You are an OCR engine for contracts. Extract ALL readable text from this page exactly as it appears, "
    "including headers, tables, footers, article numbers, dates, prices, and signatures. "
    "Return plain text in Japanese when Japanese text exists. Preserve line breaks."
)


@dataclass
class FieldSpec:
    name: str
    description: str


@dataclass
class StateEntry:
    size: int
    mtime: float
    status: str
    updated_at: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NAS上の契約関連PDFを週次で走査し、OCR+抽出してCSV/Parquetへ集約")
    p.add_argument("--input-root", required=True, help="PDFを探索する親フォルダ")
    p.add_argument("--output", required=True, help="集約出力先 (.csv or .parquet)")
    p.add_argument("--schema", required=True, help="抽出項目JSONファイル")
    p.add_argument("--state-file", default="processed_state.json", help="処理済み管理JSON")
    p.add_argument("--keywords", default="申込書,形状指示書", help="対象判定キーワード(カンマ区切り)")
    p.add_argument("--probe-pages", type=int, default=5, help="キーワード判定時に読むページ数")
    p.add_argument("--dpi", type=int, default=220, help="PDFレンダリング解像度")
    p.add_argument("--ocr-model", default="glm-4v-flash", help="GLM OCR用モデル名")
    p.add_argument("--ocr-api-url", default="https://open.bigmodel.cn/api/paas/v4/chat/completions")
    p.add_argument("--ocr-api-key", default=os.getenv("GLM_API_KEY"), help="GLM API key (or GLM_API_KEY)")
    p.add_argument("--extractor", choices=["ollama", "glm"], default="ollama")
    p.add_argument("--extract-model", default="qwen2.5:7b-instruct-q4_K_M", help="抽出モデル")
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434", help="Ollama URL")
    p.add_argument("--chunk-size", type=int, default=12000, help="OCRテキスト分割サイズ")
    p.add_argument("--save-ocr-dir", default="", help="ページOCRテキスト保存先")
    return p.parse_args()


def load_schema(schema_path: str) -> List[FieldSpec]:
    data = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("schemaは配列JSONである必要があります")
    out = []
    for i, item in enumerate(data):
        if not isinstance(item, dict) or "name" not in item:
            raise ValueError(f"schema[{i}] が不正です")
        out.append(FieldSpec(name=item["name"], description=item.get("description", "")))
    return out


def load_state(path: Path) -> Dict[str, StateEntry]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for k, v in data.items():
        out[k] = StateEntry(size=v["size"], mtime=v["mtime"], status=v["status"], updated_at=v["updated_at"])
    return out


def save_state(path: Path, state: Dict[str, StateEntry]) -> None:
    serial = {
        k: {"size": v.size, "mtime": v.mtime, "status": v.status, "updated_at": v.updated_at}
        for k, v in state.items()
    }
    path.write_text(json.dumps(serial, ensure_ascii=False, indent=2), encoding="utf-8")


def list_all_pdfs(root: Path) -> List[Path]:
    out = []
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if name.lower().endswith(".pdf"):
                out.append(Path(dirpath) / name)
    out.sort()
    return out


def signature(path: Path) -> Tuple[int, float]:
    st = path.stat()
    return st.st_size, st.st_mtime


def needs_processing(path: Path, root: Path, state: Dict[str, StateEntry]) -> bool:
    rel = str(path.relative_to(root))
    sig_size, sig_mtime = signature(path)
    prev = state.get(rel)
    if not prev:
        return True
    return not (prev.size == sig_size and prev.mtime == sig_mtime)


def encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def glm_ocr_page(image_path: Path, api_url: str, api_key: str, model: str) -> str:
    if not api_key:
        raise RuntimeError("GLM API keyがありません。--ocr-api-key または GLM_API_KEY を設定してください。")
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": DEFAULT_OCR_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encode_image(image_path)}"}},
                ],
            }
        ],
        "temperature": 0,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    r = requests.post(api_url, headers=headers, json=payload, timeout=240)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def render_pdf_pages(pdf_path: str, dpi: int, temp_dir: Path, page_limit: Optional[int] = None) -> List[Path]:
    pdf = pdfium.PdfDocument(pdf_path)
    scale = dpi / 72
    image_paths: List[Path] = []
    max_pages = min(len(pdf), page_limit) if page_limit else len(pdf)
    for i in range(max_pages):
        page = pdf[i]
        pil_image = page.render(scale=scale).to_pil()
        out = temp_dir / f"page_{i+1:03d}.png"
        pil_image.save(out)
        image_paths.append(out)
    return image_paths


def text_probe_with_pypdf(pdf_path: Path, max_pages: int) -> str:
    try:
        reader = PdfReader(str(pdf_path))
        texts = []
        for i, page in enumerate(reader.pages):
            if i >= max_pages:
                break
            texts.append(page.extract_text() or "")
        return "\n".join(texts)
    except Exception:
        return ""


def contains_keywords(text: str, keywords: List[str]) -> bool:
    t = text.lower()
    return any(k.lower() in t for k in keywords)


def is_target_pdf(pdf_path: Path, keywords: List[str], args: argparse.Namespace) -> bool:
    quick_text = text_probe_with_pypdf(pdf_path, args.probe_pages)
    if contains_keywords(quick_text, keywords):
        return True

    # テキスト抽出不能スキャンPDF対策: 先頭数ページだけOCRして判定
    with tempfile.TemporaryDirectory(prefix="probe_ocr_") as td:
        images = render_pdf_pages(str(pdf_path), args.dpi, Path(td), page_limit=args.probe_pages)
        for image in images:
            txt = glm_ocr_page(image, args.ocr_api_url, args.ocr_api_key, args.ocr_model)
            if contains_keywords(txt, keywords):
                return True
    return False


def split_chunks(page_texts: List[str], max_chars: int) -> List[str]:
    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for i, t in enumerate(page_texts, start=1):
        block = f"\n\n--- PAGE {i} ---\n{t}"
        if cur_len + len(block) > max_chars and cur:
            chunks.append("".join(cur))
            cur = [block]
            cur_len = len(block)
        else:
            cur.append(block)
            cur_len += len(block)
    if cur:
        chunks.append("".join(cur))
    return chunks


def make_extraction_prompt(fields: List[FieldSpec], chunk_text: str) -> str:
    fields_desc = "\n".join([f"- {f.name}: {f.description}" for f in fields])
    return (
        "以下は契約関連文書のOCRテキストです。対象レコードを抽出してJSON配列で返してください。\n"
        "ルール:\n"
        "1) JSON配列のみ返す。\n"
        "2) 各オブジェクトは指定された全フィールドを必ず持つ。\n"
        "3) 不明な値は空文字にする。\n"
        "4) OCRにない内容は推測しない。\n"
        "5) 対象情報が無い場合は空配列 [] を返す。\n\n"
        f"フィールド:\n{fields_desc}\n\n"
        f"OCRテキスト:\n{chunk_text}"
    )


def parse_json_array(text: str) -> List[Dict[str, Any]]:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\[.*\])\s*```", text, flags=re.S)
    if fenced:
        text = fenced.group(1)
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("JSON配列が見つかりません")
    return json.loads(text[start : end + 1])


def extract_with_ollama(ollama_url: str, model: str, prompt: str) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0},
        "format": "json",
    }
    r = requests.post(f"{ollama_url}/api/chat", json=payload, timeout=300)
    r.raise_for_status()
    return r.json()["message"]["content"]


def extract_with_glm(api_url: str, api_key: str, model: str, prompt: str) -> str:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0}
    r = requests.post(api_url, headers=headers, json=payload, timeout=300)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def normalize_rows(rows: List[Dict[str, Any]], fields: List[FieldSpec], source_pdf: str) -> List[Dict[str, str]]:
    names = [f.name for f in fields]
    now = datetime.now(timezone.utc).isoformat()
    out = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        row = {k: str(r.get(k, "") or "") for k in names}
        row["source_pdf"] = source_pdf
        row["processed_at"] = now
        out.append(row)
    return out


def dedupe_rows(rows: List[Dict[str, str]], fields: List[FieldSpec]) -> List[Dict[str, str]]:
    key_fields = [f.name for f in fields]
    seen = set()
    out = []
    for r in rows:
        key = tuple(r.get(k, "").strip() for k in key_fields) + (r.get("source_pdf", ""),)
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def append_rows(output_path: Path, rows: List[Dict[str, str]], fields: List[FieldSpec]) -> None:
    if not rows:
        return
    names = [f.name for f in fields] + ["source_pdf", "processed_at"]

    if output_path.suffix.lower() == ".csv":
        write_header = not output_path.exists()
        with open(output_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=names)
            if write_header:
                w.writeheader()
            for row in rows:
                w.writerow({k: row.get(k, "") for k in names})
        return

    if output_path.suffix.lower() == ".parquet":
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except Exception as e:
            raise RuntimeError("parquet出力には pyarrow が必要です") from e

        new_table = pa.Table.from_pylist([{k: r.get(k, "") for k in names} for r in rows], schema=None)
        if output_path.exists():
            old = pq.read_table(output_path)
            merged = pa.concat_tables([old, new_table], promote_options="default")
            pq.write_table(merged, output_path)
        else:
            pq.write_table(new_table, output_path)
        return

    raise ValueError("--output は .csv または .parquet を指定してください")


def process_target_pdf(pdf_path: Path, root: Path, fields: List[FieldSpec], args: argparse.Namespace) -> List[Dict[str, str]]:
    rel = str(pdf_path.relative_to(root))
    with tempfile.TemporaryDirectory(prefix="contract_ocr_") as td:
        temp_dir = Path(td)
        images = render_pdf_pages(str(pdf_path), args.dpi, temp_dir)
        page_texts = []
        for idx, image in enumerate(images, start=1):
            txt = glm_ocr_page(image, args.ocr_api_url, args.ocr_api_key, args.ocr_model)
            page_texts.append(txt)
            print(f"[OCR] {rel} page {idx}/{len(images)}", file=sys.stderr)
            if args.save_ocr_dir:
                out_dir = Path(args.save_ocr_dir) / rel.replace("/", "__")
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / f"page_{idx:03d}.txt").write_text(txt, encoding="utf-8")

    chunks = split_chunks(page_texts, args.chunk_size)
    rows: List[Dict[str, str]] = []
    for i, chunk in enumerate(chunks, start=1):
        prompt = make_extraction_prompt(fields, chunk)
        if args.extractor == "ollama":
            raw = extract_with_ollama(args.ollama_url, args.extract_model, prompt)
        else:
            raw = extract_with_glm(args.ocr_api_url, args.ocr_api_key, args.extract_model, prompt)
        rows.extend(normalize_rows(parse_json_array(raw), fields, rel))
        print(f"[EXTRACT] {rel} chunk {i}/{len(chunks)}", file=sys.stderr)

    return dedupe_rows(rows, fields)


def main() -> int:
    args = parse_args()
    root = Path(args.input_root)
    output_path = Path(args.output)
    state_path = Path(args.state_file)
    keywords = [k.strip() for k in args.keywords.split(",") if k.strip()]
    fields = load_schema(args.schema)

    if not root.exists():
        raise FileNotFoundError(f"input root not found: {root}")

    state = load_state(state_path)
    pdfs = list_all_pdfs(root)
    pending = [p for p in pdfs if needs_processing(p, root, state)]
    print(f"[SCAN] total={len(pdfs)} pending={len(pending)}", file=sys.stderr)

    append_rows_buffer: List[Dict[str, str]] = []
    now = datetime.now(timezone.utc).isoformat()

    for p in pending:
        rel = str(p.relative_to(root))
        size, mtime = signature(p)
        try:
            target = is_target_pdf(p, keywords, args)
            if not target:
                state[rel] = StateEntry(size=size, mtime=mtime, status="non_target", updated_at=now)
                print(f"[SKIP] non-target: {rel}", file=sys.stderr)
                continue

            rows = process_target_pdf(p, root, fields, args)
            append_rows_buffer.extend(rows)
            state[rel] = StateEntry(size=size, mtime=mtime, status="processed", updated_at=now)
            print(f"[DONE] {rel} rows={len(rows)}", file=sys.stderr)
        except Exception as e:
            state[rel] = StateEntry(size=size, mtime=mtime, status=f"error:{type(e).__name__}", updated_at=now)
            print(f"[ERROR] {rel}: {e}", file=sys.stderr)

    append_rows(output_path, append_rows_buffer, fields)
    save_state(state_path, state)
    print(f"saved: {output_path} appended_rows={len(append_rows_buffer)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
