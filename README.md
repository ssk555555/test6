# NAS上のPDF一括処理: 契約情報をCSV/Parquetへ集約（GLM OCR + Ollama/GLM）

要件対応:
- 親フォルダ配下の**全PDFを再帰探索**
- PDF内に `申込書` / `形状指示書` 等のキーワードがあるものだけ対象化
- 新規追加PDFのみ週次で処理（処理済みはスキップ）
- 出力は **1ファイル**（CSVまたはParquet）へ追記

## セットアップ

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 抽出項目の定義

```bash
cp schema.example.json schema.json
```

## 実行例（OCR=GLM, 抽出=Ollama）

```bash
export GLM_API_KEY=your_glm_key
python contract_to_csv.py \
  --input-root /mnt/nas/contracts \
  --schema ./schema.json \
  --output ./contracts_all.csv \
  --state-file ./processed_state.json \
  --keywords "申込書,形状指示書" \
  --extractor ollama \
  --extract-model qwen2.5:7b-instruct-q4_K_M
```

`--output` を `contracts_all.parquet` にするとParquet出力になります。

## 週1回の定期実行（cron例）

```cron
0 2 * * 1 cd /path/to/this/repo && /path/to/.venv/bin/python contract_to_csv.py \
  --input-root /mnt/nas/contracts \
  --schema /path/to/schema.json \
  --output /path/to/contracts_all.csv \
  --state-file /path/to/processed_state.json \
  --keywords "申込書,形状指示書" \
  --extractor ollama \
  --extract-model qwen2.5:7b-instruct-q4_K_M >> /var/log/contract_extract.log 2>&1
```

## 処理の流れ

1. `input-root` 配下を再帰走査してPDF一覧化
2. `state-file` で前回処理済み（サイズ/mtime一致）をスキップ
3. 未処理PDFはまずテキスト抽出でキーワード判定
4. テキスト抽出が弱いスキャンPDFは先頭 `--probe-pages` ページだけOCRして再判定
5. 対象PDFのみ全ページOCRし、チャンク分割してLLM抽出
6. 抽出結果を1ファイルに追記（`source_pdf`, `processed_at` 付き）

## VRAM 8GB向けの推奨

- 抽出モデルは量子化7B (`qwen2.5:7b-instruct-q4_K_M`) を推奨
- 長文は `--chunk-size` で分割（既定12000文字）

## 注意

- 法務用途の最終判断は必ず人手レビューしてください。
- OCR精度はPDF品質に依存します。必要なら `--dpi` を上げてください。
