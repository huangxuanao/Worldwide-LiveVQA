#!/usr/bin/env python3
"""
Official Evaluation Script for Worldwide-LiveVQA.

Supports:
  - Loading directly from Hugging Face (`reiofa/Worldwide-LiveVQA`, split="test")
    OR from a local JSON file (`--dataset-path`, requires valid images via `--image-root`).
  - Multiple-Choice VQA (`--mode mcq`, default) and Open-Ended QA (`--mode qa`) with an
    independent LLM judge (`--judge-model`, default: `gpt-5`).
  - Any OpenAI-compatible API endpoint (OpenAI, OpenRouter, vLLM, etc.) via env vars.
  - Fault-tolerant execution: per-sample retries, incremental JSONL checkpointing,
    `--resume`, and timestamped non-overwriting output files.
  - `--dry-run` mode to verify the full evaluation & aggregation pipeline offline.
"""

import argparse
import base64
import csv
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

LANGUAGE_INSTRUCTIONS = {
    "english": "Please answer in English.",
    "arabic": "يرجى الإجابة باللغة العربية.",
    "chinese": "请用中文回答。",
    "french": "Veuillez répondre en français.",
    "german": "Bitte antworten Sie auf Deutsch.",
    "indonesian": "Silakan jawab dalam bahasa Indonesia.",
    "japanese": "日本語で回答してください。",
    "portuguese": "Por favor, responda em português.",
    "russian": "Пожалуйста, отвечайте на русском языке.",
    "spanish": "Por favor, responde en español.",
}

DEFAULT_JUDGE_MODEL = "gpt-5"


def encode_pil_or_path(image_obj: Any, image_root: Optional[Path] = None) -> Optional[str]:
    if isinstance(image_obj, str):
        p = Path(image_obj)
        if not p.is_absolute() and image_root is not None:
            p = image_root / p
        if not p.exists():
            return None
        from PIL import Image

        with Image.open(p) as im:
            rgb = im.convert("RGB")
            buf = BytesIO()
            rgb.save(buf, format="JPEG")
            return base64.b64encode(buf.getvalue()).decode("utf-8")
    elif hasattr(image_obj, "convert"):
        rgb = image_obj.convert("RGB")
        buf = BytesIO()
        rgb.save(buf, format="JPEG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    return None


def clean_response(text: str) -> str:
    text = re.sub(r"<(thinking|thought|think)>.*?</\1>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<\|begin_of_box\|>|<\|end_of_box\|>", "", text)
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def _try_parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    cleaned = clean_response(text)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{[^{}]*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def extract_choice_letter(text: str, valid_letters: List[str]) -> Optional[str]:
    """Strictly extract a multiple-choice answer letter without false matches on prose."""
    valid_set = {v.upper() for v in valid_letters}
    cleaned = clean_response(text)

    # 1. Structured JSON output: {"answer": "B"} or {"answer": "B. ..."}
    obj = _try_parse_json_object(cleaned)
    if obj is not None and "answer" in obj and obj["answer"] is not None:
        cand = str(obj["answer"]).strip()
        m_exact = re.match(r"^\(?([A-Za-z])\)?\.?$", cand)
        if m_exact and m_exact.group(1).upper() in valid_set:
            return m_exact.group(1).upper()
        m_prefix = re.match(r"^\(?([A-Za-z])\)?[\.\)\:]\s+", cand)
        if m_prefix and m_prefix.group(1).upper() in valid_set:
            return m_prefix.group(1).upper()

    # 2. Explicit answer phrasing (use the last match so CoT reasoning precedes conclusion)
    explicit_patterns = [
        r"(?:final\s+answer|correct\s+answer|answer|choice|option)\s*(?:is\s*[:=]?|[:=])\s*\**\(?([A-Za-z])\)?\b\**",
        r"(?:最终答案|正确答案|答案|选项|选择)\s*(?:是|为|：|:)\s*\**\(?([A-Za-z])\)?\**",
    ]
    for pat in explicit_patterns:
        matches = list(re.finditer(pat, cleaned, flags=re.IGNORECASE))
        for m in reversed(matches):
            letter = m.group(1).upper()
            if letter in valid_set:
                return letter

    # 3. Standalone letter on entire response or final non-empty line
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines:
        last_line = lines[-1]
        m_line = re.match(r"^\**\(?([A-Za-z])\)?\**\.?$", last_line)
        if m_line and m_line.group(1).upper() in valid_set:
            return m_line.group(1).upper()
        if len(lines) == 1:
            m_lead = re.match(r"^\(?([A-Za-z])\)?[\.\)\:]\s+", last_line)
            if m_lead and m_lead.group(1).upper() in valid_set:
                return m_lead.group(1).upper()

    return None


def extract_qa_answer(text: str) -> Tuple[str, Optional[float]]:
    cleaned = clean_response(text)
    obj = _try_parse_json_object(cleaned)
    if obj is not None and "answer" in obj:
        ans = str(obj["answer"]).strip()
        conf = obj.get("confidence_score")
        try:
            conf = float(conf) if conf is not None else None
        except (TypeError, ValueError):
            conf = None
        return ans, conf
    return cleaned, None


def parse_judge_verdict(text: str) -> Tuple[Optional[bool], str]:
    """
    Strictly parse judge output into (is_correct, grade_label).
    Returns (None, "PARSE_ERROR") when output cannot be unambiguously parsed.
    """
    cleaned = clean_response(text)
    obj = _try_parse_json_object(cleaned)

    if obj is not None:
        if "grade" in obj:
            val = obj["grade"]
            if not isinstance(val, str):
                return None, "PARSE_ERROR"
            g = val.strip().upper()
            if g in ("A", "CORRECT"):
                return True, "CORRECT"
            if g in ("B", "INCORRECT"):
                return False, "INCORRECT"
            if g in ("C", "NOT_ATTEMPTED"):
                return False, "NOT_ATTEMPTED"
            return None, "PARSE_ERROR"

        if "correct" in obj:
            val = obj["correct"]
            if isinstance(val, bool):
                return val, ("CORRECT" if val else "INCORRECT")
            if isinstance(val, int) and val in (0, 1):
                return bool(val), ("CORRECT" if val else "INCORRECT")
            if isinstance(val, str):
                s = val.strip().lower()
                if s in ("true", "yes", "1", "correct"):
                    return True, "CORRECT"
                if s in ("false", "no", "0", "incorrect"):
                    return False, "INCORRECT"
            return None, "PARSE_ERROR"

        # Any other JSON object without a valid grade/correct field is unparseable
        return None, "PARSE_ERROR"

    # Plain-text strict fullmatch only (never re.search, so "not correct" -> PARSE_ERROR)
    upper = cleaned.strip().upper()
    if re.fullmatch(r"\**\(?(?:A|CORRECT)\)?\**\.?", upper):
        return True, "CORRECT"
    if re.fullmatch(r"\**\(?(?:B|INCORRECT)\)?\**\.?", upper):
        return False, "INCORRECT"
    if re.fullmatch(r"\**\(?(?:C|NOT_ATTEMPTED)\)?\**\.?", upper):
        return False, "NOT_ATTEMPTED"

    return None, "PARSE_ERROR"


def build_mcq_prompt(sample: Dict[str, Any]) -> str:
    opts = "\n".join(sample["options"])
    lang = str(sample.get("language", "english")).lower()
    lang_hint = LANGUAGE_INSTRUCTIONS.get(lang, LANGUAGE_INSTRUCTIONS["english"])
    return (
        f"Answer the following multiple-choice question based on the provided image. {lang_hint}\n\n"
        f"Question: {sample['question']}\n\n"
        f"Options:\n{opts}\n\n"
        'Respond ONLY with a JSON object in the exact format: {"answer": "A", "confidence_score": 85}'
    )


def build_qa_prompt(sample: Dict[str, Any]) -> str:
    lang = str(sample.get("language", "english")).lower()
    lang_hint = LANGUAGE_INSTRUCTIONS.get(lang, LANGUAGE_INSTRUCTIONS["english"])
    return (
        f"Answer the following question based on the provided image with specific and precise information. "
        f"{lang_hint}\n\n"
        f"Question: {sample['question']}\n\n"
        f'Respond ONLY with a JSON object in the exact format: {{"answer": "Your answer in {lang}", "confidence_score": 85}}'
    )


def call_chat_with_retry(
    client: Any,
    model: str,
    messages: List[Dict[str, Any]],
    timeout_s: float = 45.0,
    max_retries: int = 3,
) -> str:
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                timeout=timeout_s,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(min(10.0, 1.8 ** (attempt - 1)))
    raise RuntimeError(f"API call failed after {max_retries} attempts: {last_err}") from last_err


def judge_qa_answer(
    question: str,
    prediction: str,
    gt_list: List[str],
    judge_model: str,
    judge_client: Any,
    timeout_s: float = 45.0,
    max_retries: int = 3,
) -> Tuple[Optional[bool], str, str]:
    if not prediction:
        return False, "NOT_ATTEMPTED", ""
    refs = "\n".join(f"- {g}" for g in gt_list)
    judge_prompt = (
        "You are an impartial evaluator for visual question answering.\n"
        "Grade the predicted answer against the reference answer(s) as one of:\n"
        "- CORRECT: fully contains the key information in at least one reference answer without contradicting it.\n"
        "- INCORRECT: contains factual errors or contradicts the reference answer.\n"
        "- NOT_ATTEMPTED: abstains, expresses uncertainty without answering, or omits the required information.\n\n"
        f"Question: {question}\n"
        f"Reference Answers:\n{refs}\n"
        f"Model Prediction: {prediction}\n\n"
        'Respond ONLY with a JSON object: {"grade": "CORRECT" | "INCORRECT" | "NOT_ATTEMPTED"}'
    )
    raw_judge = call_chat_with_retry(
        client=judge_client,
        model=judge_model,
        messages=[{"role": "user", "content": judge_prompt}],
        timeout_s=timeout_s,
        max_retries=max_retries,
    )
    verdict, label = parse_judge_verdict(raw_judge)
    return verdict, label, raw_judge


def evaluate_sample(
    sample: Dict[str, Any],
    model: str,
    mode: str,
    client: Any,
    judge_client: Any,
    image_root: Optional[Path],
    dry_run: bool,
    judge_model: str,
    timeout_s: float = 45.0,
    max_retries: int = 3,
) -> Dict[str, Any]:
    valid_letters = [str(o).strip()[0].upper() for o in sample.get("options", []) if str(o).strip()]
    gt = str(sample.get("Ground_Truth", "")).strip().upper()
    gt_list = [str(x).strip() for x in sample.get("Ground_Truth_List", []) if str(x).strip()]

    base_row = {
        "id": sample["id"],
        "benchmark": sample.get("benchmark", "unknown"),
        "language": sample.get("language", "unknown"),
        "level": sample.get("level", 0),
        "question_type": sample.get("question_type", "unknown"),
        "Ground_Truth": gt if mode == "mcq" else " | ".join(gt_list),
        "prediction": "",
        "correct": False,
        "grade": "",
        "status": "ok",
        "error": "",
        "raw_response": "",
    }

    try:
        if dry_run:
            if mode == "mcq":
                pred = valid_letters[0] if valid_letters else "A"
                is_correct = pred == gt
                grade = "CORRECT" if is_correct else "INCORRECT"
            else:
                pred = gt_list[0] if gt_list else ""
                is_correct = pred.lower() in [g.lower() for g in gt_list]
                grade = "CORRECT" if is_correct else "INCORRECT"
            raw = json.dumps({"answer": pred, "confidence_score": 100}, ensure_ascii=False)
            base_row.update({"prediction": pred, "correct": is_correct, "grade": grade, "raw_response": raw[:500]})
            return base_row

        # Strictly require an image for VQA — never silently degrade to text-only evaluation
        img_source = sample.get("image") if sample.get("image") is not None else sample.get("img_path")
        img_b64 = encode_pil_or_path(img_source, image_root=image_root)
        if not img_b64:
            base_row.update(
                {
                    "status": "error",
                    "grade": "ERROR",
                    "error": f"Missing or unreadable image: {sample.get('img_path', '<embedded>')}",
                }
            )
            return base_row

        prompt = build_mcq_prompt(sample) if mode == "mcq" else build_qa_prompt(sample)
        content: List[Dict[str, Any]] = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}", "detail": "high"}},
        ]
        raw = call_chat_with_retry(
            client=client,
            model=model,
            messages=[{"role": "user", "content": content}],
            timeout_s=timeout_s,
            max_retries=max_retries,
        )
        base_row["raw_response"] = raw[:500]

        if mode == "mcq":
            pred = extract_choice_letter(raw, valid_letters)
            if pred is None:
                base_row.update({"prediction": "", "correct": False, "grade": "PARSE_ERROR", "status": "parse_error"})
            else:
                is_correct = pred == gt
                base_row.update(
                    {
                        "prediction": pred,
                        "correct": is_correct,
                        "grade": "CORRECT" if is_correct else "INCORRECT",
                    }
                )
        else:
            pred, _ = extract_qa_answer(raw)
            verdict, label, _ = judge_qa_answer(
                sample["question"],
                pred,
                gt_list,
                judge_model=judge_model,
                judge_client=judge_client,
                timeout_s=timeout_s,
                max_retries=max_retries,
            )
            if verdict is None:
                base_row.update({"prediction": pred, "correct": False, "grade": label, "status": "judge_parse_error"})
            else:
                base_row.update({"prediction": pred, "correct": verdict, "grade": label})

        return base_row
    except Exception as e:
        base_row.update({"status": "error", "grade": "ERROR", "error": str(e)[:300]})
        return base_row


def summarize_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(results)
    succeeded = sum(1 for r in results if r.get("status") != "error")
    failed = total - succeeded
    parse_errors = sum(1 for r in results if r.get("status") in ("parse_error", "judge_parse_error"))
    correct = sum(1 for r in results if r.get("correct"))

    summary: Dict[str, Any] = {
        "total": total,
        "succeeded": succeeded,
        "failed": failed,
        "parse_errors": parse_errors,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "accuracy_over_succeeded": round(correct / succeeded, 4) if succeeded else 0.0,
        "by_benchmark": {},
        "by_language": {},
        "by_level": {},
    }
    for key in ("benchmark", "language", "level"):
        buckets = defaultdict(lambda: [0, 0, 0])  # [total, succeeded, correct]
        for r in results:
            b = str(r[key])
            buckets[b][0] += 1
            if r.get("status") != "error":
                buckets[b][1] += 1
            buckets[b][2] += int(bool(r.get("correct")))
        summary[f"by_{key}"] = {
            k: {
                "total": v[0],
                "succeeded": v[1],
                "correct": v[2],
                "accuracy": round(v[2] / v[0], 4) if v[0] else 0.0,
            }
            for k, v in sorted(buckets.items())
        }
    return summary


def load_records(dataset_path: Optional[str], hf_repo: str, split: str, limit: Optional[int]) -> List[Dict[str, Any]]:
    if dataset_path:
        with open(dataset_path, "r", encoding="utf-8") as f:
            records = json.load(f)
    else:
        from datasets import load_dataset

        ds = load_dataset(hf_repo, split=split)
        records = [ds[i] for i in range(len(ds))]
    return records[:limit] if limit else records


def compute_dataset_fingerprint(records: List[Dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 fingerprint over the evaluated dataset slice."""
    h = hashlib.sha256()
    for rec in records:
        canonical = {
            "id": rec.get("id"),
            "question": rec.get("question"),
            "options": rec.get("options"),
            "Ground_Truth": rec.get("Ground_Truth"),
            "Ground_Truth_List": rec.get("Ground_Truth_List"),
        }
        h.update(json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def build_run_config(args: argparse.Namespace, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "model": args.model,
        "mode": args.mode,
        "judge_model": args.judge_model if args.mode == "qa" else None,
        "dataset_fingerprint": compute_dataset_fingerprint(records),
        "num_records": len(records),
        "dry_run": bool(args.dry_run),
    }


def load_checkpoint_with_validation(ckpt_path: Path, expected_config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Load completed non-error rows from checkpoint after strictly verifying experiment config."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    meta: Optional[Dict[str, Any]] = None
    completed_by_id: Dict[str, Dict[str, Any]] = {}
    with open(ckpt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("_meta") is True:
                meta = obj.get("config")
                continue
            if obj.get("status") != "error":
                completed_by_id[obj["id"]] = obj

    if not isinstance(meta, dict):
        raise ValueError(
            f"Checkpoint {ckpt_path} is missing experiment metadata header; refusing to resume."
        )

    mismatches = []
    for key, expected_val in expected_config.items():
        actual_val = meta.get(key)
        if actual_val != expected_val:
            mismatches.append(f"  - {key}: checkpoint={actual_val!r} vs current={expected_val!r}")
    if mismatches:
        raise ValueError(
            f"Checkpoint configuration mismatch for {ckpt_path}; refusing to resume:\n"
            + "\n".join(mismatches)
        )
    return completed_by_id


def validate_images_preflight(records: List[Dict[str, Any]], image_root: Optional[Path]) -> None:
    """Fail fast before spending API credits if local image files are missing."""
    missing: List[str] = []
    for rec in records:
        if rec.get("image") is not None:
            continue
        img_path = rec.get("img_path")
        if not img_path:
            missing.append(str(rec.get("id", "<unknown>")))
            continue
        p = Path(img_path)
        if not p.is_absolute() and image_root is not None:
            p = image_root / p
        if not p.exists():
            missing.append(str(p))
    if missing:
        sample_str = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"Found {len(missing)}/{len(records)} missing image file(s) (e.g. {sample_str}). "
            "Pass --image-root pointing to the image directory, or load directly from Hugging Face."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MLLMs on Worldwide-LiveVQA")
    parser.add_argument("--model", default="gpt-4o", help="Model name to evaluate")
    parser.add_argument("--mode", choices=["mcq", "qa"], default="mcq", help="Evaluation mode")
    parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help=f"Independent judge model for open-ended QA mode (default: {DEFAULT_JUDGE_MODEL})",
    )
    parser.add_argument("--hf-repo", default="reiofa/Worldwide-LiveVQA", help="Hugging Face dataset repo")
    parser.add_argument("--split", default="test", help="Dataset split")
    parser.add_argument("--dataset-path", default=None, help="Optional local benchmark.json path")
    parser.add_argument("--image-root", default=None, help="Root directory for relative img_path when using local JSON")
    parser.add_argument("--output-dir", default="eval_outputs", help="Directory to save results & summary")
    parser.add_argument("--run-name", default=None, help="Optional custom run suffix (default: UTC timestamp)")
    parser.add_argument("--resume", default=None, help="Path to an existing checkpoint .jsonl file to resume")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"), help="OpenAI-compatible base URL")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY"),
        help="API key (reads OPENAI_API_KEY or OPENROUTER_API_KEY)",
    )
    parser.add_argument(
        "--judge-base-url",
        default=os.environ.get("JUDGE_BASE_URL"),
        help="Optional separate base URL for judge model (defaults to --base-url)",
    )
    parser.add_argument(
        "--judge-api-key",
        default=os.environ.get("JUDGE_API_KEY"),
        help="Optional separate API key for judge model (defaults to --api-key)",
    )
    parser.add_argument("--workers", type=int, default=4, help="Concurrent worker threads")
    parser.add_argument("--max-retries", type=int, default=3, help="Max API retries per sample")
    parser.add_argument("--timeout", type=float, default=45.0, help="Per-request timeout in seconds")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N samples")
    parser.add_argument("--dry-run", action="store_true", help="Run offline mock evaluation to verify pipeline")
    args = parser.parse_args()

    records = load_records(args.dataset_path, args.hf_repo, args.split, args.limit)
    if not records:
        print("[ERROR] Loaded 0 records.", file=sys.stderr)
        sys.exit(1)

    image_root = Path(args.image_root) if args.image_root else None
    client = None
    judge_client = None

    if not args.dry_run:
        validate_images_preflight(records, image_root)
        if not args.api_key:
            print("[ERROR] Missing API key. Set OPENAI_API_KEY / OPENROUTER_API_KEY or use --dry-run.", file=sys.stderr)
            sys.exit(1)
        from openai import OpenAI

        kwargs = {"api_key": args.api_key}
        if args.base_url:
            kwargs["base_url"] = args.base_url
        client = OpenAI(**kwargs)

        j_key = args.judge_api_key or args.api_key
        j_url = args.judge_base_url or args.base_url
        j_kwargs = {"api_key": j_key}
        if j_url:
            j_kwargs["base_url"] = j_url
        judge_client = OpenAI(**j_kwargs) if (j_key != args.api_key or j_url != args.base_url) else client

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model)
    run_tag = args.run_name or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # Non-overwriting unique output paths unless explicitly resuming a checkpoint
    if args.resume:
        ckpt_path = Path(args.resume)
        stem = ckpt_path.stem.replace("checkpoint_", "", 1)
        csv_path = out_dir / f"results_{stem}.csv"
        summary_path = out_dir / f"summary_{stem}.json"
    else:
        base_stem = f"{safe_model}_{args.mode}_{run_tag}"
        csv_path = out_dir / f"results_{base_stem}.csv"
        summary_path = out_dir / f"summary_{base_stem}.json"
        ckpt_path = out_dir / f"checkpoint_{base_stem}.jsonl"
        suffix = 1
        while csv_path.exists() or summary_path.exists() or ckpt_path.exists():
            alt_stem = f"{base_stem}_{suffix}"
            csv_path = out_dir / f"results_{alt_stem}.csv"
            summary_path = out_dir / f"summary_{alt_stem}.json"
            ckpt_path = out_dir / f"checkpoint_{alt_stem}.jsonl"
            suffix += 1

    run_config = build_run_config(args, records)
    completed_by_id: Dict[str, Dict[str, Any]] = {}
    if args.resume:
        try:
            completed_by_id = load_checkpoint_with_validation(ckpt_path, run_config)
        except (FileNotFoundError, ValueError) as e:
            print(f"[ERROR] {e}", file=sys.stderr)
            sys.exit(1)
        print(f"[RESUME] Verified config & loaded {len(completed_by_id)} completed sample(s) from {ckpt_path}")
    else:
        with open(ckpt_path, "w", encoding="utf-8") as ckpt_file:
            ckpt_file.write(json.dumps({"_meta": True, "config": run_config}, ensure_ascii=False) + "\n")

    pending = [r for r in records if r["id"] not in completed_by_id]
    write_lock = threading.Lock()

    if pending:
        with open(ckpt_path, "a", encoding="utf-8") as ckpt_file:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [
                    ex.submit(
                        evaluate_sample,
                        rec,
                        args.model,
                        args.mode,
                        client,
                        judge_client,
                        image_root,
                        args.dry_run,
                        args.judge_model,
                        args.timeout,
                        args.max_retries,
                    )
                    for rec in pending
                ]
                for fut in as_completed(futs):
                    row = fut.result()
                    completed_by_id[row["id"]] = row
                    with write_lock:
                        ckpt_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                        ckpt_file.flush()

    ordered_results = [completed_by_id[r["id"]] for r in records if r["id"] in completed_by_id]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ordered_results[0].keys()))
        writer.writeheader()
        writer.writerows(ordered_results)

    summary = summarize_results(ordered_results)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[SAVED] Checkpoint -> {ckpt_path}")
    print(f"[SAVED] Detailed results -> {csv_path}")
    print(f"[SAVED] Summary -> {summary_path}")


if __name__ == "__main__":
    main()
