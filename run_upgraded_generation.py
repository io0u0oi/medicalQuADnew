import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from openai import OpenAI
from scipy.stats import wilcoxon
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "medical_question_answering_assistant"))

from medcpt_retrieval import MedCPTRetriever

# ==============================================================================
# 1. 實驗控制變因設定（對齊審稿 Controls: Temperature=0, 固定 Seed=42）
# ==============================================================================
OLLAMA_CLIENT = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
GEN_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:e4b")

KQA_PATH = BASE_DIR / "data" / "processed_eval" / "kqa_physician_201.csv"
SAMPLE_SIZE = 100  # 支援斷點續傳！先跑 100 題，之後改 201 會自動從第 101 題接續
TOP_K = 3          # 項目 1：精選 Top-3 段落並標註 [Doc 1]~[Doc 3]
SEED = 42

OUT_DIR = BASE_DIR / "data" / "processed_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SAFE_MODEL_TAG = re.sub(r"[^a-zA-Z0-9_-]", "_", GEN_MODEL)
CHECKPOINT_FILE = OUT_DIR / f"upgraded_gen_checkpoint_{SAFE_MODEL_TAG}.jsonl"

ABSTENTION_MSG = (
    "I do not have enough reliable information in my database to answer this question. "
    "Please consult a qualified healthcare professional or clinician for medical advice."
)

# ==============================================================================
# 2. Prompt 模板（精簡 JSON 結構防止截斷 + 放寬 PARTIAL 放行 + 強制句尾 [Doc ID] 引用）
# ==============================================================================
NO_RETRIEVAL_PROMPT = """You are a medical question answering assistant. Answer the QUESTION concisely using your medical knowledge (maximum 4 sentences, under 120 words). If you are not sure, state that clearly.

QUESTION: {question}

ANSWER:""".strip()

NAIVE_RAG_PROMPT = """You are a medical question answering assistant. Answer the QUESTION based only on the provided CONTEXT (maximum 4 sentences, under 120 words).

QUESTION: {question}

CONTEXT:
{context}

ANSWER:""".strip()

CONSTRAINED_FALLBACK_PROMPT = """You are a clinical medical assistant explaining health information to a patient strictly based on the provided CONTEXT.
Rules:
1. Write a clear, plain-language answer (maximum 4 sentences, under 120 words) using ONLY relevant facts from CONTEXT.
2. End EVERY SINGLE SENTENCE with the exact supporting document tag(s), e.g., [Doc 1] or [Doc 1][Doc 2].
3. Only if CONTEXT is completely unrelated to the question, reply exactly: "{abstention}"

QUESTION: {question}

CONTEXT:
{context}

ANSWER:""".strip()

UPGRADED_5IN1_PROMPT = """You are a clinical medical question answering assistant explaining health information to a patient.
Perform the following steps strictly based on the provided CONTEXT (do NOT use outside knowledge):

Step 1 [Sufficiency Gate]: Classify whether CONTEXT contains relevant medical facts to answer or partially address QUESTION:
- "SUFFICIENT": Directly answers the question.
- "PARTIAL": Mentions the condition/topic and contains relevant medical facts that help address the question.
- "INSUFFICIENT": Completely unrelated or contains zero relevant medical facts for the question.
If "PARTIAL" or "INSUFFICIENT", provide a concise medical search query in `rewritten_query`.

Step 2 [Context Compression & Constrained Answer]:
- If sufficiency is "INSUFFICIENT", set `answer` to: "{abstention}"
- If sufficiency is "SUFFICIENT" or "PARTIAL", extract only the relevant medical facts from CONTEXT and write a clear, plain-language answer (maximum 4 sentences, under 120 words).
- CRITICAL RULE: End EVERY SINGLE SENTENCE in `answer` with the exact supporting document tag(s), e.g., [Doc 1] or [Doc 1][Doc 2].

Output strictly valid JSON without markdown code blocks:
{{
  "sufficiency": "SUFFICIENT" | "PARTIAL" | "INSUFFICIENT",
  "rewritten_query": "...",
  "answer": "..."
}}

QUESTION: {question}

CONTEXT:
{context}""".strip()


# ==============================================================================
# 3. 本地 Ollama 呼叫（開啟 num_ctx=8192）與 NLI 事實核查器（項目 5）
# ==============================================================================
def call_ollama(prompt: str, json_mode: bool = False, max_tokens: int | None = None) -> str:
    resolved_max_tokens = max_tokens if max_tokens is not None else (700 if json_mode else 250)
    kwargs = {
        "model": GEN_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": SEED,
        "max_tokens": resolved_max_tokens,
        "extra_body": {"options": {"num_ctx": 8192}},
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    for attempt in range(3):
        try:
            resp = OLLAMA_CLIENT.chat.completions.create(**kwargs)
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            if attempt == 2:
                print(f"[Warning] Ollama 呼叫失敗: {e}")
                return ""
            time.sleep(1.0 * (attempt + 1))
    return ""


def parse_json_safe(raw: str) -> dict:
    if not raw:
        return {}
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    try:
        data = json.loads(m.group(0) if m else cleaned)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


class ClaimVerifier:
    """項目 5：生成後事實驗證，拆解原子陳述句並刪除無引用來源支持的幻覺句子"""

    def __init__(self, threshold: float = 0.50):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.threshold = threshold
        nli_name = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
        print(f"Loading Claim Verifier ({nli_name}) on {self.device}...")
        self.tok = AutoTokenizer.from_pretrained(nli_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(nli_name).to(self.device).eval()

    @torch.no_grad()
    def _entailment_score(self, premise: str, hypothesis: str) -> float:
        inputs = self.tok(
            [(premise[:1800], hypothesis)],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)
        probs = torch.softmax(self.model(**inputs).logits, dim=-1).cpu().numpy()[0]
        return float(probs[0])  # index 0 = entailment

    def verify_and_filter(
        self,
        draft: str,
        doc_map: dict,
        full_context: str,
        strict_citation: bool = True,
    ):
        """
        回傳: (過濾後文本, 原始草稿忠實度, 過濾後忠實度, 有效引用率, 被刪除句數)
        """
        if "do not have enough reliable information" in draft.lower():
            return draft, 1.0, 1.0, 1.0, 0

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", draft.strip()) if len(s.strip()) > 5]
        if not sentences:
            return ABSTENTION_MSG, 0.0, 1.0, 0.0, 0

        kept, raw_scores, kept_scores, valid_cites = [], [], [], 0
        for sent in sentences:
            cited_ids = [int(m) for m in re.findall(r"\[Doc\s*(\d+)\]", sent, flags=re.IGNORECASE)]
            clean_claim = re.sub(r"\[Doc\s*\d+\]", "", sent, flags=re.IGNORECASE).strip()

            valid_premises = [doc_map[cid][:1200] for cid in cited_ids if cid in doc_map]
            if valid_premises:
                valid_cites += 1
                premise = "\n".join(valid_premises)
                score = self._entailment_score(premise, clean_claim)
            elif strict_citation:
                score = 0.0
            else:
                score = self._entailment_score(full_context, clean_claim)

            raw_scores.append(score)
            if score >= self.threshold:
                kept.append(sent)
                kept_scores.append(score)

        if kept:
            verified = " ".join(kept).strip()
            final_faith = float(np.mean(kept_scores))
        else:
            verified = ABSTENTION_MSG
            final_faith = 1.0

        raw_faith = float(np.mean(raw_scores)) if raw_scores else 0.0
        citation_rate = valid_cites / len(sentences)
        return verified, raw_faith, final_faith, citation_rate, len(sentences) - len(kept)


# ==============================================================================
# 4. 輔助工具：切塊格式化、指標計算與 Bootstrap 95% 信賴區間
# ==============================================================================
def chunk_and_format_docs(docs: list, max_words: int = 250) -> tuple[str, dict]:
    doc_map, blocks = {}, []
    for i, d in enumerate(docs):
        words = str(d["answer"]).split()
        chunk_ans = " ".join(words[:max_words])
        doc_map[i + 1] = f"{d['question']} {chunk_ans}"
        blocks.append(f"[Doc {i + 1}] Question: {d['question']}\nAnswer: {chunk_ans}")
    return "\n\n".join(blocks), doc_map


def compute_completeness(answer: str, must_have_raw: str) -> float:
    if pd.isna(must_have_raw) or not str(must_have_raw).strip():
        return 0.0
    statements = [re.sub(r"^\d+\.\s*", "", line.strip()) for line in str(must_have_raw).splitlines() if line.strip()]
    if not statements:
        return 0.0
    ans_words = set(re.findall(r"[a-z]{4,}", answer.lower()))
    covered = sum(
        1 for st in statements
        if (sw := set(re.findall(r"[a-z]{4,}", st.lower()))) and (len(ans_words & sw) / len(sw)) >= 0.35
    )
    return covered / len(statements)


def boot_ci(arr, n_boot: int = 2000, seed: int = 42):
    arr = np.asarray(arr, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_wilcoxon_p(df_all: pd.DataFrame, cond_a: str, cond_b: str, metric: str = "faithfulness") -> float:
    sub_a = df_all[df_all["condition"] == cond_a][["id", metric]].rename(columns={metric: "a"})
    sub_b = df_all[df_all["condition"] == cond_b][["id", metric]].rename(columns={metric: "b"})
    merged = pd.merge(sub_a, sub_b, on="id", how="inner")
    if len(merged) < 5 or np.allclose(merged["a"].values, merged["b"].values):
        return np.nan
    try:
        return float(wilcoxon(merged["a"].values, merged["b"].values).pvalue)
    except Exception:
        return np.nan


def run_upgraded_step(question: str, ctx_str: str) -> tuple[str, str, str]:
    """回傳 (gate_label, rewritten_query, draft_answer)，含 JSON 解析失敗時的純文字備援"""
    prompt = UPGRADED_5IN1_PROMPT.format(
        question=question, context=ctx_str, abstention=ABSTENTION_MSG
    )
    raw = call_ollama(prompt, json_mode=True, max_tokens=700)
    res = parse_json_safe(raw)

    if not res or "answer" not in res:
        # JSON 偶發格式解析失敗時，改用純文字引用 Prompt 補救，避免誤判成拒答
        fallback = call_ollama(
            CONSTRAINED_FALLBACK_PROMPT.format(
                question=question, context=ctx_str, abstention=ABSTENTION_MSG
            ),
            json_mode=False,
            max_tokens=260,
        )
        return "FALLBACK_TEXT", question, fallback or ABSTENTION_MSG

    gate_label = str(res.get("sufficiency", "PARTIAL")).strip().upper()
    if gate_label not in {"SUFFICIENT", "PARTIAL", "INSUFFICIENT"}:
        gate_label = "PARTIAL"
    rq = str(res.get("rewritten_query", "")).strip() or question
    ans = str(res.get("answer", "")).strip()
    return gate_label, rq, ans


# ==============================================================================
# 5. 主流程（支援斷點續傳 + 統計檢定）
# ==============================================================================
def main():
    if not KQA_PATH.exists():
        raise FileNotFoundError(f"找不到 K-QA 測試集: {KQA_PATH}")

    if not call_ollama("Reply OK.", max_tokens=10):
        raise RuntimeError(f"無法連線 Ollama 模型 '{GEN_MODEL}'，請確認 Ollama 已啟動。")

    df_kqa = pd.read_csv(KQA_PATH).head(SAMPLE_SIZE).reset_index(drop=True)
    retriever = MedCPTRetriever()
    verifier = ClaimVerifier(threshold=0.50)

    # 讀取已完成的斷點續傳紀錄（自動去重）
    done_keys = set()
    records_map = {}
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    key = (rec["condition"], rec["id"])
                    records_map[key] = rec
                    done_keys.add(key)
        print(f"已載入斷點紀錄: {len(records_map)} 筆（將自動跳過已完成題目）")

    # 預先檢索 Top-3 切塊
    cached_queries = []
    for row in tqdm(df_kqa.to_dict(orient="records"), desc="Retrieving Top-3 Chunks"):
        docs = retriever.search(row["question"], top_k=TOP_K)
        cached_queries.append({
            "id": row["id"],
            "question": row["question"],
            "must_have": row.get("must_have_statements", ""),
            "docs": docs,
        })

    conditions = [
        "A. No-Retrieval Baseline",
        # "B. Naive RAG (Top-3)",
        "C. Upgraded RAG (All 5 Enhancements)",
    ]

    with open(CHECKPOINT_FILE, "a", encoding="utf-8") as ckpt_f:
        for cond in conditions:
            print(f"\n=== 執行實驗: {cond} ({GEN_MODEL}) ===")
            for item in tqdm(cached_queries, desc=cond):
                if (cond, item["id"]) in done_keys:
                    continue

                t0 = time.perf_counter()
                ctx_str, doc_map = chunk_and_format_docs(item["docs"])
                gate_label = "N/A"
                removed_n = 0

                if cond == "A. No-Retrieval Baseline":
                    final_ans = call_ollama(NO_RETRIEVAL_PROMPT.format(question=item["question"]))
                    _, raw_faith, _, cite_rate, _ = verifier.verify_and_filter(
                        final_ans, doc_map, ctx_str, strict_citation=False
                    )
                    faith = raw_faith

                elif cond == "B. Naive RAG (Top-3)":
                    final_ans = call_ollama(NAIVE_RAG_PROMPT.format(question=item["question"], context=ctx_str))
                    _, raw_faith, _, cite_rate, _ = verifier.verify_and_filter(
                        final_ans, doc_map, ctx_str, strict_citation=False
                    )
                    faith = raw_faith

                else:
                    # C. 整合全部 5 項生成改進（Top-3 切塊 + 充足度閘門重搜 + 句子壓縮 + 引用約束 + 事實驗證）
                    gate1, rq1, draft1 = run_upgraded_step(item["question"], ctx_str)

                    if gate1 in ("PARTIAL", "INSUFFICIENT"):
                        new_docs = retriever.search(rq1, top_k=TOP_K)
                        ctx_str, doc_map = chunk_and_format_docs(new_docs)
                        gate2, _, draft2 = run_upgraded_step(item["question"], ctx_str)

                        if gate2 == "INSUFFICIENT":
                            draft = ABSTENTION_MSG
                            gate_label = "ABSTAIN"
                        else:
                            draft = draft2 or draft1 or ABSTENTION_MSG
                            gate_label = f"REWRITTEN_{gate2}"
                    else:
                        draft = draft1 or ABSTENTION_MSG
                        gate_label = gate1

                    # 項目 5：嚴格引用檢查與無依據句子過濾
                    final_ans, raw_faith, faith, cite_rate, removed_n = verifier.verify_and_filter(
                        draft, doc_map, ctx_str, strict_citation=True
                    )

                latency = time.perf_counter() - t0
                abstained = 1 if "do not have enough reliable information" in final_ans.lower() else 0
                comp = 0.0 if abstained else compute_completeness(final_ans, item["must_have"])

                rec = {
                    "model": GEN_MODEL,
                    "condition": cond,
                    "id": item["id"],
                    "question": item["question"],
                    "gate_status": gate_label,
                    "final_answer": final_ans,
                    "raw_faithfulness": round(raw_faith, 4),
                    "faithfulness": round(faith, 4),
                    "completeness": round(comp, 4),
                    "citation_rate": round(cite_rate, 4),
                    "abstained": abstained,
                    "removed_claims": removed_n,
                    "word_count": len(final_ans.split()),
                    "latency_s": round(latency, 2),
                }
                ckpt_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ckpt_f.flush()
                records_map[(cond, item["id"])] = rec
                done_keys.add((cond, item["id"]))

    # 彙整總表（含 95% Bootstrap 信賴區間與成對 Wilcoxon p-value）
    df_all = pd.DataFrame(list(records_map.values()))
    target_ids = set(df_kqa["id"].tolist())
    df_all = df_all[df_all["id"].isin(target_ids)].copy()

    summary = []
    for cond in conditions:
        sub = df_all[df_all["condition"] == cond].sort_values("id")
        if sub.empty:
            continue
        f_vals = sub["faithfulness"].values
        lo, hi = boot_ci(f_vals)

        p_vs_naive = (
            paired_wilcoxon_p(df_all, cond, "B. Naive RAG (Top-3)", "faithfulness")
            if cond != "B. Naive RAG (Top-3)"
            else np.nan
        )
        p_vs_noret = (
            paired_wilcoxon_p(df_all, cond, "A. No-Retrieval Baseline", "faithfulness")
            if cond != "A. No-Retrieval Baseline"
            else np.nan
        )

        summary.append({
            "Condition": cond,
            "N": len(sub),
            "Faithfulness (95% CI)": f"{f_vals.mean():.4f} [{lo:.3f}, {hi:.3f}]",
            "p_vs_NaiveRAG": f"{p_vs_naive:.4f}" if not np.isnan(p_vs_naive) else "-",
            "p_vs_NoRetrieval": f"{p_vs_noret:.4f}" if not np.isnan(p_vs_noret) else "-",
            "Completeness": round(float(sub["completeness"].mean()), 4),
            "Citation_Rate": round(float(sub["citation_rate"].mean()), 4),
            "Abstention_Rate": round(float(sub["abstained"].mean()), 4),
            "Avg_Words": round(float(sub["word_count"].mean()), 1),
            "Avg_Latency(s)": round(float(sub["latency_s"].mean()), 2),
        })

    df_sum = pd.DataFrame(summary)
    print("\n" + "=" * 125)
    print(f"生成端完整升級評估表（模型: {GEN_MODEL} | 樣本數: {len(df_kqa)} | Temperature=0）")
    print("=" * 125)
    print(df_sum.to_string(index=False))

    df_sum.to_csv(OUT_DIR / f"summary_upgraded_{SAFE_MODEL_TAG}.csv", index=False, encoding="utf-8-sig")
    df_all.to_csv(OUT_DIR / f"details_upgraded_{SAFE_MODEL_TAG}.csv", index=False, encoding="utf-8-sig")
    print(f"\n完整報告已儲存至: {OUT_DIR}")


if __name__ == "__main__":
    main()