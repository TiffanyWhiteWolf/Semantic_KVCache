import hashlib
import json
import random
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from datasets import load_dataset

from utils import extract_boxed_answer, extract_gold, normalize_answer

# LatentMAS 根目录（本文件位于 LatentMAS/data.py），用于解析 medqa.json 等相对仓库的路径
_LATENTMAS_ROOT = Path(__file__).resolve().parent
_DEFAULT_MEDQA_JSON = _LATENTMAS_ROOT / "data" / "medqa.json"


def load_gsm8k(split: str = "test", cache_dir: Optional[str] = None) -> Iterable[Dict]:
    # 新版 openai/gsm8k 仅提供 config「default」，旧版曾用「main」
    ds = load_dataset("gsm8k", "default", split=split, cache_dir=cache_dir)
    for item in ds:
        question = item["question"].strip()
        solution = item["answer"]
        gold = normalize_answer(extract_gold(solution))
        yield {
            "question": question,
            "solution": solution,
            "gold": gold,
        }


def load_aime2025(split: str = "train", cache_dir: Optional[str] = None) -> Iterable[Dict]:
    ds = load_dataset("yentinglin/aime_2025", split=split, cache_dir=cache_dir)
    for item in ds:
        problem = item["problem"].strip()
        answer = str(item["answer"]).strip()
        gold = normalize_answer(answer)
        yield {
            "question": problem,
            "solution": answer,
            "gold": gold,
        }


def load_aime2024(split: str = "train", cache_dir: Optional[str] = None) -> Iterable[Dict]:
    ds = load_dataset("HuggingFaceH4/aime_2024", split=split, cache_dir=cache_dir)
    for item in ds:
        problem = item["problem"].strip()
        answer = str(item["answer"]).strip()
        gold = normalize_answer(answer)
        yield {
            "question": problem,
            "solution": answer,
            "gold": gold,
        }


def _gpqa_idavidrein_row_to_record(item: Dict[str, Any]) -> Dict[str, Any]:
    """将 Idavidrein/gpqa 一行格式化为 MCQ：Choices A–D，gold 为选项字母小写。"""
    stem = (item.get("Question") or "").strip()
    opts: List[Tuple[str, bool]] = [
        ((item.get("Correct Answer") or "").strip(), True),
        ((item.get("Incorrect Answer 1") or "").strip(), False),
        ((item.get("Incorrect Answer 2") or "").strip(), False),
        ((item.get("Incorrect Answer 3") or "").strip(), False),
    ]
    rid = str(item.get("Record ID", ""))
    h = int(hashlib.md5(rid.encode("utf-8")).hexdigest(), 16)
    rng = random.Random(h)
    order = [0, 1, 2, 3]
    rng.shuffle(order)
    shuffled = [opts[i] for i in order]
    letters = ["A", "B", "C", "D"]
    lines: List[str] = []
    gold_letter = "a"
    for slot in range(4):
        text, is_corr = shuffled[slot]
        lab = letters[slot]
        if is_corr:
            gold_letter = lab.lower()
        lines.append(f"{lab}) {text}")
    full_q = stem + "\nChoices:\n" + "\n".join(lines)
    g = normalize_answer(gold_letter)
    return {
        "question": full_q,
        "solution": gold_letter,
        "gold": g,
    }


def load_gpqa_extended_excluding_diamond(
    split: str = "train",
    cache_dir: Optional[str] = None,
) -> Iterable[Dict]:
    """
    GPQA extended（Idavidrein/gpqa · gpqa_extended）中去掉与 gpqa_diamond 重合的 Record ID。
    需在 Hugging Face 接受 Idavidrein/gpqa 使用条款；gpqa_extended 目前仅有 split=train（546 条），
    去掉 diamond（198）后约 348 条（若集合关系有变以实际为准）。
    """
    if split != "train":
        warnings.warn(
            f"gpqa_extended 当前仅有 split='train'，已忽略 {split!r} 并改用 train。",
            UserWarning,
            stacklevel=2,
        )
        split = "train"
    ext = load_dataset(
        "Idavidrein/gpqa",
        "gpqa_extended",
        split=split,
        cache_dir=cache_dir,
    )
    dia = load_dataset(
        "Idavidrein/gpqa",
        "gpqa_diamond",
        split="train",
        cache_dir=cache_dir,
    )
    banned = {row["Record ID"] for row in dia}
    for item in ext:
        if item.get("Record ID") in banned:
            continue
        yield _gpqa_idavidrein_row_to_record(item)


def load_gpqa_diamond(split: str = "test", cache_dir: Optional[str] = None) -> Iterable[Dict]:
    # Hub 上 GPQA-Diamond 仅有 test（约 198 条），无 train/validation
    if split != "test":
        warnings.warn(
            f"GPQA-Diamond 仅有 split='test'，已忽略 {split!r} 并改用 test。",
            UserWarning,
            stacklevel=2,
        )
        split = "test"
    ds = load_dataset("fingertap/GPQA-Diamond", split=split, cache_dir=cache_dir)
    for item in ds:
        question = item["question"].strip()
        answer = item["answer"].strip()
        gold = normalize_answer(answer)
        yield {
            "question": question,
            "solution": answer,
            "gold": gold,
        }


def load_arc_easy(split: str = "test", cache_dir: Optional[str] = None) -> Iterable[Dict]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split=split, cache_dir=cache_dir)
    for item in ds:
        stem = item["question"].strip()
        choices = item["choices"]
        labels = choices["label"]
        texts = choices["text"]
        label_map = {"1": "a", "2": "b", "3": "c", "4": "d"}

        def map_label(l: str) -> str:
            s = str(l).strip()
            if s in label_map:
                return label_map[s]
            return s.lower()

        # Map choices
        formatted_choices = {}
        mapped_order = []
        for label, text in zip(labels, texts):
            mlabel = map_label(label)
            formatted_choices[mlabel] = text.strip()
            mapped_order.append(mlabel)

        ordered_lines = [f"{lab}: {formatted_choices[lab]}" for lab in mapped_order]
        question = stem + "\n" + "\n".join(ordered_lines)

        # Map answers
        raw_answer = item.get("answerKey", "").strip()
        mapped_answer = map_label(raw_answer) if raw_answer else ""
        gold = normalize_answer(mapped_answer)
        yield {
            "question": question,
            "solution": mapped_answer,
            "gold": gold,
        }


def load_openbookqa(split: str = "test", cache_dir: Optional[str] = None) -> Iterable[Dict]:
    """
    OpenBookQA（allenai/openbookqa，config main）：四选一科学常识题。
    gold 为选项字母的小写形式（a/b/c/d），与 Judger 输出经 normalize_answer 后比对。
    """
    ds = load_dataset("openbookqa", "main", split=split, cache_dir=cache_dir)
    for item in ds:
        stem = item["question_stem"].strip()
        choices = item["choices"]
        labels = choices["label"]
        texts = choices["text"]
        lines = []
        for lab, txt in zip(labels, texts):
            ch = str(lab).strip()
            lines.append(f"({ch}) {str(txt).strip()}")
        question = stem + "\n" + "\n".join(lines)
        raw_key = str(item.get("answerKey", "")).strip()
        gold = normalize_answer(raw_key.lower() if raw_key else "")
        yield {
            "question": question,
            "solution": raw_key.lower() if raw_key else "",
            "gold": gold,
        }


def load_arc_challenge(split: str = "test", cache_dir: Optional[str] = None) -> Iterable[Dict]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split, cache_dir=cache_dir)
    for item in ds:
        stem = item["question"].strip()
        choices = item["choices"]
        labels = choices["label"]
        texts = choices["text"]
        label_map = {"1": "a", "2": "b", "3": "c", "4": "d"}

        def map_label(l: str) -> str:
            s = str(l).strip()
            if s in label_map:
                return label_map[s]
            return s.lower()

        formatted_choices = {}
        mapped_order = []
        for label, text in zip(labels, texts):
            mlabel = map_label(label)
            formatted_choices[mlabel] = text.strip()
            mapped_order.append(mlabel)

        ordered_lines = [f"{lab}: {formatted_choices[lab]}" for lab in mapped_order]
        question = stem + "\n" + "\n".join(ordered_lines)

        raw_answer = item.get("answerKey", "").strip()
        mapped_answer = map_label(raw_answer) if raw_answer else ""
        gold = normalize_answer(mapped_answer)
        yield {
            "question": question,
            "solution": mapped_answer,
            "gold": gold,
        }


def load_winogrande(
    split: str = "validation",
    subset: str = "winogrande_debiased",
    cache_dir: Optional[str] = None,
) -> Iterable[Dict]:
    ds = load_dataset("allenai/winogrande", subset, split=split, cache_dir=cache_dir)
    for item in ds:
        ask_str = 'Pickout proper choice that fits the _ in the following sentence:'
        sentence = item["sentence"].strip()
        option1 = str(item["option1"]).strip()
        option2 = str(item["option2"]).strip()
        question = f"{ask_str}\n{sentence}\n1: {option1}\n2: {option2}"
        answer = str(item["answer"])
        gold = normalize_answer(answer)
        yield {
            "question": question,
            "solution": answer,
            "gold": gold,
        }


def load_mbpp(
    split: str = "train",
    cache_dir: Optional[str] = None,
) -> Iterable[Dict]:
    """
    官方 MBPP（google-research-datasets/mbpp，config full）：含 train / test / validation / prompt。
    训练集一般为 split=train（374 条），字段含 text、code、test_list。
    """
    ds = load_dataset(
        "google-research-datasets/mbpp",
        "full",
        split=split,
        cache_dir=cache_dir,
    )
    for item in ds:
        prompt = str(item.get("text", "")).strip()
        tests = item.get("test_list") or []
        t0, t1, t2 = (list(tests) + ["", "", ""])[:3]
        question = f"""Please provide a self-contained Python script that solves the following problem in a markdown code block:
```python
YOUR_PYTHON_CODE
```:
{prompt}
Your answer will be tested on test cases like:
{t0}
{t1}
{t2}
"""
        code = str(item.get("code", ""))
        yield {
            "question": question,
            "solution": code,
            "gold": code,
        }


def load_mbppplus(
    split: str = "test",
    subset: str = None,
    cache_dir: Optional[str] = None,
) -> Iterable[Dict]:
    ds = load_dataset("evalplus/mbppplus", subset, split=split, cache_dir=cache_dir)
    for item in ds:
        question = f"""Please provide a self-contained Python script that solves the following problem in a markdown code block:\n```python\nYOUR_PYTHON_CODE\n```:
{item["prompt"]}
Your answer will be tested on test cases like:
{item["test_list"][0]}
{item["test_list"][1]}
{item["test_list"][2]}
"""

        answer = str(item["test"])
        gold = answer
        yield {
            "question": question,
            "solution": answer,
            "gold": gold,
        }


def load_humanevalplus(
    split: str = "test",
    subset: str = None,
    cache_dir: Optional[str] = None,
) -> Iterable[Dict]:
    ds = load_dataset("evalplus/humanevalplus", subset, split=split, cache_dir=cache_dir)
    for item in ds:
        question = f"""Please provide a self-contained Python script that solves the following problem in a markdown code block:\n```python\nYOUR_PYTHON_CODE\n```:
{item["prompt"]}
"""
        raw_answer = str(item["test"])
        answer = raw_answer.replace('candidate', item['entry_point'])
        answer += f'\n\ncheck({item["entry_point"]})'
        gold = answer
        yield {
            "question": question,
            "solution": answer,
            "gold": gold,
        }


# --- KodCode / MATH / TriviaQA（Hub 采集）---

def load_kodcode(
    split: str = "train",
    cache_dir: Optional[str] = None,
) -> Iterable[Dict]:
    """
    KodCode/KodCode-V1：合成代码题 + 参考解 + 单测字符串。
    默认 split 一般为 train（以 Hub 实际 splits 为准）。
    """
    ds = load_dataset("KodCode/KodCode-V1", split=split, cache_dir=cache_dir)
    for item in ds:
        q = str(item.get("question", "")).strip()
        sol = item.get("solution") or ""
        test_str = str(item.get("test", ""))
        test_short = test_str if len(test_str) <= 4000 else test_str[:4000] + "\n... [truncated]"
        question = (
            "Please provide a self-contained Python script that solves the following in a markdown code block "
            "(` ```python ` ... ` ``` `).\n\n"
            f"{q}\n\n"
            f"Reference tests (for verification style, do not paste verbatim if instructions forbid):\n{test_short}"
        )
        gold = str(sol)
        yield {
            "question": question,
            "solution": sol,
            "gold": gold,
        }


_MATH_SUBSETS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)


def load_math(
    split: str = "train",
    cache_dir: Optional[str] = None,
) -> Iterable[Dict]:
    """
    EleutherAI/hendrycks_math：按学科 7 个子配置分别加载后顺序展开。
    标准答案从 solution 的 LaTeX 中用 extract_boxed_answer 抽 \\boxed{...}（与 GSM8K 无关，仅格式相同）。
    """
    for sub in _MATH_SUBSETS:
        ds = load_dataset(
            "EleutherAI/hendrycks_math",
            sub,
            split=split,
            cache_dir=cache_dir,
        )
        for item in ds:
            problem = str(item["problem"]).strip()
            solution = str(item.get("solution", "") or "")
            boxed = extract_boxed_answer(solution)
            gold = normalize_answer(boxed) if boxed else None
            yield {
                "question": problem,
                "solution": solution,
                "gold": gold,
            }


def load_triviaqa(
    split: str = "train",
    subset: str = "rc.nocontext",
    cache_dir: Optional[str] = None,
) -> Iterable[Dict]:
    """
    TriviaQA（mandarjoshi/trivia_qa）。subset 示例：
      rc.nocontext — 无文档、仅问题+答案（相对轻量）
      unfiltered.nocontext — 无文档、全量更大
    """
    ds = load_dataset(
        "mandarjoshi/trivia_qa",
        subset,
        split=split,
        cache_dir=cache_dir,
    )
    for item in ds:
        question = str(item["question"]).strip()
        ans = item.get("answer") or {}
        aliases = ans.get("aliases") if isinstance(ans, dict) else None
        if aliases:
            raw = str(aliases[0]).strip()
        else:
            raw = str(ans).strip()
        gold = normalize_answer(raw)
        yield {
            "question": question,
            "solution": raw,
            "gold": gold,
        }


def load_strategyqa(
    split: str = "train",
    cache_dir: Optional[str] = None,
) -> Iterable[Dict]:
    """
    StrategyQA（wics/strategy-qa）：隐式多跳是/否题；gold 为 yes 或 no（normalize_answer 后小写）。
    """
    ds = load_dataset("wics/strategy-qa", split=split, cache_dir=cache_dir)
    for item in ds:
        q = str(item.get("question") or item.get("Question") or "").strip()
        if not q:
            continue
        raw = item.get("answer")
        if isinstance(raw, bool):
            ans_yes = raw
        else:
            s = str(raw).strip().lower()
            ans_yes = s in ("yes", "true", "1")
        gold = normalize_answer("yes" if ans_yes else "no")
        sol = "yes" if ans_yes else "no"
        yield {
            "question": q,
            "solution": sol,
            "gold": gold,
        }


def load_apps(
    split: str = "train",
    cache_dir: Optional[str] = None,
) -> Iterable[Dict]:
    """
    APPS（codeparrot/apps）：编程题。solutions / input_output 在 Hub 上常为 JSON 字符串。
    gold 取第一条参考解字符串，判分与 kodcode 一致（pred 与 gold 拼接执行，见 latent_mas）。
    """
    ds = load_dataset("codeparrot/apps", split=split, cache_dir=cache_dir)
    for item in ds:
        q = str(item["question"]).strip()
        starter = str(item.get("starter_code") or "").strip()
        sols_raw = item.get("solutions", "[]")
        if isinstance(sols_raw, str):
            sols = json.loads(sols_raw)
        else:
            sols = list(sols_raw)
        first_sol = sols[0] if sols else ""
        io_raw = item.get("input_output", "{}")
        if isinstance(io_raw, str):
            try:
                io = json.loads(io_raw)
            except json.JSONDecodeError:
                io = {}
        else:
            io = io_raw or {}
        io_preview = json.dumps(io, ensure_ascii=False)
        if len(io_preview) > 3000:
            io_preview = io_preview[:3000] + "\n... [truncated]"
        head = (
            "Please provide a self-contained Python script that solves the following in a markdown code block.\n\n"
        )
        if starter:
            head += f"Starter code (you may modify):\n```python\n{starter}\n```\n\n"
        question = head + f"Problem:\n{q}\n\ninput_output schema (for I/O style reference):\n{io_preview}"
        gold = str(first_sol)
        yield {
            "question": question,
            "solution": first_sol,
            "gold": gold,
        }


def load_medqa(
    split: Optional[str] = None,
    subset: Optional[str] = None,
    cache_dir: Optional[str] = None,
    *,
    medqa_json: Optional[str] = None,
) -> Iterable[Dict[str, Any]]:
    """
    本地 JSON（与 collect_kv_cluster_data 的 task=medqa 一致）。
    默认读取 ``<LatentMAS>/data/medqa.json``，避免依赖进程当前工作目录（原先 ``./data/medqa.json`` 在从 train/ 等目录启动时会找不到）。

    medqa_json: 可选绝对路径或相对路径；若为相对路径则相对于 **当前工作目录**。
    """
    # qa data from https://github.com/lupantech/AgentFlow/tree/main
    if medqa_json:
        path = Path(medqa_json).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
    else:
        path = _DEFAULT_MEDQA_JSON
    if not path.is_file():
        raise FileNotFoundError(
            f"MedQA 数据文件不存在: {path}\n"
            f"请将 medqa.json 放到 LatentMAS/data/，或传入 medqa_json= 指向该文件。"
        )
    ds = load_dataset("json", data_files=str(path), split="train")
    for item in ds:
        question = item["query"]
        raw_answer = str(item["answer"])

        choice_map = {"0": "A", "1": "B", "2": "C", "3": "D"}
        answer = "a"
        for idx, op in enumerate(item["options"]):
            if raw_answer in op:
                answer = choice_map[str(idx)].lower()
                break

        gold = normalize_answer(answer)

        yield {
            "question": question,
            "solution": answer,
            "gold": gold,
        }

