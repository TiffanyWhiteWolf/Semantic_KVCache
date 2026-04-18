import inspect
import warnings
from typing import Dict, List, Optional, Tuple

from . import default_agents
from models import ModelWrapper, _past_length
from prompts import build_agent_message_sequential_latent_mas, build_agent_message_hierarchical_latent_mas
from utils import extract_gsm8k_answer, normalize_answer, extract_markdown_python_block, run_with_timeout
import torch
import argparse
from vllm import SamplingParams
import pdb

try:
    from transformers.cache_utils import Cache
except ImportError:
    Cache = None


def _clone_attn_tuple(attn: Optional[Tuple[torch.Tensor, ...]]) -> Optional[Tuple[torch.Tensor, ...]]:
    if attn is None:
        return None
    return tuple(t.clone() for t in attn)


def _callable_accepts_kw(fn, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (ValueError, TypeError):
        return False


class LatentMASMethod:
    def __init__(
        self,
        model: ModelWrapper,
        *,
        latent_steps: int = 10,
        judger_max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        generate_bs: int = 1,
        args: argparse.Namespace = None,
    ) -> None:
        self.args = args
        self.model = model
        self.latent_steps = latent_steps
        self.judger_max_new_tokens = judger_max_new_tokens
        self.temperature = temperature  # 为 0 时 ModelWrapper.generate_text_batch 使用 do_sample=False（贪心）
        self.top_p = top_p
        self.generate_bs = max(1, generate_bs)
        self.agents = default_agents()
        self.method_name = 'latent_mas'
        self.vllm_device = args.device 
        self.HF_device = args.device2
        self.latent_only = bool(getattr(args, "latent_only", False)) if args else False
        self.sequential_info_only = bool(getattr(args, "sequential_info_only", False)) if args else False

        if self.latent_only:
            self.sequential_info_only = True

        self.sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=args.max_new_tokens,
        )
        self.task = args.task
        # 递增编号，便于 KV 聚类可视化输出文件名唯一
        self._kv_viz_global_counter = 0

    def _score_item(self, item: Dict, final_text: str, question_idx: int = 0):
        """与主评测循环一致：返回 (pred, ok, error_msg)。"""
        if self.task in ["mbpp", "mbppplus", "humanevalplus", "kodcode", "apps"]:
            pred = extract_markdown_python_block(final_text)
            gold = item.get("gold", "")
            if pred is None:
                ok = False
                error_msg = "python error: No python code block found"
            else:
                python_code_to_exe = pred + "\n" + gold
                ok, error_msg = run_with_timeout(python_code_to_exe, timeout=10)
            print(f"=========================================")
            print(f"Question {question_idx}")
            print(f"error_msg: {error_msg}")
        elif self.task in ["aime2024", "aime2025"]:
            pred = normalize_answer(extract_gsm8k_answer(final_text))
            gold = str(item.get("gold", "")).strip()
            try:
                pred_int = int(pred)
                gold_int = int(gold)
                ok = pred_int == gold_int
                error_msg = None
            except ValueError:
                ok = False
                error_msg = f"Value error in parsing answer. Pred: {pred}, Gold: {gold}"
        elif self.task == "strategyqa":
            boxed = extract_gsm8k_answer(final_text)
            cand = (boxed or "").strip().lower()
            if not cand:
                cand = (final_text or "").strip().lower()
            pred = ""
            if cand in ("yes", "y", "true", "1") or cand.startswith("yes"):
                pred = "yes"
            elif cand in ("no", "n", "false", "0") or cand.startswith("no"):
                pred = "no"
            gold = item.get("gold", "")
            ok = pred == gold if pred else False
            error_msg = None if ok else f"strategyqa pred={pred!r} gold={gold!r}"
        else:
            pred = normalize_answer(extract_gsm8k_answer(final_text))
            gold = item.get("gold", "")
            ok = (pred == gold) if (pred and gold) else False
            error_msg = None
        return pred, ok, error_msg

    def _score_ablation_block(self, item: Dict, ab: Dict, question_idx: int) -> Dict:
        """将单次消融（单 scope）的 Judger 输出与 per_cluster 转为带 correct 的字典。"""
        pred_b, ok_b, err_b = self._score_item(item, ab["baseline_text"], question_idx=question_idx)
        per_cluster_out = []
        for pc in ab["per_cluster"]:
            pr, oc, er = self._score_item(item, pc["text"], question_idx=question_idx)
            row_pc = {
                "cluster_id": pc["cluster_id"],
                "num_tokens_removed": pc["num_tokens_removed"],
                "skipped": pc.get("skipped", False),
                "prediction": pr,
                "correct": oc,
                "error_msg": er,
                "raw_prediction": pc["text"],
            }
            if "token_timesteps_1based" in pc:
                row_pc["token_timesteps_1based"] = pc["token_timesteps_1based"]
            if "judger_gen_seconds" in pc:
                row_pc["judger_gen_seconds"] = pc["judger_gen_seconds"]
            for k in ("k_cosine_mean", "k_cosine_max", "k_attn_mean", "k_attn_max"):
                if k in pc:
                    row_pc[k] = pc[k]
            per_cluster_out.append(row_pc)
        out_ab = {
            "ablation_scope": ab.get("ablation_scope"),
            "segment_ends": ab.get("segment_ends"),
            "clustering_layer": ab["clustering_layer"],
            "slice_start": ab["slice_start"],
            "slice_len": ab["slice_len"],
            "n_clusters_requested": ab["n_clusters_requested"],
            "n_clusters_fitted": ab["n_clusters_fitted"],
            "baseline_prediction": pred_b,
            "baseline_correct": ok_b,
            "baseline_error_msg": err_b,
            "per_cluster": per_cluster_out,
        }
        if "baseline_judger_seconds" in ab:
            out_ab["baseline_judger_seconds"] = ab["baseline_judger_seconds"]
        if "k_cosine_num_layers" in ab:
            out_ab["k_cosine_num_layers"] = ab["k_cosine_num_layers"]
        if "k_cosine_agg" in ab:
            out_ab["k_cosine_agg"] = ab["k_cosine_agg"]
        if "k_cosine_query_source" in ab:
            out_ab["k_cosine_query_source"] = ab["k_cosine_query_source"]
        if "k_attn_num_layers" in ab:
            out_ab["k_attn_num_layers"] = ab["k_attn_num_layers"]
        if "k_attn_agg" in ab:
            out_ab["k_attn_agg"] = ab["k_attn_agg"]
        if "k_attn_query" in ab:
            out_ab["k_attn_query"] = ab["k_attn_query"]
        if "clusters_token_timesteps_1based" in ab:
            out_ab["clusters_token_timesteps_1based"] = ab["clusters_token_timesteps_1based"]
        extra = ab.get("extra_metrics")
        extra_by_id: Dict[int, Dict] = {}
        if extra is not None:
            for er in extra.get("per_cluster", []):
                extra_by_id[int(er["cluster_id"])] = er
            ids_ab = {int(pc["cluster_id"]) for pc in ab["per_cluster"]}
            ids_ex = set(extra_by_id.keys())
            if ids_ab != ids_ex:
                raise AssertionError(
                    f"extra_metrics 与 ablation 的 cluster id 不一致: ablation={ids_ab} extra={ids_ex}"
                )
            out_ab["extra_metrics"] = extra
        for row_pc in per_cluster_out:
            cid = int(row_pc["cluster_id"])
            ex = extra_by_id.get(cid)
            if ex:
                for k in (
                    "mean_entropy",
                    "intra_cluster_consistency_cos",
                    "answer_similarity_cos",
                    "mean_hidden_l2_delta",
                ):
                    if ex.get(k) is not None:
                        row_pc[k] = ex[k]
        return out_ab

    @staticmethod
    def _slice_tensor(tensor: torch.Tensor, tokens_to_keep: int) -> torch.Tensor:
        if tokens_to_keep <= 0:
            return tensor[..., 0:0, :].contiguous()
        keep = min(tokens_to_keep, tensor.shape[-2])
        start = tensor.shape[-2] - keep
        return tensor[..., start:, :].contiguous()

    def _truncate_past(self, past_kv: Optional[Tuple], tokens_to_keep: int) -> Optional[Tuple]:
        if past_kv is None or tokens_to_keep <= 0:
            return None
        if Cache is not None and isinstance(past_kv, Cache):
            legacy = past_kv.to_legacy_cache()
            trimmed_legacy = tuple(
                tuple(self._slice_tensor(t, tokens_to_keep) for t in layer)
                for layer in legacy
            )
            return past_kv.__class__.from_legacy_cache(trimmed_legacy)
        trimmed_layers = []
        for layer in past_kv:
            if isinstance(layer, tuple):
                trimmed_layers.append(tuple(self._slice_tensor(t, tokens_to_keep) for t in layer))
            elif torch.is_tensor(layer):
                trimmed_layers.append(self._slice_tensor(layer, tokens_to_keep))
            else:
                trimmed_layers.append(layer)
        return tuple(trimmed_layers)

    @torch.no_grad()
    def accumulate_kv_until_judger(self, items: List[Dict]) -> Dict:
        """
        仅运行 Planner / Critic / Refiner 累积 KV，并编码 Judger 前缀；不跑 Judger 生成、不做簇消融。
        用于离线采集训练数据（与 run_batch 前半段逻辑一致）。batch 须为 1 条。
        """
        if len(items) != 1:
            raise ValueError("accumulate_kv_until_judger 仅支持 batch_size==1")
        if getattr(self.model, "use_vllm", False):
            raise ValueError("accumulate_kv_until_judger 需要 HuggingFace 路径（不要使用 --use_vllm）")
        if self.latent_steps <= 0:
            raise ValueError("需要 latent_steps>0 以得到 past_key_values")
        if self.sequential_info_only or self.latent_only:
            raise ValueError("请关闭 sequential_info_only / latent_only 以保留完整 KV")

        batch_size = 1
        past_kv: Optional[Tuple] = None
        self._kv_segment_ends = []
        self._kv_query_hidden_critic = None
        self._kv_query_hidden_refiner = None
        self._kv_attn_critic = None
        self._kv_attn_refiner = None
        self._cap_extra_kv_metrics = False
        self._kv_rollout_hidden = None
        self._kv_rollout_entropy = None

        from kv_cluster_viz import get_true_kv_seq_len, maybe_save_kv_cluster_visualization

        latent_agent_idx = 0
        for agent in self.agents:
            if self.args.prompt == "sequential":
                batch_messages = [
                    build_agent_message_sequential_latent_mas(
                        role=agent.role, question=item["question"], context="", method=self.method_name, args=self.args
                    )
                    for item in items
                ]
            elif self.args.prompt == "hierarchical":
                batch_messages = [
                    build_agent_message_hierarchical_latent_mas(
                        role=agent.role, question=item["question"], context="", method=self.method_name, args=self.args
                    )
                    for item in items
                ]
            else:
                raise ValueError(f"未知 prompt: {self.args.prompt}")

            prompts, input_ids, attention_mask, tokens_batch = self.model.prepare_chat_batch(
                batch_messages, add_generation_prompt=True
            )

            if agent.role != "judger":
                prev_past_len = _past_length(past_kv)
                if self.args.think:
                    wrapped_prompts = [f"{prompt}<redacted_thinking>" for prompt in prompts]
                else:
                    wrapped_prompts = prompts
                wrapped_encoded = self.model.tokenizer(
                    wrapped_prompts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
                wrapped_ids = wrapped_encoded["input_ids"].to(self.model.device)
                wrapped_mask = wrapped_encoded["attention_mask"].to(self.model.device)
                _cap_cos = False
                _cap_attn = False
                _need_lh = False
                _rollout_kw: Dict = {}
                if _callable_accepts_kw(self.model.generate_latent_batch, "need_rollout_metrics"):
                    _rollout_kw["need_rollout_metrics"] = False
                if _need_lh:
                    past_kv, _lh_agent = self.model.generate_latent_batch(
                        wrapped_ids,
                        attention_mask=wrapped_mask,
                        latent_steps=self.latent_steps,
                        past_key_values=past_kv,
                        return_last_hidden=True,
                        need_attentions=_cap_attn,
                        **_rollout_kw,
                    )
                    if agent.name == "Critic":
                        self._kv_query_hidden_critic = _lh_agent[0].detach()
                    if agent.name == "Refiner":
                        self._kv_query_hidden_refiner = _lh_agent[0].detach()
                else:
                    past_kv = self.model.generate_latent_batch(
                        wrapped_ids,
                        attention_mask=wrapped_mask,
                        latent_steps=self.latent_steps,
                        past_key_values=past_kv,
                        need_attentions=_cap_attn,
                        **_rollout_kw,
                    )
                if getattr(self.args, "kv_cluster_viz", False) and latent_agent_idx < 3:
                    _cap = get_true_kv_seq_len(past_kv)
                    for b in range(batch_size):
                        p = maybe_save_kv_cluster_visualization(
                            past_kv=past_kv,
                            batch_idx=b,
                            agent_name=agent.name,
                            latent_agent_idx=latent_agent_idx,
                            latent_steps=self.latent_steps,
                            args=self.args,
                            out_counter=self._kv_viz_global_counter,
                            n_iter=int(getattr(self.args, "kv_cluster_niter", 20)),
                            layer_idx=int(getattr(self.args, "kv_cluster_layer", -1)),
                            seq_len_cap=_cap,
                        )
                        if p is not None:
                            self._kv_viz_global_counter += 1
                if self.sequential_info_only or self.latent_only:
                    new_past_len = _past_length(past_kv)
                    tokens_added = new_past_len - prev_past_len
                    tokens_to_keep = self.latent_steps if self.latent_only else tokens_added
                    past_kv = self._truncate_past(past_kv, tokens_to_keep)
                self._kv_segment_ends.append(get_true_kv_seq_len(past_kv))
                latent_agent_idx += 1
            else:
                past_for_decoding = past_kv if self.latent_steps > 0 else None
                if self.args.think:
                    judger_prompts = [f"{prompt}<redacted_thinking>" for prompt in prompts]
                else:
                    judger_prompts = prompts
                judger_encoded = self.model.tokenizer(
                    judger_prompts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
                judger_ids = judger_encoded["input_ids"].to(self.model.device)
                judger_mask = judger_encoded["attention_mask"].to(self.model.device)
                if len(self._kv_segment_ends) != 3:
                    raise ValueError(
                        f"accumulate_kv_until_judger 需要 3 个 agent 段边界，当前 len={len(self._kv_segment_ends)}"
                    )
                seg = (self._kv_segment_ends[0], self._kv_segment_ends[1], self._kv_segment_ends[2])
                return {
                    "past_kv": past_for_decoding,
                    "segment_ends": seg,
                    "judger_ids": judger_ids,
                    "judger_mask": judger_mask,
                    "judger_prompts": judger_prompts,
                }
        raise RuntimeError("未到达 Judger（agents 配置异常）")

    @torch.no_grad()
    def accumulate_kv_until_judger_with_attentions(
        self,
        items: List[Dict],
        *,
        attn_agent_name: str = "Refiner",
    ) -> Dict:
        """
        与 accumulate_kv_until_judger 相同，但在指定非 judger agent（Critic 或 Refiner）的 latent 前向中
        need_attentions=True，并在该 agent 结束后将 model._last_latent_step_attentions 克隆到
        attentions_last_step（最后一格 latent 步）。

        若 args.latent_attn_aggregate_steps=N>1 且模型支持 generate_latent_batch(latent_attn_aggregate_steps=…)，
        则额外在 latent 循环内收集最后 min(N, latent_steps) 步的 attentions，克隆到 attentions_latent_steps，
        供对最后 N 个 latent 步的注意力取平均后再算簇分数。
        """
        if len(items) != 1:
            raise ValueError("accumulate_kv_until_judger_with_attentions 仅支持 batch_size==1")
        if getattr(self.model, "use_vllm", False):
            raise ValueError("需要 HuggingFace 路径（不要使用 --use_vllm）")
        if self.latent_steps <= 0:
            raise ValueError("需要 latent_steps>0 以得到 past_key_values")
        if self.sequential_info_only or self.latent_only:
            raise ValueError("请关闭 sequential_info_only / latent_only 以保留完整 KV")

        batch_size = 1
        past_kv: Optional[Tuple] = None
        self._kv_segment_ends = []
        self._kv_query_hidden_critic = None
        self._kv_query_hidden_refiner = None
        self._kv_attn_critic = None
        self._kv_attn_refiner = None
        self._cap_extra_kv_metrics = False
        self._kv_rollout_hidden = None
        self._kv_rollout_entropy = None

        from kv_cluster_viz import get_true_kv_seq_len, maybe_save_kv_cluster_visualization

        latent_agent_idx = 0
        captured_attentions: Optional[Tuple[torch.Tensor, ...]] = None
        captured_attentions_latent_steps: Optional[List[Tuple[torch.Tensor, ...]]] = None
        _latent_attn_n = max(1, int(getattr(self.args, "latent_attn_aggregate_steps", 1)))
        for agent in self.agents:
            if self.args.prompt == "sequential":
                batch_messages = [
                    build_agent_message_sequential_latent_mas(
                        role=agent.role, question=item["question"], context="", method=self.method_name, args=self.args
                    )
                    for item in items
                ]
            elif self.args.prompt == "hierarchical":
                batch_messages = [
                    build_agent_message_hierarchical_latent_mas(
                        role=agent.role, question=item["question"], context="", method=self.method_name, args=self.args
                    )
                    for item in items
                ]
            else:
                raise ValueError(f"未知 prompt: {self.args.prompt}")

            prompts, input_ids, attention_mask, tokens_batch = self.model.prepare_chat_batch(
                batch_messages, add_generation_prompt=True
            )

            if agent.role != "judger":
                prev_past_len = _past_length(past_kv)
                if self.args.think:
                    wrapped_prompts = [f"{prompt}<think>" for prompt in prompts]
                else:
                    wrapped_prompts = prompts
                wrapped_encoded = self.model.tokenizer(
                    wrapped_prompts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
                wrapped_ids = wrapped_encoded["input_ids"].to(self.model.device)
                wrapped_mask = wrapped_encoded["attention_mask"].to(self.model.device)
                _cap_attn = agent.name == attn_agent_name
                _need_lh = False
                _rollout_kw: Dict = {}
                if _callable_accepts_kw(self.model.generate_latent_batch, "need_rollout_metrics"):
                    _rollout_kw["need_rollout_metrics"] = False
                _agg_kw: Dict = {}
                if _cap_attn and _callable_accepts_kw(self.model.generate_latent_batch, "latent_attn_aggregate_steps"):
                    _agg_kw["latent_attn_aggregate_steps"] = _latent_attn_n
                if _need_lh:
                    past_kv, _lh_agent = self.model.generate_latent_batch(
                        wrapped_ids,
                        attention_mask=wrapped_mask,
                        latent_steps=self.latent_steps,
                        past_key_values=past_kv,
                        return_last_hidden=True,
                        need_attentions=_cap_attn,
                        **_rollout_kw,
                        **_agg_kw,
                    )
                    if agent.name == "Critic":
                        self._kv_query_hidden_critic = _lh_agent[0].detach()
                    if agent.name == "Refiner":
                        self._kv_query_hidden_refiner = _lh_agent[0].detach()
                else:
                    past_kv = self.model.generate_latent_batch(
                        wrapped_ids,
                        attention_mask=wrapped_mask,
                        latent_steps=self.latent_steps,
                        past_key_values=past_kv,
                        need_attentions=_cap_attn,
                        **_rollout_kw,
                        **_agg_kw,
                    )
                if _cap_attn:
                    captured_attentions = _clone_attn_tuple(
                        getattr(self.model, "_last_latent_step_attentions", None)
                    )
                    hist = getattr(self.model, "_last_latent_attentions_latent_steps", None)
                    if _latent_attn_n > 1 and hist:
                        captured_attentions_latent_steps = [
                            tuple(layer.clone() for layer in step) for step in hist
                        ]
                if getattr(self.args, "kv_cluster_viz", False) and latent_agent_idx < 3:
                    _cap = get_true_kv_seq_len(past_kv)
                    for b in range(batch_size):
                        p = maybe_save_kv_cluster_visualization(
                            past_kv=past_kv,
                            batch_idx=b,
                            agent_name=agent.name,
                            latent_agent_idx=latent_agent_idx,
                            latent_steps=self.latent_steps,
                            args=self.args,
                            out_counter=self._kv_viz_global_counter,
                            n_iter=int(getattr(self.args, "kv_cluster_niter", 20)),
                            layer_idx=int(getattr(self.args, "kv_cluster_layer", -1)),
                            seq_len_cap=_cap,
                        )
                        if p is not None:
                            self._kv_viz_global_counter += 1
                if self.sequential_info_only or self.latent_only:
                    new_past_len = _past_length(past_kv)
                    tokens_added = new_past_len - prev_past_len
                    tokens_to_keep = self.latent_steps if self.latent_only else tokens_added
                    past_kv = self._truncate_past(past_kv, tokens_to_keep)
                self._kv_segment_ends.append(get_true_kv_seq_len(past_kv))
                latent_agent_idx += 1
            else:
                past_for_decoding = past_kv if self.latent_steps > 0 else None
                if self.args.think:
                    judger_prompts = [f"{prompt}<think>" for prompt in prompts]
                else:
                    judger_prompts = prompts
                judger_encoded = self.model.tokenizer(
                    judger_prompts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
                judger_ids = judger_encoded["input_ids"].to(self.model.device)
                judger_mask = judger_encoded["attention_mask"].to(self.model.device)
                if len(self._kv_segment_ends) != 3:
                    raise ValueError(
                        f"accumulate_kv_until_judger_with_attentions 需要 3 个 agent 段边界，当前 len={len(self._kv_segment_ends)}"
                    )
                seg = (self._kv_segment_ends[0], self._kv_segment_ends[1], self._kv_segment_ends[2])
                return {
                    "past_kv": past_for_decoding,
                    "segment_ends": seg,
                    "judger_ids": judger_ids,
                    "judger_mask": judger_mask,
                    "judger_prompts": judger_prompts,
                    "attentions_last_step": captured_attentions,
                    "attentions_latent_steps": captured_attentions_latent_steps,
                }
        raise RuntimeError("未到达 Judger（agents 配置异常）")

    @torch.no_grad()
    def run_batch(self, items: List[Dict]) -> List[Dict]:
        if len(items) > self.generate_bs:
            raise ValueError("Batch size exceeds configured generate_bs")

        batch_size = len(items)
        past_kv: Optional[Tuple] = None
        agent_traces: List[List[Dict]] = [[] for _ in range(batch_size)]
        final_texts = ["" for _ in range(batch_size)]
        self._kv_ablation_for_results: Optional[Dict] = None
        # 每个非 judger agent 跑完后（含 truncate）的累积序列长度，用于 critic/refiner 段内消融
        self._kv_segment_ends: List[int] = []
        # kv_cluster_cosine_sim：Critic / Refiner 各自 latent 推理结束时的最后一层 hidden（用于与簇内 K 的余弦）
        self._kv_query_hidden_critic: Optional[torch.Tensor] = None
        self._kv_query_hidden_refiner: Optional[torch.Tensor] = None
        self._kv_attn_critic: Optional[Tuple[torch.Tensor, ...]] = None
        self._kv_attn_refiner: Optional[Tuple[torch.Tensor, ...]] = None
        self._cap_extra_kv_metrics = bool(
            getattr(self.args, "kv_cluster_extra_metrics", False)
        ) and getattr(self.args, "kv_cluster_ablation", False)
        self._kv_rollout_hidden: Optional[torch.Tensor] = None
        self._kv_rollout_entropy: Optional[torch.Tensor] = None

        latent_agent_idx = 0
        for agent in self.agents:

            if self.args.prompt == "sequential":
                batch_messages = [
                    build_agent_message_sequential_latent_mas(role=agent.role, question=item["question"], context="", method=self.method_name, args=self.args)
                    for item in items
                ]
            elif self.args.prompt == "hierarchical":
                batch_messages = [
                    build_agent_message_hierarchical_latent_mas(role=agent.role, question=item["question"], context="", method=self.method_name, args=self.args)
                    for item in items
                ]


            prompts, input_ids, attention_mask, tokens_batch = self.model.prepare_chat_batch(
                batch_messages, add_generation_prompt=True
            )

            if agent.role != "judger":
                prev_past_len = _past_length(past_kv)

                if self.args.think:
                        wrapped_prompts = [f"{prompt}<think>" for prompt in prompts]
                else: 
                    wrapped_prompts = prompts

                wrapped_encoded = self.model.tokenizer(
                    wrapped_prompts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
                wrapped_ids = wrapped_encoded["input_ids"].to(self.model.device)
                wrapped_mask = wrapped_encoded["attention_mask"].to(self.model.device)
                wrapped_tokens_batch: List[List[str]] = []
                for ids_row, mask_row in zip(wrapped_ids, wrapped_mask):
                    active_ids = ids_row[mask_row.bool()].tolist()
                    wrapped_tokens_batch.append(self.model.tokenizer.convert_ids_to_tokens(active_ids))

                _cap_cos = (
                    getattr(self.args, "kv_cluster_cosine_sim", False)
                    and getattr(self.args, "kv_cluster_ablation", False)
                )
                _cap_attn = (
                    getattr(self.args, "kv_cluster_attn_score", False)
                    and getattr(self.args, "kv_cluster_ablation", False)
                )
                _need_lh = _cap_cos or self._cap_extra_kv_metrics
                _rollout_kw: Dict = {}
                if _callable_accepts_kw(self.model.generate_latent_batch, "need_rollout_metrics"):
                    _rollout_kw["need_rollout_metrics"] = self._cap_extra_kv_metrics
                elif self._cap_extra_kv_metrics:
                    warnings.warn(
                        "ModelWrapper.generate_latent_batch 无 need_rollout_metrics 参数；"
                        "kv_cluster_extra_metrics 轨迹指标将不可用。请将 models.py 与仓库同步。",
                        UserWarning,
                        stacklevel=2,
                    )
                if _need_lh:
                    past_kv, _lh_agent = self.model.generate_latent_batch(
                        wrapped_ids,
                        attention_mask=wrapped_mask,
                        latent_steps=self.latent_steps,
                        past_key_values=past_kv,
                        return_last_hidden=True,
                        need_attentions=_cap_attn,
                        **_rollout_kw,
                    )
                    if agent.name == "Critic":
                        self._kv_query_hidden_critic = _lh_agent[0].detach()
                    if agent.name == "Refiner":
                        self._kv_query_hidden_refiner = _lh_agent[0].detach()
                else:
                    past_kv = self.model.generate_latent_batch(
                        wrapped_ids,
                        attention_mask=wrapped_mask,
                        latent_steps=self.latent_steps,
                        past_key_values=past_kv,
                        need_attentions=_cap_attn,
                        **_rollout_kw,
                    )
                if _cap_attn:
                    attn_tuple = _clone_attn_tuple(
                        getattr(self.model, "_last_latent_step_attentions", None)
                    )
                    if agent.name == "Critic":
                        self._kv_attn_critic = attn_tuple
                    if agent.name == "Refiner":
                        self._kv_attn_refiner = attn_tuple
                from kv_cluster_viz import get_true_kv_seq_len, maybe_save_kv_cluster_visualization

                if getattr(self.args, "kv_cluster_viz", False) and latent_agent_idx < 3:
                    _cap = get_true_kv_seq_len(past_kv)
                    for b in range(batch_size):
                        p = maybe_save_kv_cluster_visualization(
                            past_kv=past_kv,
                            batch_idx=b,
                            agent_name=agent.name,
                            latent_agent_idx=latent_agent_idx,
                            latent_steps=self.latent_steps,
                            args=self.args,
                            out_counter=self._kv_viz_global_counter,
                            n_iter=int(getattr(self.args, "kv_cluster_niter", 20)),
                            layer_idx=int(getattr(self.args, "kv_cluster_layer", -1)),
                            seq_len_cap=_cap,
                        )
                        if p is not None:
                            self._kv_viz_global_counter += 1
                if self.sequential_info_only or self.latent_only:
                    new_past_len = _past_length(past_kv)
                    tokens_added = new_past_len - prev_past_len
                    tokens_to_keep = self.latent_steps if self.latent_only else tokens_added
                    past_kv = self._truncate_past(past_kv, tokens_to_keep)

                # 与 ablation 中 get_true_kv_seq_len 一致（各层规范后 min(S)），避免 segment_ends 与 prune 坐标系错位
                self._kv_segment_ends.append(get_true_kv_seq_len(past_kv))

                if self._cap_extra_kv_metrics:
                    h_r = getattr(self.model, "_last_rollout_hidden_last", None)
                    e_r = getattr(self.model, "_last_rollout_entropy_per_pos", None)
                    if h_r is not None and e_r is not None:
                        hb = h_r[0].detach().cpu()
                        ec = e_r.detach().cpu().flatten()
                        if self._kv_rollout_hidden is None:
                            self._kv_rollout_hidden = hb
                            self._kv_rollout_entropy = ec
                        else:
                            self._kv_rollout_hidden = torch.cat([self._kv_rollout_hidden, hb], dim=0)
                            self._kv_rollout_entropy = torch.cat([self._kv_rollout_entropy, ec], dim=0)

                for idx in range(batch_size):
                    mask = wrapped_mask[idx].bool()
                    trimmed_ids = wrapped_ids[idx][mask].to("cpu").tolist()
                    agent_traces[idx].append(
                        {
                            "name": agent.name,
                            "role": agent.role,
                            "input": wrapped_prompts[idx],
                            "input_ids": trimmed_ids,
                            "input_tokens": wrapped_tokens_batch[idx],
                            "latent_steps": self.latent_steps,
                            "output": "",
                        }
                    )
                latent_agent_idx += 1
            else:

                past_for_decoding = past_kv if self.latent_steps > 0 else None

                if self.args.think:
                        judger_prompts = [f"{prompt}<think>" for prompt in prompts]
                else: 
                    judger_prompts = prompts
                
                judger_encoded = self.model.tokenizer(
                    judger_prompts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
                judger_ids = judger_encoded["input_ids"].to(self.model.device)
                judger_mask = judger_encoded["attention_mask"].to(self.model.device)
                judger_tokens_batch: List[List[str]] = []
                for ids_row, mask_row in zip(judger_ids, judger_mask):
                    active_ids = ids_row[mask_row.bool()].tolist()
                    judger_tokens_batch.append(self.model.tokenizer.convert_ids_to_tokens(active_ids))
                if getattr(self.args, "kv_cluster_ablation", False):
                    if batch_size != 1:
                        raise ValueError("kv_cluster_ablation 需要 generate_bs=1 且 batch 内仅 1 条样本")
                    if getattr(self.model, "use_vllm", False):
                        raise ValueError("kv_cluster_ablation 当前仅支持 HuggingFace 路径（不要使用 --use_vllm）")
                    if past_for_decoding is None:
                        raise ValueError("kv_cluster_ablation 需要 latent_steps>0 以得到 past_key_values")
                    if self.sequential_info_only or self.latent_only:
                        raise ValueError(
                            "kv_cluster_ablation 需要完整累积 Planner/Critic/Refiner 的 KV，"
                            "请勿开启 sequential_info_only / latent_only"
                        )
                    if len(self._kv_segment_ends) != 3:
                        raise ValueError(
                            f"kv_cluster_ablation 需要 3 个 agent 的段边界，当前 len={len(self._kv_segment_ends)}"
                        )
                    scope = getattr(self.args, "kv_cluster_ablation_scope", "refiner")
                    seg = (self._kv_segment_ends[0], self._kv_segment_ends[1], self._kv_segment_ends[2])
                    from kv_cluster_ablation import (
                        run_kv_cluster_ablation_both,
                        run_kv_cluster_ablation_judger,
                    )

                    if getattr(self.args, "kv_cluster_attn_score", False):
                        if not _callable_accepts_kw(run_kv_cluster_ablation_judger, "attentions_last_step"):
                            raise ValueError(
                                "当前 kv_cluster_ablation.run_kv_cluster_ablation_judger 缺少参数 attentions_last_step。"
                                "请同步更新服务器上的 kv_cluster_ablation.py（与 latent_mas 配套版本）。"
                            )
                        if scope == "both" and not _callable_accepts_kw(
                            run_kv_cluster_ablation_both, "attentions_last_step_refiner"
                        ):
                            raise ValueError(
                                "当前 kv_cluster_ablation.run_kv_cluster_ablation_both 缺少 attentions_last_step_*。"
                                "请同步更新服务器上的 kv_cluster_ablation.py。"
                            )

                    if scope == "both":
                        ab = run_kv_cluster_ablation_both(
                            self.model,
                            judger_ids,
                            judger_mask,
                            past_for_decoding,
                            latent_steps=self.latent_steps,
                            args=self.args,
                            max_new_tokens=self.judger_max_new_tokens,
                            temperature=self.temperature,
                            top_p=self.top_p,
                            segment_ends=seg,
                            query_hidden_refiner=self._kv_query_hidden_refiner,
                            query_hidden_critic=self._kv_query_hidden_critic,
                            attentions_last_step_refiner=self._kv_attn_refiner,
                            attentions_last_step_critic=self._kv_attn_critic,
                        )
                        generated_batch = [ab["refiner"]["baseline_text"]]
                    else:
                        qh = None
                        if getattr(self.args, "kv_cluster_cosine_sim", False):
                            if scope == "refiner":
                                qh = self._kv_query_hidden_refiner
                            elif scope == "critic":
                                qh = self._kv_query_hidden_critic
                        attn_one = None
                        if getattr(self.args, "kv_cluster_attn_score", False):
                            if scope == "refiner":
                                attn_one = self._kv_attn_refiner
                            elif scope == "critic":
                                attn_one = self._kv_attn_critic
                        ab = run_kv_cluster_ablation_judger(
                            self.model,
                            judger_ids,
                            judger_mask,
                            past_for_decoding,
                            latent_steps=self.latent_steps,
                            args=self.args,
                            max_new_tokens=self.judger_max_new_tokens,
                            temperature=self.temperature,
                            top_p=self.top_p,
                            ablation_scope=scope,
                            segment_ends=seg,
                            query_hidden=qh,
                            attentions_last_step=attn_one,
                        )
                        generated_batch = [ab["baseline_text"]]
                    if self._cap_extra_kv_metrics:
                        from kv_cluster_extra_metrics import compute_kv_cluster_metrics
                        from kv_cluster_viz import get_true_kv_seq_len as _gtsl_kv

                        seq_len_k = int(_gtsl_kv(past_for_decoding))
                        Hr = self._kv_rollout_hidden
                        Er = self._kv_rollout_entropy
                        if Hr is not None and Er is not None:
                            if int(Hr.shape[0]) != seq_len_k or int(Er.numel()) != seq_len_k:
                                warnings.warn(
                                    f"[kv_cluster_extra_metrics] 真实 rollout 轨迹长度 H={Hr.shape[0]} E={Er.numel()} "
                                    f"与 seq_len={seq_len_k} 不一致，熵与 Δ 将跳过。",
                                    UserWarning,
                                    stacklevel=2,
                                )
                                Hr, Er = None, None
                        else:
                            Hr, Er = None, None
                        n_cl = int(getattr(self.args, "kv_cluster_n", 8))
                        n_it = int(getattr(self.args, "kv_cluster_niter", 20))
                        ly = int(getattr(self.args, "kv_cluster_layer", -1))
                        sd = int(getattr(self.args, "seed", 42))
                        if scope == "both":
                            ab["refiner"]["extra_metrics"] = compute_kv_cluster_metrics(
                                past_kv=past_for_decoding,
                                model=self.model.model,
                                segment_ends=seg,
                                latent_steps=self.latent_steps,
                                ablation_scope="refiner",
                                n_clusters=n_cl,
                                n_iter=n_it,
                                seed=sd,
                                layer_idx=ly,
                                last_hidden=self._kv_query_hidden_refiner,
                                rollout_hidden_last=Hr,
                                entropy_per_pos_global=Er,
                                answer_ref="last_hidden_k",
                            )
                            ab["critic"]["extra_metrics"] = compute_kv_cluster_metrics(
                                past_kv=past_for_decoding,
                                model=self.model.model,
                                segment_ends=seg,
                                latent_steps=self.latent_steps,
                                ablation_scope="critic",
                                n_clusters=n_cl,
                                n_iter=n_it,
                                seed=sd,
                                layer_idx=ly,
                                last_hidden=self._kv_query_hidden_critic,
                                rollout_hidden_last=Hr,
                                entropy_per_pos_global=Er,
                                answer_ref="last_hidden_k",
                            )
                        else:
                            lh_ex = (
                                self._kv_query_hidden_refiner
                                if scope == "refiner"
                                else self._kv_query_hidden_critic
                            )
                            ab["extra_metrics"] = compute_kv_cluster_metrics(
                                past_kv=past_for_decoding,
                                model=self.model.model,
                                segment_ends=seg,
                                latent_steps=self.latent_steps,
                                ablation_scope=scope,
                                n_clusters=n_cl,
                                n_iter=n_it,
                                seed=sd,
                                layer_idx=ly,
                                last_hidden=lh_ex,
                                rollout_hidden_last=Hr,
                                entropy_per_pos_global=Er,
                                answer_ref="last_hidden_k",
                            )
                    self._kv_ablation_for_results = ab
                else:
                    generated_batch, _ = self.model.generate_text_batch(
                        judger_ids,
                        judger_mask,
                        max_new_tokens=self.judger_max_new_tokens,
                        temperature=self.temperature,
                        top_p=self.top_p,
                        past_key_values=past_for_decoding,
                    )
                    self._kv_ablation_for_results = None
                for idx in range(batch_size):
                    final_text = generated_batch[idx].strip()
                    final_texts[idx] = final_text
                    mask = judger_mask[idx].bool()
                    trimmed_ids = judger_ids[idx][mask].to("cpu").tolist()
                    agent_traces[idx].append(
                        {
                            "name": agent.name,
                            "role": agent.role,
                            "input": judger_prompts[idx],
                            "input_ids": trimmed_ids,
                            "input_tokens": judger_tokens_batch[idx],
                            "output": final_text,
                        }
                    )

        results: List[Dict] = []
        for idx, item in enumerate(items):
            final_text = final_texts[idx]
            pred, ok, error_msg = self._score_item(item, final_text, question_idx=idx)
            gold = item.get("gold", "")
            row = {
                "question": item["question"],
                "gold": gold,
                "solution": item["solution"],
                "prediction": pred,
                "raw_prediction": final_text,
                "agents": agent_traces[idx],
                "correct": ok,
            }
            if getattr(self.args, "kv_cluster_ablation", False) and self._kv_ablation_for_results is not None:
                ab = self._kv_ablation_for_results
                if ab.get("ablation_mode") == "both":
                    row["kv_cluster_ablation"] = {
                        "ablation_mode": "both",
                        "refiner": self._score_ablation_block(item, ab["refiner"], idx),
                        "critic": self._score_ablation_block(item, ab["critic"], idx),
                    }
                    br = row["kv_cluster_ablation"]["refiner"]
                    bc = row["kv_cluster_ablation"]["critic"]
                    print(
                        "[kv_cluster_ablation both] refiner baseline_correct=",
                        br["baseline_correct"],
                        " per_cluster",
                        [x["correct"] for x in br["per_cluster"]],
                        " | critic baseline_correct=",
                        bc["baseline_correct"],
                        " per_cluster",
                        [x["correct"] for x in bc["per_cluster"]],
                    )
                    if any("k_attn_mean" in x for x in br["per_cluster"]):
                        print(
                            "  [k_attn refiner] mean:",
                            [x.get("k_attn_mean") for x in br["per_cluster"]],
                            " max:",
                            [x.get("k_attn_max") for x in br["per_cluster"]],
                        )
                    elif any("k_cosine_mean" in x for x in br["per_cluster"]):
                        print(
                            "  [k_cosine refiner] mean:",
                            [x.get("k_cosine_mean") for x in br["per_cluster"]],
                            " max:",
                            [x.get("k_cosine_max") for x in br["per_cluster"]],
                        )
                    if any("k_attn_mean" in x for x in bc["per_cluster"]):
                        print(
                            "  [k_attn critic] mean:",
                            [x.get("k_attn_mean") for x in bc["per_cluster"]],
                            " max:",
                            [x.get("k_attn_max") for x in bc["per_cluster"]],
                        )
                    elif any("k_cosine_mean" in x for x in bc["per_cluster"]):
                        print(
                            "  [k_cosine critic] mean:",
                            [x.get("k_cosine_mean") for x in bc["per_cluster"]],
                            " max:",
                            [x.get("k_cosine_max") for x in bc["per_cluster"]],
                        )
                    if br.get("clusters_token_timesteps_1based") is not None:
                        print(
                            "  [clusters token timesteps 1-based global KV index] refiner:",
                            br["clusters_token_timesteps_1based"],
                        )
                    if bc.get("clusters_token_timesteps_1based") is not None:
                        print(
                            "  [clusters token timesteps 1-based global KV index] critic:",
                            bc["clusters_token_timesteps_1based"],
                        )
                    if br.get("extra_metrics"):
                        _em = br["extra_metrics"]
                        _pc = _em.get("per_cluster", [])
                        print(
                            "  [extra_metrics refiner] trajectory_metrics=",
                            _em.get("trajectory_metrics"),
                            "mean_entropy",
                            [x.get("mean_entropy") for x in _pc],
                            "consistency_cos",
                            [x.get("intra_cluster_consistency_cos") for x in _pc],
                            "answer_sim(last_hidden→K)",
                            [x.get("answer_similarity_cos") for x in _pc],
                            "mean_hidden_l2_delta",
                            [x.get("mean_hidden_l2_delta") for x in _pc],
                        )
                    if bc.get("extra_metrics"):
                        _em = bc["extra_metrics"]
                        _pc = _em.get("per_cluster", [])
                        print(
                            "  [extra_metrics critic] trajectory_metrics=",
                            _em.get("trajectory_metrics"),
                            "mean_entropy",
                            [x.get("mean_entropy") for x in _pc],
                            "consistency_cos",
                            [x.get("intra_cluster_consistency_cos") for x in _pc],
                            "answer_sim(last_hidden→K)",
                            [x.get("answer_similarity_cos") for x in _pc],
                            "mean_hidden_l2_delta",
                            [x.get("mean_hidden_l2_delta") for x in _pc],
                        )
                else:
                    row["kv_cluster_ablation"] = self._score_ablation_block(item, ab, idx)
                    blk = row["kv_cluster_ablation"]
                    print(
                        "[kv_cluster_ablation]",
                        blk.get("ablation_scope"),
                        "baseline_correct=",
                        blk["baseline_correct"],
                        " | per_cluster correct:",
                        [x["correct"] for x in blk["per_cluster"]],
                    )
                    if any("k_attn_mean" in x for x in blk["per_cluster"]):
                        print(
                            "  [k_attn] mean:",
                            [x.get("k_attn_mean") for x in blk["per_cluster"]],
                            " max:",
                            [x.get("k_attn_max") for x in blk["per_cluster"]],
                        )
                    elif any("k_cosine_mean" in x for x in blk["per_cluster"]):
                        print(
                            "  [k_cosine] mean:",
                            [x.get("k_cosine_mean") for x in blk["per_cluster"]],
                            " max:",
                            [x.get("k_cosine_max") for x in blk["per_cluster"]],
                        )
                    if blk.get("clusters_token_timesteps_1based") is not None:
                        print(
                            "  [clusters token timesteps 1-based global KV index]",
                            blk["clusters_token_timesteps_1based"],
                        )
                    if blk.get("extra_metrics"):
                        _em = blk["extra_metrics"]
                        _pc = _em.get("per_cluster", [])
                        print(
                            "  [extra_metrics] trajectory_metrics=",
                            _em.get("trajectory_metrics"),
                            "mean_entropy",
                            [x.get("mean_entropy") for x in _pc],
                            "consistency_cos",
                            [x.get("intra_cluster_consistency_cos") for x in _pc],
                            "answer_sim(last_hidden→K)",
                            [x.get("answer_similarity_cos") for x in _pc],
                            "mean_hidden_l2_delta",
                            [x.get("mean_hidden_l2_delta") for x in _pc],
                        )
            results.append(row)
        return results
    
    def run_batch_vllm(self, items: List[Dict]) -> List[Dict]:
        if len(items) > self.generate_bs:
            raise ValueError("Batch size exceeds configured generate_bs")

        batch_size = len(items)
        past_kv: Optional[Tuple] = None
        agent_traces: List[List[Dict]] = [[] for _ in range(batch_size)]
        final_texts = ["" for _ in range(batch_size)]

        embedding_record = []
        latent_agent_idx = 0
        for agent in self.agents:
            
            if self.args.prompt == "sequential":
                batch_messages = [
                    build_agent_message_sequential_latent_mas(role=agent.role, question=item["question"], context="", method=self.method_name, args=self.args)
                    for item in items
                ]
            elif self.args.prompt == "hierarchical":
                batch_messages = [
                    build_agent_message_hierarchical_latent_mas(role=agent.role, question=item["question"], context="", method=self.method_name, args=self.args)
                    for item in items
                ]
                
            prompts, input_ids, attention_mask, tokens_batch = self.model.prepare_chat_batch(
                batch_messages, add_generation_prompt=True
            )

            if agent.role != "judger":
                prev_past_len = _past_length(past_kv)

                # to wrap all latent thoughts from previous agents
                if self.args.think:
                        wrapped_prompts = [f"{prompt}<think>" for prompt in prompts]
                else: 
                    wrapped_prompts = prompts

                wrapped_encoded = self.model.tokenizer(
                    wrapped_prompts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
                wrapped_ids = wrapped_encoded["input_ids"].to(self.model.HF_device)
                wrapped_mask = wrapped_encoded["attention_mask"].to(self.model.HF_device)
                wrapped_tokens_batch: List[List[str]] = []
                for ids_row, mask_row in zip(wrapped_ids, wrapped_mask):
                    active_ids = ids_row[mask_row.bool()].tolist()
                    wrapped_tokens_batch.append(self.model.tokenizer.convert_ids_to_tokens(active_ids))

                past_kv, previous_hidden_embedding = self.model.generate_latent_batch_hidden_state(
                    wrapped_ids,
                    attention_mask=wrapped_mask,
                    latent_steps=self.latent_steps,
                    past_key_values=past_kv,
                )
                from kv_cluster_viz import get_true_kv_seq_len, maybe_save_kv_cluster_visualization

                if getattr(self.args, "kv_cluster_viz", False) and latent_agent_idx < 3:
                    _cap = get_true_kv_seq_len(past_kv)
                    for b in range(batch_size):
                        p = maybe_save_kv_cluster_visualization(
                            past_kv=past_kv,
                            batch_idx=b,
                            agent_name=agent.name,
                            latent_agent_idx=latent_agent_idx,
                            latent_steps=self.latent_steps,
                            args=self.args,
                            out_counter=self._kv_viz_global_counter,
                            n_iter=int(getattr(self.args, "kv_cluster_niter", 20)),
                            layer_idx=int(getattr(self.args, "kv_cluster_layer", -1)),
                            seq_len_cap=_cap,
                        )
                        if p is not None:
                            self._kv_viz_global_counter += 1
                if self.sequential_info_only or self.latent_only:
                    new_past_len = _past_length(past_kv)
                    tokens_added = new_past_len - prev_past_len
                    tokens_to_keep = self.latent_steps if self.latent_only else tokens_added
                    past_kv = self._truncate_past(past_kv, tokens_to_keep)

                if self.latent_only:
                    if self.latent_steps > 0:
                        previous_hidden_embedding = previous_hidden_embedding[:, -self.latent_steps:, :]
                    else:
                        previous_hidden_embedding = previous_hidden_embedding[:, 0:0, :]

                embedding_record.append(previous_hidden_embedding)

                if self.sequential_info_only or self.latent_only:
                    embedding_record = embedding_record[-1:]
                
                for idx in range(batch_size):
                    mask = wrapped_mask[idx].bool()
                    trimmed_ids = wrapped_ids[idx][mask].to("cpu").tolist()
                    agent_traces[idx].append(
                        {
                            "name": agent.name,
                            "role": agent.role,
                            "input": wrapped_prompts[idx],
                            "input_ids": trimmed_ids,
                            "input_tokens": wrapped_tokens_batch[idx],
                            "latent_steps": self.latent_steps,
                            "output": "",
                        }
                    )
                latent_agent_idx += 1
            else:
                
                # A stack of [B, L_i, H]
                past_embedding = torch.cat(embedding_record, dim=1).to(self.vllm_device)
                
                if self.args.think:
                    judger_prompts = [f"{prompt}<think>" for prompt in prompts]
                else: 
                    judger_prompts = prompts
                
                judger_encoded = self.model.tokenizer(
                    judger_prompts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ) 
                judger_encoded = judger_encoded["input_ids"].to(self.model.HF_device)
                # Get current prompt embedding
                curr_prompt_emb = self.model.embedding_layer(judger_encoded).squeeze(0).to(self.vllm_device)
                
                # assert Qwen model
                assert "Qwen" in self.args.model_name or "qwen" in self.args.model_name, "latent_embedding_position is only supported for Qwen models currently."

                # handle latent embedding insertion position    
                len_of_left = []
                for p in judger_prompts:
                    idx = p.find("<|im_start|>user\n")
                    # Get the text up to and including "<|im_start|>user\n"
                    left = p[: idx + len("<|im_start|>user\n")]
                    len_of_left.append(len(self.model.tokenizer(left)['input_ids']))
                    
                B, L, H = curr_prompt_emb.shape
                _, Lp, H = past_embedding.shape  # assume shape consistency
                    
                whole_prompt_emb_list = []
                for i in range(B):
                    insert_idx = len_of_left[i]
                    left_emb = curr_prompt_emb[i, :insert_idx, :]
                    right_emb = curr_prompt_emb[i, insert_idx:, :]
                    combined = torch.cat([left_emb, past_embedding[i], right_emb], dim=0)
                    whole_prompt_emb_list.append(combined)

                # Pad back to max length if needed
                max_len = max(x.shape[0] for x in whole_prompt_emb_list)
                whole_prompt_emb = torch.stack([
                    torch.cat([x, torch.zeros(max_len - x.shape[0], H, device=x.device)], dim=0)
                    for x in whole_prompt_emb_list
                ])

                # else:
                    # Get full prompt embedding from cat with previous ones 
                    # B L H B L H
                    # whole_prompt_emb = torch.cat([past_embedding, curr_prompt_emb], dim=1)
                
                # pdb.set_trace()              
                
                # Use vLLM 
                prompt_embeds_list = [
                    {
                        "prompt_embeds": embeds
                    } for embeds in whole_prompt_emb 
                ]
                
                
                outputs = self.model.vllm_engine.generate(
                    prompt_embeds_list,
                    self.sampling_params,
                )

                generated_texts = [out.outputs[0].text.strip() for out in outputs]
                    
                for idx in range(batch_size):
                    text_out = generated_texts[idx].strip()
                    final_texts[idx] = text_out
                    agent_traces[idx].append(
                        {
                            "name": agent.name,
                            "role": agent.role,
                            "input": judger_prompts[idx],
                            "output": text_out,
                        }
                    )


        results: List[Dict] = []
        for idx, item in enumerate(items):
            final_text = final_texts[idx]
            pred = normalize_answer(extract_gsm8k_answer(final_text))
            gold = item["gold"]
            ok = (pred == gold) if (pred and gold) else False
            results.append(
                {
                    "question": item["question"],
                    "gold": gold,
                    "solution": item["solution"],
                    "prediction": pred,
                    "raw_prediction": final_text,
                    "agents": agent_traces[idx],
                    "correct": ok,
                }
            )
        return results

    def run_item(self, item: Dict) -> Dict:
        return self.run_batch([item])[0]
