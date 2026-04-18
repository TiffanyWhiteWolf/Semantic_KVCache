import os
import csv
import torch
import matplotlib.pyplot as plt
from typing import Any, Dict, List, Optional, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from vllm import LLM, SamplingParams
    _HAS_VLLM = True
except ImportError:
    _HAS_VLLM = False


def _ensure_pad_token(tokenizer: AutoTokenizer) -> None:
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<pad>"})


def _past_length(past_key_values: Optional[Tuple]) -> int:
    if not past_key_values:
        return 0
    k = past_key_values[0][0]
    return k.shape[-2]


def _shannon_entropy_from_logits_lv(logits_lv: torch.Tensor) -> torch.Tensor:
    """logits [L, V] -> 每位置 Shannon 熵 [L]。"""
    p = torch.softmax(logits_lv.float(), dim=-1)
    return -(p * (p.clamp_min(1e-12).log())).sum(dim=-1)


def _resolve_attn_implementation(args) -> Optional[str]:
    """
    SDPA / Flash Attention 为省显存通常不物化完整 attention 矩阵，output_attentions=True 时 attentions 可能为 None。
    需要显式权重时请用 eager（经典实现会返回每层 [B,H,Lq,Lk]）。
    """
    if args is None:
        return None
    raw = getattr(args, "attn_implementation", "auto")
    if raw != "auto":
        return raw if raw else None
    if (
        getattr(args, "method", None) == "latent_mas"
        and getattr(args, "kv_cluster_ablation", False)
        and getattr(args, "kv_cluster_attn_score", False)
    ):
        return "eager"
    return None


class ModelWrapper:
    def __init__(self, model_name: str, device: torch.device, use_vllm: bool = False, args = None):
        self.model_name = model_name
        self.device = device
        self.use_vllm = use_vllm and _HAS_VLLM
        self.vllm_engine = None
        self.latent_space_realign = bool(getattr(args, "latent_space_realign", False)) if args else False
        self._latent_realign_matrices: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.args = args

        # for ablation
        self.pre_aligned = None

        if self.use_vllm:
            
            tp_size = max(1, int(getattr(args, "tensor_parallel_size", 1)))
            gpu_util = float(getattr(args, "gpu_memory_utilization", 0.9))
            
            print(f"[vLLM] Using vLLM backend for model {model_name}")
            if args.enable_prefix_caching and args.method == "latent_mas": 
                self.vllm_engine = LLM(model=model_name, tensor_parallel_size=tp_size, gpu_memory_utilization=gpu_util, enable_prefix_caching=True, enable_prompt_embeds=True)
            else:
                self.vllm_engine = LLM(model=model_name, tensor_parallel_size=tp_size, gpu_memory_utilization=gpu_util)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            
            use_second_hf = bool(getattr(args, "use_second_HF_model", False)) if args else False
            if use_second_hf:
                _hf_kw: Dict[str, Any] = {
                    "torch_dtype": (torch.bfloat16 if torch.cuda.is_available() else torch.float32),
                }
                _attn = _resolve_attn_implementation(args)
                if _attn is not None:
                    _hf_kw["attn_implementation"] = _attn
                self.HF_model = AutoModelForCausalLM.from_pretrained(model_name, **_hf_kw).to(args.device2).eval()
                self.embedding_layer = self.HF_model.get_input_embeddings()
                self.HF_device = args.device2
                # if self.latent_space_realign:
                self._ensure_latent_realign_matrix(self.HF_model, torch.device(self.HF_device), args)
            elif self.latent_space_realign:
                raise ValueError("latent_space_realign requires --use_second_HF_model when using vLLM backend.")
            _ensure_pad_token(self.tokenizer)
            return  # skip loading transformers model

        # fallback: normal transformers path
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        _ensure_pad_token(self.tokenizer)
        _main_kw: Dict[str, Any] = {
            "torch_dtype": (torch.bfloat16 if torch.cuda.is_available() else torch.float32),
        }
        _attn_main = _resolve_attn_implementation(args)
        if _attn_main is not None:
            _main_kw["attn_implementation"] = _attn_main
        if _attn_main == "eager" and getattr(args, "attn_implementation", None) == "auto":
            print(
                "[ModelWrapper] attn_implementation=eager（auto：kv_cluster_attn_score 需要每层 attention 权重；"
                "SDPA/Flash 不返回 output_attentions）"
            )
        with torch.no_grad():
            self.model = AutoModelForCausalLM.from_pretrained(model_name, **_main_kw)
        if len(self.tokenizer) != self.model.get_input_embeddings().weight.shape[0]:
            self.model.resize_token_embeddings(len(self.tokenizer))
        self.model.to(device)
        self.model.eval()
        self._last_latent_step_attentions: Optional[Tuple] = None
        # need_attentions 且 latent_attn_aggregate_steps>1 时：仅 latent 循环内各步，保留最后 N 份
        self._last_latent_attentions_latent_steps: Optional[List[Tuple[torch.Tensor, ...]]] = None
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = True
        if self.latent_space_realign:
            self._ensure_latent_realign_matrix(self.model, self.device, args)

    def render_chat(self, messages: List[Dict], add_generation_prompt: bool = True) -> str:
        tpl = getattr(self.tokenizer, "chat_template", None)
        if tpl:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=add_generation_prompt
            )
        segments = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            segments.append(f"<|{role}|>\n{content}\n</|{role}|>")
        if add_generation_prompt:
            segments.append("<|assistant|>")
        return "\n".join(segments)

    def prepare_chat_input(
        self, messages: List[Dict], add_generation_prompt: bool = True
    ) -> Tuple[str, torch.Tensor, torch.Tensor, List[str]]:
        prompt_text = self.render_chat(messages, add_generation_prompt=add_generation_prompt)
        encoded = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            add_special_tokens=False,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        active_ids = input_ids[0][attention_mask[0].bool()].tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(active_ids)
        return prompt_text, input_ids, attention_mask, tokens

    def prepare_chat_batch(
        self,
        batch_messages: List[List[Dict]],
        add_generation_prompt: bool = True,
    ) -> Tuple[List[str], torch.Tensor, torch.Tensor, List[List[str]]]:
        prompts: List[str] = []
        for messages in batch_messages:
            prompts.append(self.render_chat(messages, add_generation_prompt=add_generation_prompt))
        encoded = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        tokens_batch: List[List[str]] = []
        for ids_row, mask_row in zip(input_ids, attention_mask):
            active_ids = ids_row[mask_row.bool()].tolist()
            tokens_batch.append(self.tokenizer.convert_ids_to_tokens(active_ids))
        return prompts, input_ids, attention_mask, tokens_batch

    def vllm_generate_text_batch(
        self,
        prompts: List[str],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> List[str]:
        if not self.vllm_engine:
            raise RuntimeError("vLLM engine not initialized. Pass use_vllm=True to ModelWrapper.")
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_new_tokens,
        )
        outputs = self.vllm_engine.generate(prompts, sampling_params)
        generations = [out.outputs[0].text.strip() for out in outputs]
        return generations
    
    def _build_latent_realign_matrix(self, model, device, args) -> Tuple[torch.Tensor, torch.Tensor]:
        input_embeds = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        output_embeds = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        if output_embeds is None:
            output_embeds = getattr(model, "lm_head", None)
        if (
            input_embeds is None
            or output_embeds is None
            or not hasattr(input_embeds, "weight")
            or not hasattr(output_embeds, "weight")
        ):
            raise RuntimeError("Cannot build latent realignment matrix: embedding weights not accessible.")
        input_weight = input_embeds.weight.detach().to(device=device, dtype=torch.float32)
        output_weight = output_embeds.weight.detach().to(device=device, dtype=torch.float32)
        gram = torch.matmul(output_weight.T, output_weight)
        reg = 1e-5 * torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
        gram = gram + reg
        rhs = torch.matmul(output_weight.T, input_weight)
        realign_matrix = torch.linalg.solve(gram, rhs)
        target_norm = input_weight.norm(dim=1).mean().detach()

        if self.args.latent_space_realign:
            pass
        else:
            # keep the matrix, for further normalization
            realign_matrix = torch.eye(realign_matrix.shape[0], device=realign_matrix.device, dtype=realign_matrix.dtype)

        return realign_matrix, target_norm

    def _ensure_latent_realign_matrix(self, model, device, args) -> Tuple[torch.Tensor, torch.Tensor]:
        key = id(model)
        info = self._latent_realign_matrices.get(key)
        target_device = torch.device(device)

        if info is None:
            matrix, target_norm = self._build_latent_realign_matrix(model, target_device, args)
        else:
            matrix, target_norm = info
            if matrix.device != target_device:
                matrix = matrix.to(target_device)

        target_norm = target_norm.to(device=target_device, dtype=matrix.dtype) if isinstance(target_norm, torch.Tensor) else torch.as_tensor(target_norm, device=target_device, dtype=matrix.dtype)
        self._latent_realign_matrices[key] = (matrix, target_norm)

        return matrix, target_norm

    def _apply_latent_realignment(self, hidden: torch.Tensor, model: torch.nn.Module) -> torch.Tensor:
        matrix, target_norm = self._ensure_latent_realign_matrix(model, hidden.device, self.args)
        hidden_fp32 = hidden.to(torch.float32)
        aligned = torch.matmul(hidden_fp32, matrix)

        aligned_norm = aligned.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        pre_aligned = aligned.detach().clone()
        self.pre_aligned = pre_aligned
        aligned = aligned * (target_norm / aligned_norm)
        return aligned.to(hidden.dtype)

    @torch.no_grad()
    def generate_text_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        past_key_values: Optional[Tuple] = None,
    ) -> Tuple[List[str], Optional[Tuple]]:
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be 2D with shape [batch, seq_len]")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, device=self.device)
        prompt_lengths = attention_mask.sum(dim=1).tolist()
        cache_position = None
        if past_key_values is not None:
            past_len = _past_length(past_key_values)
            cache_position = torch.arange(
                past_len,
                past_len + input_ids.shape[-1],
                dtype=torch.long,
                device=self.device,
            )
            if past_len > 0:
                past_mask = torch.ones(
                    (attention_mask.shape[0], past_len),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
                attention_mask = torch.cat([past_mask, attention_mask], dim=-1)
        do_sample = float(temperature) > 0.0
        outputs = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_scores=False,
            past_key_values=past_key_values,
            cache_position=cache_position,
        )
        sequences = outputs.sequences
        generations: List[str] = []
        for idx, length in enumerate(prompt_lengths):
            length = int(length)
            generated_ids = sequences[idx, length:]
            text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            generations.append(text)
        return generations, outputs.past_key_values

    def tokenize_text(self, text: str) -> torch.Tensor:
        return self.tokenizer(
            text,
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"].to(self.device)

    def _decoder_last_layer(self):
        m = self.model
        if hasattr(m, "model") and hasattr(m.model, "layers"):
            return m.model.layers[-1]
        if hasattr(m, "transformer") and hasattr(m.transformer, "h"):
            return m.transformer.h[-1]
        return None

    @torch.no_grad()
    def generate_latent_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        latent_steps: int,
        past_key_values: Optional[Tuple] = None,
        return_last_hidden: bool = False,
        need_attentions: bool = False,
        need_rollout_metrics: bool = False,
        latent_attn_aggregate_steps: int = 1,
    ) -> Tuple:
        """
        need_rollout_metrics=True 时：在真实前向（与写 KV 相同的路径）用最后一层 decoder hook 记录轨迹，并写回
        self._last_rollout_hidden_last: [B, L, D]，L = 本段 prompt 长度 + latent_steps（与本次调用新增的 KV 步数一致）；
        self._last_rollout_entropy_per_pos: [L]，来自同次前向的 logits 熵（prompt 全位置 + 每步 latent 一位）。
        主流程按 agent 顺序将各 batch 第 0 行沿 L 维拼接，应与 Judger 前 past 的 get_true_kv_seq_len 一致。

        latent_attn_aggregate_steps: need_attentions=True 时，除 _last_latent_step_attentions（最后一格 latent）
        外，在 latent 循环内收集各步 attentions；循环结束后只保留最后 min(N, latent_steps) 步到
        _last_latent_attentions_latent_steps（不含最前面的 prompt 编码前向）。用于对最后 N 个 latent 步的
        注意力做平均后再算簇分数。
        """
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be 2D with shape [batch, seq_len]")

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, device=self.device)
        else:
            attention_mask = attention_mask.to(self.device)

        if past_key_values is not None:
            past_len = _past_length(past_key_values)
            if past_len > 0:
                past_mask = torch.ones(
                    (attention_mask.shape[0], past_len),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
                attention_mask = torch.cat([past_mask, attention_mask], dim=-1)

        _agg_n = max(1, int(latent_attn_aggregate_steps))
        if need_attentions:
            self._last_latent_step_attentions = None
            self._last_latent_attentions_latent_steps = [] if _agg_n > 1 else None

        self._last_rollout_hidden_last = None
        self._last_rollout_entropy_per_pos = None

        last_layer = self._decoder_last_layer() if need_rollout_metrics else None
        if need_rollout_metrics and last_layer is None:
            raise RuntimeError("need_rollout_metrics 需要可定位的最后一层 decoder（model.model.layers[-1]）")

        def _forward_capture_hidden(
            *,
            input_ids_f: Optional[torch.Tensor] = None,
            inputs_embeds_f: Optional[torch.Tensor] = None,
            attention_mask_f: torch.Tensor,
            past_kv_f,
        ):
            chunks: List[torch.Tensor] = []

            def _hook(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                chunks.append(t.detach().clone())

            h = last_layer.register_forward_hook(_hook)
            try:
                out = self.model(
                    input_ids=input_ids_f,
                    inputs_embeds=inputs_embeds_f,
                    attention_mask=attention_mask_f,
                    past_key_values=past_kv_f,
                    use_cache=True,
                    output_hidden_states=False,
                    output_attentions=need_attentions,
                    return_dict=True,
                )
            finally:
                h.remove()
            if not chunks:
                raise RuntimeError("rollout hook 未捕获最后一层 hidden")
            h_block = chunks[0]
            return out, h_block

        if need_rollout_metrics:
            outputs, h_first = _forward_capture_hidden(
                input_ids_f=input_ids,
                attention_mask_f=attention_mask,
                past_kv_f=past_key_values,
            )
            past = outputs.past_key_values
            if need_attentions:
                if outputs.attentions is None:
                    raise RuntimeError(
                        "模型未返回 attentions：当前注意力实现（常为 SDPA/Flash）不物化完整权重矩阵。"
                        "请使用 --attn_implementation eager 重新运行，或在开启 kv_cluster_attn_score 时使用默认 auto（会自动选 eager）。"
                    )
                self._last_latent_step_attentions = outputs.attentions

            emb = self.model.get_input_embeddings()(input_ids)
            e_t = emb[:, -1, :]
            last_hidden = h_first[:, -1, :]
            h_t = last_hidden.detach().clone()

            ent0 = _shannon_entropy_from_logits_lv(outputs.logits[0])
            rollout_h_parts: List[torch.Tensor] = [h_first]
            rollout_ent_parts: List[torch.Tensor] = [ent0]

            e_t_plus_1 = None
            latent_vecs_all: List[torch.Tensor] = []
            latent_vecs_all.append(e_t.detach().clone())

            for step in range(latent_steps):
                source_model = self.HF_model if hasattr(self, "HF_model") else self.model
                latent_vec = self._apply_latent_realignment(last_hidden, source_model)
                latent_vecs_all.append(latent_vec.detach().clone())
                if step == 0:
                    e_t_plus_1 = latent_vec.detach().clone()

                latent_embed = latent_vec.unsqueeze(1)
                past_len = _past_length(past)
                latent_mask = torch.ones(
                    (latent_embed.shape[0], past_len + 1),
                    dtype=torch.long,
                    device=self.device,
                )
                outputs, h_lat = _forward_capture_hidden(
                    inputs_embeds_f=latent_embed,
                    attention_mask_f=latent_mask,
                    past_kv_f=past,
                )
                past = outputs.past_key_values
                last_hidden = h_lat[:, -1, :]
                if need_attentions:
                    if outputs.attentions is None:
                        raise RuntimeError(
                            "模型未返回 attentions：当前注意力实现（常为 SDPA/Flash）不物化完整权重矩阵。"
                            "请使用 --attn_implementation eager 重新运行，或在开启 kv_cluster_attn_score 时使用默认 auto（会自动选 eager）。"
                        )
                    self._last_latent_step_attentions = outputs.attentions
                    if _agg_n > 1 and self._last_latent_attentions_latent_steps is not None:
                        self._last_latent_attentions_latent_steps.append(
                            tuple(t.detach().clone() for t in outputs.attentions)
                        )

                rollout_h_parts.append(h_lat)
                el = _shannon_entropy_from_logits_lv(outputs.logits[0])
                rollout_ent_parts.append(el)

            H = torch.cat(rollout_h_parts, dim=1)
            E = torch.cat(rollout_ent_parts, dim=0)
            self._last_rollout_hidden_last = H
            self._last_rollout_entropy_per_pos = E

            if need_attentions and _agg_n > 1 and self._last_latent_attentions_latent_steps:
                take = min(_agg_n, len(self._last_latent_attentions_latent_steps))
                self._last_latent_attentions_latent_steps = self._last_latent_attentions_latent_steps[-take:]

            if return_last_hidden:
                return past, last_hidden.detach()
            return past

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            output_hidden_states=True,
            output_attentions=need_attentions,
            return_dict=True,
        )
        past = outputs.past_key_values
        if need_attentions:
            if outputs.attentions is None:
                raise RuntimeError(
                    "模型未返回 attentions：当前注意力实现（常为 SDPA/Flash）不物化完整权重矩阵。"
                    "请使用 --attn_implementation eager 重新运行，或在开启 kv_cluster_attn_score 时使用默认 auto（会自动选 eager）。"
                )
            self._last_latent_step_attentions = outputs.attentions

        e_t = outputs.hidden_states[0][:, -1, :]
        last_hidden = outputs.hidden_states[-1][:, -1, :]
        h_t = last_hidden.detach().clone()

        e_t_plus_1 = None
        latent_vecs_all: List[torch.Tensor] = []
        latent_vecs_all.append(e_t.detach().clone())

        for step in range(latent_steps):

            source_model = self.HF_model if hasattr(self, "HF_model") else self.model
            latent_vec = self._apply_latent_realignment(last_hidden, source_model)

            latent_vecs_all.append(latent_vec.detach().clone())

            if step == 0:
                e_t_plus_1 = latent_vec.detach().clone()

            latent_embed = latent_vec.unsqueeze(1)

            past_len = _past_length(past)
            latent_mask = torch.ones(
                (latent_embed.shape[0], past_len + 1),
                dtype=torch.long,
                device=self.device,
            )
            outputs = self.model(
                inputs_embeds=latent_embed,
                attention_mask=latent_mask,
                past_key_values=past,
                use_cache=True,
                output_hidden_states=True,
                output_attentions=need_attentions,
                return_dict=True,
            )
            past = outputs.past_key_values
            last_hidden = outputs.hidden_states[-1][:, -1, :]
            if need_attentions:
                if outputs.attentions is None:
                    raise RuntimeError(
                        "模型未返回 attentions：当前注意力实现（常为 SDPA/Flash）不物化完整权重矩阵。"
                        "请使用 --attn_implementation eager 重新运行，或在开启 kv_cluster_attn_score 时使用默认 auto（会自动选 eager）。"
                    )
                self._last_latent_step_attentions = outputs.attentions
                if _agg_n > 1 and self._last_latent_attentions_latent_steps is not None:
                    self._last_latent_attentions_latent_steps.append(
                        tuple(t.detach().clone() for t in outputs.attentions)
                    )

        if need_attentions and _agg_n > 1 and self._last_latent_attentions_latent_steps:
            take = min(_agg_n, len(self._last_latent_attentions_latent_steps))
            self._last_latent_attentions_latent_steps = self._last_latent_attentions_latent_steps[-take:]

        if return_last_hidden:
            return past, last_hidden.detach()
        return past
    
    @torch.no_grad()
    def generate_latent_batch_hidden_state(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        latent_steps: int,
        past_key_values: Optional[Tuple] = None,
    ) -> Tuple:
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be 2D with shape [batch, seq_len]")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, device=self.HF_device)
        else:
            attention_mask = attention_mask.to(self.HF_device)
        if past_key_values is not None:
            past_len = _past_length(past_key_values)
            if past_len > 0:
                past_mask = torch.ones(
                    (attention_mask.shape[0], past_len),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
                attention_mask = torch.cat([past_mask, attention_mask], dim=-1)
        outputs = self.HF_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
        past = outputs.past_key_values
        last_hidden = outputs.hidden_states[-1][:, -1, :]
        
        curr_output_embedding = [] 
        curr_output_embedding.append(outputs.hidden_states[0])  # input embedding
        
        
        for _ in range(latent_steps):

            source_model = self.HF_model if hasattr(self, "HF_model") else self.model
            latent_vec = self._apply_latent_realignment(last_hidden, source_model)
            latent_embed = latent_vec.unsqueeze(1)
            past_len = _past_length(past)
            latent_mask = torch.ones(
                (latent_embed.shape[0], past_len + 1),
                dtype=torch.long,
                device=latent_embed.device,
            )
            outputs = self.HF_model(
                inputs_embeds=latent_embed,
                attention_mask=latent_mask,
                past_key_values=past,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
            past = outputs.past_key_values
            last_hidden = outputs.hidden_states[-1][:, -1, :]

            curr_output_embedding.append(latent_embed.detach())

        return past, torch.cat(curr_output_embedding, dim=1) # Output input embeddings

