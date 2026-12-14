"""Local SFT of the text backbone of a pinned public Qwen checkpoint."""
from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import math
import os
import pickle
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from statistics import median

PRIMARY = "Qwen/Qwen3.5-4B"
FALLBACKS = ("Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3.5-2B")
LIGHT_EXPERT = "Qwen/Qwen3.5-0.8B"
MISTRAL_EXPERT = "mistralai/Mistral-7B-Instruct-v0.3"
LARGE_EXPERTS = ("Qwen/Qwen3.8-27B", "Qwen/Qwen4-35B-A3B")
PINNED = {
    PRIMARY: "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    FALLBACKS[0]: "cdbee75f17c01a7cc42f958dc650907174af0554",
    FALLBACKS[1]: "15852e8c16360a2fea060d615a32b45270f8a8fc",
    LIGHT_EXPERT: "2fc06364715b967f1860aea9cf38778875588b17",
    MISTRAL_EXPERT: "c170c708c41dac9275d15a8fff4eca08d52bab71",
}
QWEN_EXPERTS = {LIGHT_EXPERT, PRIMARY, *FALLBACKS, "Qwen/Qwen3.5-9B"}
EXPERTS = QWEN_EXPERTS | {MISTRAL_EXPERT, *LARGE_EXPERTS}
TOOLS = {
    "get_region_state", "get_demographic_forecast", "get_migration_flows",
    "get_budget_balance", "get_action_cost", "estimate_action_effect",
    "compare_policy_packages", "simulate_scenario", "get_legal_constraints",
    "retrieve_evidence", "validate_decision", "explain_marl_policy",
}
LIBRARIES = ("torch", "transformers", "peft", "huggingface-hub", "accelerate", "bitsandbytes", "psutil")
_INFERENCE_LOCK = threading.RLock()
PROBE_MESSAGES = [{"role": "user", "content": 'Верни JSON вызова get_region_state для региона 0.'}]
PROBE_ANSWER = {"tool": "get_region_state", "args": {"region": 0}}


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(_json(obj) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        temp = handle.name
    os.replace(temp, path)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _exception(exc):
    return f"{type(exc).__name__}: {str(exc).splitlines()[0][:400]}" if str(exc) else type(exc).__name__


def _versions():
    versions = {}
    for name in LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _release():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _ram():
    import psutil

    system = psutil.virtual_memory()
    total, available = system.total, system.available
    cgroup_files = (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    )
    for limit_file, usage_file in cgroup_files:
        try:
            limit = int(Path(limit_file).read_text().strip())
            used = int(Path(usage_file).read_text().strip())
        except (OSError, ValueError):
            continue
        if 0 < limit <= total:
            total, available = limit, min(available, max(0, limit - used))
    return {"total": total, "available": available, "rss": psutil.Process().memory_info().rss}


def _hardware():
    import torch

    hw = {"cuda": torch.version.cuda, "gpu": None, "ram": _ram()}
    if not torch.cuda.is_available():
        return hw
    device = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(device)
    capability = torch.cuda.get_device_capability(device)
    hw.update(
        gpu=torch.cuda.get_device_name(device), device=device, vram_total=total, vram_free=free,
        capability=list(capability), precision="bf16" if capability[0] >= 8 and
        torch.cuda.is_bf16_supported() else "fp16",
    )
    try:
        nvml_summary = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, check=True, text=True, timeout=3,
        )
        hw["nvml_gpu_rows"] = nvml_summary.stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        hw["nvml_status"] = "unavailable"
    return hw


def _gpu_stats(device):
    import torch

    free, total = torch.cuda.mem_get_info(device)
    peak = torch.cuda.max_memory_reserved(device)
    reserved = torch.cuda.memory_reserved(device)
    # Include other CUDA processes in the budget seen by this process.
    used = total - free
    return {
        "used_bytes": used, "total_bytes": total,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": peak, "peak_fraction": min(1., (max(0, used - reserved) + peak) / total),
    }


def _revision(model_id, cfg, revision=None):
    from huggingface_hub import HfApi

    if model_id not in EXPERTS:
        return {"id": model_id, "status": "disabled", "reason": "Model outside the approved candidates"}
    revision = revision or PINNED.get(model_id)
    info = HfApi(endpoint="https://huggingface.co", token=False).model_info(
        model_id, token=False, revision=revision, timeout=8, files_metadata=True,
    )
    license_id = getattr(info.card_data, "license", None)
    if info.private or info.gated or license_id != "apache-2.0":
        raise RuntimeError(f"Public Apache-2.0 weights required for {model_id}, got {license_id!r}")
    if not info.sha or not re.fullmatch(r"[a-f0-9]{40}", info.sha):
        raise RuntimeError(f"No full commit SHA for {model_id}")
    if revision and info.sha != revision:
        raise RuntimeError(f"Requested commit was not resolved for {model_id}")
    weights = {file.rfilename: file.size for file in info.siblings or []
               if re.fullmatch(r"model(?:(?:\.safetensors)?-\d+-of-\d+)?\.safetensors", file.rfilename)}
    if model_id in LARGE_EXPERTS and not weights:
        weights = {file.rfilename: file.size for file in info.siblings or []
                   if file.rfilename.endswith(".safetensors")}
    if not weights:
        raise RuntimeError(f"No safetensors weights found for {model_id}")
    model_config = info.config or {}
    model_type = model_config.get("model_type")
    allowed_types = {"mistral"} if model_id == MISTRAL_EXPERT else {"qwen3_5", "qwen3_5_text", "qwen3"}
    if model_id not in LARGE_EXPERTS and model_type not in allowed_types:
        raise RuntimeError(f"Unexpected Hugging Face model type {model_type!r}")
    return {
        "id": model_id, "revision": info.sha, "license": license_id,
        "source": f"https://huggingface.co/{model_id}/tree/{info.sha}",
        "tokenizer": {"id": model_id, "revision": info.sha},
        "hub_model_type": model_type, "hub_architectures": model_config.get("architectures"),
        "weights": weights, "status": "verified",
        "memory_target": float(cfg.get("memory_target", .68)), "memory_limit": float(cfg.get("memory_limit", .84)),
    }


def _check_download(spec):
    from huggingface_hub import constants, try_to_load_from_cache

    cache = Path(constants.HF_HUB_CACHE).expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    missing = sum(
        size or 0 for name, size in spec["weights"].items()
        if not isinstance(try_to_load_from_cache(spec["id"], name, revision=spec["revision"]), str)
    )
    if missing and shutil.disk_usage(cache).free < missing + (1 << 30):
        raise RuntimeError(f"Hugging Face cache needs {missing / 2**30:.1f} GiB plus 1 GiB headroom")
    return missing


def _text_base(source, kwargs):
    from transformers import AutoConfig, MistralForCausalLM, Qwen3_5ForCausalLM, Qwen3ForCausalLM

    config_kwargs = {
        key: value for key, value in kwargs.items() if key in {"revision", "token", "local_files_only"}
    }
    config = AutoConfig.from_pretrained(source, trust_remote_code=False, **config_kwargs)
    model_type = getattr(config.get_text_config(), "model_type", None)
    classes = {"qwen3_5_text": Qwen3_5ForCausalLM, "qwen3": Qwen3ForCausalLM, "mistral": MistralForCausalLM}
    if model_type not in classes:
        raise RuntimeError(f"Unsupported text architecture {model_type!r}")
    model, report = classes[model_type].from_pretrained(
        source, config=config.get_text_config(), use_safetensors=True,
        weights_only=True, output_loading_info=True, **kwargs,
    )
    incomplete = {name: report[name] for name in ("missing_keys", "mismatched_keys", "error_msgs") if report.get(name)}
    if incomplete:
        raise RuntimeError(f"Base checkpoint has incomplete text weights: {str(incomplete)[:350]}")
    if any("visual" in name.split(".") for name, _ in model.named_modules()):
        raise RuntimeError("Visual backbone was instantiated")
    return model


def _load(spec, hw, tokenizer_dir=None):
    import torch
    from transformers import AutoTokenizer, BitsAndBytesConfig

    _check_download(spec)
    precision = getattr(torch, {"bf16": "bfloat16", "fp16": "float16"}[hw["precision"]])
    pinned = {"revision": spec["revision"], "token": False}
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_dir or spec["id"], trust_remote_code=False, **({"token": False} if tokenizer_dir else pinned),
    )
    if not tokenizer.is_fast or not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise RuntimeError("A fast Qwen tokenizer, chat template and EOS are required")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=precision,
    )
    model = _text_base(spec["id"], {
        **pinned, "device_map": {"": hw["device"]}, "dtype": precision, "quantization_config": quantization,
    })
    if not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("Bitsandbytes NF4 did not load")
    return model, tokenizer


def _new_adapter(model, revision=None):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=.05, bias="none", task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    return get_peft_model(model, config, revision=revision)


def _prepare(model):
    import inspect

    from peft import prepare_model_for_kbit_training

    keywords = inspect.signature(prepare_model_for_kbit_training).parameters
    checkpointing = "activation_checkpointing_kwargs" if "activation_checkpointing_kwargs" in keywords else "gradient_checkpointing_kwargs"
    # Preserve the frozen tied embedding/head compute dtype to keep the 4B model within T4 memory.
    embedding = model.get_input_embeddings().weight
    dtype = embedding.dtype
    prepare_model_for_kbit_training(model, **{checkpointing: {"use_reentrant": False}})
    embedding.data = embedding.data.to(dtype)
    output = model.get_output_embeddings().weight
    if output is not embedding:
        output.data = output.data.to(dtype)
    if hasattr(model, "config"):
        model.config.use_cache = False


def _render(tokenizer, messages, generation):
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation, enable_thinking=False)


def _encode(tokenizer, messages, task=""):
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("SFT dialogue requires a final assistant response")
    expected = json.loads(messages[-1]["content"])
    if not isinstance(expected, dict):
        raise ValueError("SFT response must be a JSON object")
    prompt = _render(tokenizer, messages[:-1], True)
    full = _render(tokenizer, messages, False)
    if not full.startswith(prompt):
        raise ValueError("Qwen chat template disagrees between fitting and generation")
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    suffix_ids = tokenizer.encode(full[len(prompt):], add_special_tokens=False)
    if not prompt_ids or tokenizer.eos_token_id not in suffix_ids:
        raise ValueError("Empty prompt or assistant turn with no EOS")
    suffix_ids = suffix_ids[:suffix_ids.index(tokenizer.eos_token_id) + 1]
    if len(suffix_ids) < 2:
        raise ValueError("Empty Qwen assistant turn")
    return prompt_ids, suffix_ids, expected, task


def _crop(prompt, limit):
    if len(prompt) <= limit:
        return prompt
    prefix = limit // 4
    return prompt[:prefix] + prompt[-(limit - prefix):]


def _loss(model, rows, pad_id, context, device):
    import torch
    from torch.nn.functional import cross_entropy

    encoded = []
    for prompt, answer, _, _ in rows:
        prompt = _crop(prompt, context - len(answer))
        encoded.append((prompt, answer))
    width = max(len(prompt) + len(answer) for prompt, answer in encoded) - 1
    inputs, masks, targets = [], [], []
    for prompt, answer in encoded:
        tokens = (prompt + answer)[:-1]
        pad = width - len(tokens)
        inputs.append(tokens + [pad_id] * pad)
        masks.append([1] * len(tokens) + [0] * pad)
        targets.append([-100] * (len(prompt) - 1) + answer + [-100] * pad)
    start = min(len(prompt) - 1 for prompt, _ in encoded)
    label_ids = torch.tensor(targets, device=device)[:, start:]
    embedding_dtype = model.get_input_embeddings().weight.dtype
    mixed_precision = model.device.type == "cuda" and embedding_dtype in (torch.float16, torch.bfloat16)
    with torch.autocast(model.device.type, dtype=embedding_dtype if mixed_precision else None, enabled=mixed_precision):
        logits = model(
            input_ids=torch.tensor(inputs, device=device), attention_mask=torch.tensor(masks, device=device),
            logits_to_keep=width - start, use_cache=False,
        ).logits
    loss = cross_entropy(logits.flatten(0, 1).float(), label_ids.flatten(), ignore_index=-100)
    return loss, sum(len(answer) for _, answer in encoded), sum(sum(mask) for mask in masks)


def _generation(model, tokenizer, prompt, context, count):
    import torch

    ids = torch.tensor([_crop(prompt, context)], device=model.device)
    configured = model.generation_config.eos_token_id
    eos = list(dict.fromkeys([tokenizer.eos_token_id, *(configured if isinstance(configured, list)
                                                        else [configured] if configured is not None else [])]))
    with torch.inference_mode():
        generated = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=count, pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos, do_sample=False, use_cache=True,
        )
    return tokenizer.decode(generated[0, ids.shape[1]:], skip_special_tokens=True).strip()


def _parse_object(text):
    def pairs(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("Duplicate JSON fields")
        return result

    obj = json.loads(text, object_pairs_hook=pairs)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    _json(obj)
    return obj


def _positive_number(value):
    return type(value) in (int, float) and 0 < value < math.inf


def _tool_valid(response):
    from .core import INDEX, scenario

    if not isinstance(response, dict) or set(response) != {"tool", "args"}:
        return False
    name, arguments = response["tool"], response["args"]
    if not isinstance(name, str) or name not in TOOLS or not isinstance(arguments, dict):
        return False
    region = arguments.get("region")
    if type(region) is not int or not 0 <= region < 18:
        return False
    extra = set(arguments) - {"region"}
    allowed = {
        "get_action_cost": {"action_id", "scale"}, "estimate_action_effect": {"action_id", "scale", "years"},
        "get_demographic_forecast": {"years"}, "simulate_scenario": {"scenario", "years"},
        "compare_policy_packages": {"packages", "years"}, "get_legal_constraints": {"action_id"},
        "retrieve_evidence": {"query"}, "validate_decision": {"actions"},
    }
    required = {"get_action_cost": "action_id", "estimate_action_effect": "action_id",
                "compare_policy_packages": "packages", "retrieve_evidence": "query", "validate_decision": "actions"}
    if extra - allowed.get(name, set()) or (name in required and required[name] not in extra):
        return False

    def valid_id(value):
        return isinstance(value, str) and value in INDEX

    def valid_actions(rows, municipalities=False):
        if not isinstance(rows, list) or len(rows) > (len(INDEX) if municipalities else 8):
            return False
        fields = {"action_id", "scale"}
        permitted = fields | {"municipality"} if municipalities else fields
        return all(isinstance(row, dict) and fields <= set(row) <= permitted
                   and valid_id(row["action_id"]) and _positive_number(row["scale"])
                   and ("municipality" not in row or type(row["municipality"]) is int and row["municipality"] >= 0)
                   for row in rows)

    if "years" in extra and (type(arguments["years"]) is not int or not 1 <= arguments["years"] <= 60):
        return False
    if "scale" in extra and not _positive_number(arguments["scale"]):
        return False
    if "action_id" in extra and not valid_id(arguments["action_id"]):
        return False
    if "query" in extra and (not isinstance(arguments["query"], str) or not 0 < len(arguments["query"].strip()) < 1500):
        return False
    if "actions" in extra and not valid_actions(arguments["actions"], municipalities=True):
        return False
    if "packages" in extra:
        packages = arguments["packages"]
        if not isinstance(packages, list) or not 2 <= len(packages) <= 4 or not all(map(valid_actions, packages)):
            return False
    if "scenario" in extra:
        try:
            scenario(arguments["scenario"])
        except (ValueError, KeyError, TypeError, OverflowError):
            return False
    return True


def _eval(model, tokenizer, rows, context, device, generate_count=0, generation_tokens=None):
    import torch

    model.eval()
    loss_sum, token_count, parsed, exact, valid_tools, expected_tools, correct_tools = 0., 0, 0, 0, 0, 0, 0
    with torch.inference_mode():
        for index, row in enumerate(rows):
            loss, count, _ = _loss(model, [row], tokenizer.pad_token_id, context, device)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite validation loss")
            loss_sum += float(loss) * count
            token_count += count
            if index >= generate_count:
                continue
            prompt, _, gold, _ = row
            tool = _tool_valid(gold)
            expected_tools += int(tool)
            cap = generation_tokens or max(72, min(192, len(row[1]) + 16))
            raw = _generation(model, tokenizer, prompt, context, cap)
            try:
                response = _parse_object(raw)
            except ValueError:
                continue
            parsed += int(isinstance(response, dict))
            is_tool = _tool_valid(response)
            exact += int(response == gold and (not tool or is_tool))
            if tool:
                valid_tools += int(is_tool)
                correct_tools += int(is_tool and response == gold)
    return {"loss": loss_sum / token_count, "examples": len(rows), "tokens": token_count,
            "generation_examples": min(len(rows), generate_count), "json_objects": parsed, "exact_json": exact,
            "expected_tools": expected_tools, "valid_tool_calls": valid_tools, "exact_tool_calls": correct_tools}


def _exercise_tool(out, candidate):
    """Проверка сквозного вызова на состоянии кампании после загрузки адаптера."""
    from .advisor import tool
    from .core import World
    try:
        call = _parse_object(candidate)
    except ValueError:
        return False
    if not _tool_valid(call) or call != PROBE_ANSWER:
        return False
    world = World(_read(Path(out) / "data/initial.json"))
    reply = tool(world, 0, call, Path(out))
    return bool(reply["region"] == 0 and reply["year"] == world.year and reply["population"] == world.pop[0])


def _probe_conversation():
    return [{"role": "system", "content": 'Один JSON без пояснений. Ключ tool содержит имя инструмента, args содержит объект с числовым полем region.'},
            *PROBE_MESSAGES]


def _smoke(spec, hw, mode):
    import torch

    start = time.monotonic()
    device = hw["device"]
    torch.cuda.reset_peak_memory_stats(device)
    model, tokenizer = _load(spec, hw)
    load_seconds = time.monotonic() - start
    _prepare(model)
    model = _new_adapter(model, spec["revision"])
    if any(parameter.requires_grad and "lora_" not in name for name, parameter in model.named_parameters()):
        raise RuntimeError("Unexpected trainable base parameter")
    sample = [{**PROBE_MESSAGES[0], "content": PROBE_MESSAGES[0]["content"] + " " +
               "Проверь открытость данных, региональные условия и бюджет. " * (1 if mode == "SMOKE" else 45)},
              {"role": "assistant", "content": _json(PROBE_ANSWER)}]
    row = _encode(tokenizer, sample)
    if not _tool_valid(row[2]) or _tool_valid({"tool": "get_region_state", "args": {"region": 18}}):
        raise RuntimeError("JSON tool-call smoke failed")
    model.train()
    torch.cuda.synchronize(device)
    start = time.monotonic()
    loss, targets, tokens = _loss(model, [row], tokenizer.pad_token_id, 1024, device)
    loss.backward()
    grads = [parameter.grad for parameter in model.parameters() if parameter.requires_grad and parameter.grad is not None]
    if not torch.isfinite(loss) or not grads or not any(torch.count_nonzero(grad) for grad in grads):
        raise FloatingPointError("QLoRA smoke gradients are missing or nonfinite")
    if not all(torch.isfinite(grad).all() for grad in grads):
        raise FloatingPointError("QLoRA smoke has nonfinite gradients")
    torch.cuda.synchronize(device)
    seconds = time.monotonic() - start
    model.zero_grad(set_to_none=True)
    model.eval()
    gen_start = time.monotonic()
    prompt = tokenizer.encode(_render(tokenizer, PROBE_MESSAGES, True), add_special_tokens=False)
    probe_tokens = 48
    response = _generation(model, tokenizer, prompt, 256, probe_tokens)
    torch.cuda.synchronize(device)
    inference_seconds = time.monotonic() - gen_start
    try:
        generated_call = _parse_object(response)
    except ValueError:
        generated_call = None
    memory = _gpu_stats(device)
    if memory["peak_fraction"] > spec["memory_limit"]:
        raise RuntimeError(f"Peak VRAM {memory['peak_fraction']:.1%} exceeded the configured ceiling")
    return {
        "architecture": type(model.get_base_model()).__name__, "precision": hw["precision"], "quantization": "nf4-double",
        "load_seconds": load_seconds, "seconds": seconds, "tokens": tokens, "assistant_tokens": targets,
        "tokens_per_second": tokens / seconds, "probe_loss": float(loss),
        "inference_seconds": inference_seconds, "generated_text": bool(response),
        "inference_output_tokens": len(tokenizer.encode(response, add_special_tokens=False)),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "targets": sorted({name.split(".")[-1] for name, module in model.named_modules() if hasattr(module, "lora_A")}),
        "memory": memory, "ram": _ram(), "tool_schema_smoke": True,
        "generated_tool_valid": _tool_valid(generated_call),
        "generated_tool_exact": _tool_valid(generated_call) and generated_call == PROBE_ANSWER,
    }


def _expert_headroom(spec, hw):
    if not hw.get("gpu"):
        return "CUDA GPU unavailable"
    weights = list(spec["weights"].values())
    if not weights or any(type(size) is not int or size <= 0 for size in weights):
        return "Unknown checkpoint size"
    gib = 1 << 30
    # Budget for NF4 plus unquantized layers, context and allocator overhead.
    vram = sum(weights) * .45 + gib
    limit = spec["memory_limit"]
    available = hw["vram_free"] - hw["vram_total"] * (1 - limit)
    if available < vram:
        return f"Estimated expert VRAM {vram / gib:.1f} GiB exceeds available headroom"
    ram = hw["ram"]
    if ram["available"] < max(weights) + gib + ram["total"] * (1 - limit):
        return "Available system RAM below the expert loading headroom"
    return None


def probe(out: Path, cfg: dict) -> dict:
    """Verify public cards, pin weights and measure a disposable local QLoRA forward/backward."""
    out = Path(out)
    requested = cfg.get("llm") or PRIMARY
    mode = str(cfg.get("mode", "SMOKE"))
    registry = {"requested": requested, "mode": mode, "versions": _versions(), "models": {}, "selected": None}
    try:
        hw = _hardware()
    except Exception as exc:
        registry.update(status="failed", reason=_exception(exc))
        _write(out / "model_registry.json", registry)
        return registry
    registry["hardware"] = hw
    candidates = list(dict.fromkeys((requested, PRIMARY, *FALLBACKS)))
    explicit = []
    for expert in cfg.get("experts") or []:
        model_id = expert
        if isinstance(expert, dict):
            model_id = expert.get("model_id") or expert.get("id") or expert.get("model")
        if isinstance(model_id, str):
            explicit.append(model_id)
    experts = list(dict.fromkeys(explicit))
    if cfg.get("auto_expert", True) and mode != "SMOKE" and hw["gpu"] and LIGHT_EXPERT not in experts:
        experts.append(LIGHT_EXPERT)
    metadata_only = LARGE_EXPERTS if cfg.get("check_large_experts", True) and mode != "SMOKE" and hw["gpu"] else ()
    for model_id in dict.fromkeys((*candidates, *experts, *metadata_only)):
        try:
            registry["models"][model_id] = _revision(model_id, cfg, cfg.get("llm_revision") if model_id == requested else None)
        except Exception as exc:
            registry["models"][model_id] = {"id": model_id, "status": "unavailable", "reason": _exception(exc)}
    registry["experts"] = [expert for expert in experts if expert not in LARGE_EXPERTS]
    skip_reason = None
    if not hw["gpu"]:
        skip_reason = "CUDA GPU unavailable"
    elif tuple(hw["capability"]) < (6, 0):
        skip_reason = "Compute capability below the bitsandbytes NF4 minimum"
    elif not registry["versions"]["bitsandbytes"]:
        skip_reason = "bitsandbytes is unavailable"
    elif hw["vram_free"] < 4 * (1 << 30):
        skip_reason = "Less than 4 GiB of free GPU memory"
    registry.update(status="skipped" if skip_reason else "failed",
                    reason=skip_reason or "No pinned Qwen candidate passed the QLoRA smoke")
    if not skip_reason:
        for model_id in candidates:
            spec = registry["models"][model_id]
            if model_id not in QWEN_EXPERTS or spec["status"] != "verified":
                continue
            try:
                spec["benchmark"] = _smoke(spec, hw, mode)
                spec["status"] = "ready"
                registry.update(status="ok", reason=None, selected=spec)
                break
            except Exception as exc:
                spec.update(status="unavailable", reason=_exception(exc))
            finally:
                _release()
    selected_id = (registry["selected"] or {}).get("id")
    for model_id in registry["experts"]:
        spec = registry["models"][model_id]
        if spec["status"] == "verified":
            reason = skip_reason or _expert_headroom(spec, hw)
            if reason:
                spec.update(status="disabled", reason=reason)
            else:
                spec["status"] = "eligible_lazy"
    for model_id in LARGE_EXPERTS:
        spec = registry["models"].setdefault(model_id, {"id": model_id, "status": "deferred",
                                                       "reason": "Проверка карточки отложена до полного GPU-прогона"})
        if spec["status"] == "verified":
            spec.update(status="deferred", reason="Карточка проверена. Загрузчик и бюджет памяти для крупных весов не проверены.")
    registry["experts"] = [expert for expert in registry["experts"] if expert != selected_id]
    registry["deferred"] = {
        **{model_id: registry["models"][model_id]["reason"] for model_id in LARGE_EXPERTS},
        "Qwen/Qwen3-Embedding-0.6B": "Используется локальный частотный индекс корпуса и реестров.",
    }
    _write(out / "model_registry.json", registry)
    return registry


def _rng():
    import numpy as np
    import torch

    name, keys, position, has_gaussian, cached = np.random.get_state()
    return {
        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "python": random.getstate(), "numpy": [name, keys.tolist(), position, has_gaussian, cached],
    }


def _restore_rng(state):
    import numpy as np
    import torch

    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    random.setstate(state["python"])
    name, keys, position, has_gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype="uint32"), position, has_gaussian, cached))


def _adapter_load(model, path, trainable):
    from peft import PeftModel

    return PeftModel.from_pretrained(
        model, path, is_trainable=trainable, token=False, local_files_only=True, strict_adapter_check="error",
    )


def _save_local(root, model, state, optimizer, scheduler, scaler, best):
    import torch

    root.mkdir(parents=True, exist_ok=True)
    pointer = root / "index.json"
    previous = _read(pointer) if pointer.exists() else {}
    temp = Path(tempfile.mkdtemp(prefix=".checkpoint-", dir=root))
    try:
        model.save_pretrained(temp, safe_serialization=True, save_embedding_layers=False)
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "rng": _rng()}, temp / "training.pt")
        _write(temp / "state.json", state)
        commit = root / f"step-{state['done']:07d}-{time.time_ns()}"
        os.replace(temp, commit)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    current = {
        "latest": commit.name, "previous": previous.get("latest"),
        "best": commit.name if best else previous.get("best"),
    }
    _write(pointer, current)
    for child in root.glob("step-*"):
        if child.is_dir() and child.name not in current.values():
            shutil.rmtree(child)
    return commit


def _checkpoints(root, key):
    import torch

    pointer = root / "index.json"
    if not pointer.exists():
        return None, None, None
    data = _read(pointer)
    for name in (data.get("latest"), data.get("previous")):
        if not isinstance(name, str) or not re.fullmatch(r"step-\d{7,}-\d+", name):
            continue
        path = root / name
        try:
            state = _read(path / "state.json")
            if state["key"] != key:
                continue
            if not (path / "adapter_model.safetensors").is_file() or not (path / "adapter_config.json").is_file():
                continue
            state_dict = torch.load(path / "training.pt", map_location="cpu", weights_only=True)
            return state, state_dict, path
        except (OSError, KeyError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError):
            continue
    raise RuntimeError("No compatible, complete QLoRA checkpoint for this corpus, model, code and mode")


def _generation_budget(spec):
    benchmark = spec["benchmark"]
    seconds_per_token = benchmark["inference_seconds"] / max(1, benchmark.get("inference_output_tokens", 8))
    return max(12., seconds_per_token * 120 * 4 + benchmark["load_seconds"] * 1.25)


def _data(tokenizer, examples, context, seed):
    data = {"train": [], "validation": []}
    skipped = {"invalid": 0, "target_over_limit": 0, "duplicate": 0, "prompt_cropped": 0}
    train_ids = {hashlib.sha256(_json(row["messages"][:-1]).encode()).hexdigest()
                 for row in examples if row["split"] == "train"}
    seen = set()
    for example in examples:
        split = example["split"]
        if split not in data:
            continue
        dialogue = example["messages"]
        fingerprint = hashlib.sha256(_json(dialogue).encode()).hexdigest()
        prompt_fingerprint = hashlib.sha256(_json(dialogue[:-1]).encode()).hexdigest()
        if (split, fingerprint) in seen or split == "validation" and prompt_fingerprint in train_ids:
            skipped["duplicate"] += 1
            continue
        seen.add((split, fingerprint))
        try:
            row = _encode(tokenizer, dialogue, example.get("task", ""))
        except (ValueError, KeyError, TypeError):
            skipped["invalid"] += 1
            continue
        if len(row[1]) > min(320, context - 32):
            skipped["target_over_limit"] += 1
            continue
        skipped["prompt_cropped"] += int(len(row[0]) + len(row[1]) > context)
        data[split].append(row)
    if not all(data.values()):
        raise ValueError(f"SFT requires distinct training and validation rows after processing: {skipped}")
    evaluation = data["validation"]
    random.Random(seed).shuffle(evaluation)
    first, rest, tools_seen = [], [], set()
    for row in evaluation:
        name = row[2].get("tool")
        if len(first) < 3 and _tool_valid(row[2]) and name not in tools_seen:
            first.append(row)
            tools_seen.add(name)
        else:
            rest.append(row)
    # Include a non-tool answer in the four generated responses when the corpus has one.
    narrative = next((row for row in rest if not _tool_valid(row[2])), None)
    if narrative:
        first.append(narrative)
        rest.remove(narrative)
    by_task = {}
    for row in rest:
        by_task.setdefault(row[3], []).append(row)
    while by_task and len(first) < 10:
        for task in list(by_task):
            first.append(by_task[task].pop())
            if not by_task[task]:
                del by_task[task]
            if len(first) == 10:
                break
    return data["train"], first, skipped


def _groups(size, seed, epochs, accumulation):
    order = []
    for epoch in range(epochs):
        indices = list(range(size))
        random.Random(seed + epoch).shuffle(indices)
        order.extend(indices[index:index+accumulation] for index in range(0, size, accumulation))
    return order


def _schedule(optimizer, total, warmup_fraction):
    import torch

    warmup = max(1, math.ceil(total * warmup_fraction))

    def multiplier(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0., (total - step) / max(1, total - warmup + 1))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _plan(cfg):
    return {
        "seed": int(cfg.get("seed", 42)), "epochs": min(3, max(1, int(cfg.get("llm_epochs", 1)))),
        "gradient_accumulation": min(32, max(4, int(cfg.get("llm_accumulation", 4)))),
        "learning_rate": 1e-4, "optimizer": "AdamW", "warmup_fraction": .04,
    }


def _run_identity(examples, cfg):
    return {
        "plan": _plan(cfg), "requested": cfg.get("llm") or PRIMARY, "mode": cfg["mode"],
        "requested_revision": cfg.get("llm_revision"),
        "corpus": hashlib.sha256(_json(examples).encode()).hexdigest(),
        "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def _train_step(model, rows, tokenizer, context, device, optimizer, scheduler, scaler, batch):
    import torch

    model.train()
    optimizer.zero_grad(set_to_none=True)
    target_total = sum(len(row[1]) for row in rows)
    weighted_loss = 0.
    compute_tokens = 0
    for start in range(0, len(rows), batch):
        loss, count, tokens = _loss(model, rows[start:start+batch], tokenizer.pad_token_id, context, device)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite SFT loss")
        scaler.scale(loss * (count / target_total)).backward()
        weighted_loss += float(loss.detach()) * count
        compute_tokens += tokens
    scaler.unscale_(optimizer)
    gradient = torch.nn.utils.clip_grad_norm_(
        [parameter for parameter in model.parameters() if parameter.requires_grad], 1.0, error_if_nonfinite=False,
    )
    if not torch.isfinite(gradient):
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
            return None
        raise FloatingPointError("Nonfinite SFT gradient norm")
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()
    return weighted_loss / target_total, float(gradient), compute_tokens


def _fit_once(out, examples, cfg, deadline, hook, spec, hw, context, batch, adjustments):
    import numpy as np
    import torch

    identity = {**_run_identity(examples, cfg), "model": spec["id"], "revision": spec["revision"]}
    plan = identity["plan"]
    seed, epochs, accumulation = plan["seed"], plan["epochs"], plan["gradient_accumulation"]
    key = hashlib.sha256(_json(identity).encode()).hexdigest()
    root = out / "llm" / "checkpoints"
    state, packed, checkpoint = _checkpoints(root, key)
    if state:
        batch = min(batch, state["microbatch"])
        context = min(context, state["context"])
        adjustments = list(dict.fromkeys(state["adjustments"] + adjustments))
    data_context = state["data_context"] if state else min(2048, max(512, int(cfg.get("llm_max_length", 1024))))
    device = hw["device"]
    torch.cuda.reset_peak_memory_stats(device)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    model, tokenizer = _load(spec, hw)
    train_rows, validation, filtered = _data(tokenizer, examples, data_context, seed)
    if len(train_rows) < 2:
        raise ValueError("SFT requires at least two unique examples for more than a technical smoke")
    minimum_context = max(len(row[1]) for row in [*train_rows, *validation]) + 16
    context = max(context, minimum_context)
    groups = _groups(len(train_rows), seed, epochs, accumulation)
    reserve = _generation_budget(spec)
    if not state:
        typical = median(min(context, len(row[0]) + len(row[1])) for row in train_rows)
        throughput = spec["benchmark"]["tokens_per_second"]
        available_seconds = max(0., deadline - time.monotonic() - reserve * 2)
        affordable = int(available_seconds * throughput * .6 / (typical * accumulation)) if math.isfinite(deadline) else len(groups)
        # Two actual independent optimizer updates are the minimum for a non-smoke result.
        if len(groups) == 1:
            groups = [[index] for index in groups[0]]
        total = min(len(groups), max(2, affordable))
        if affordable < 2:
            return {"status": "partial_resumable", "reason": "Time budget below two measured SFT updates",
                    "trained": False, "model": spec["id"], "done": 0, "total": total, "resume": None}
        baseline = _eval(model, tokenizer, validation[:6], context, device, generate_count=4, generation_tokens=120)
        state = {
            "key": key, "identity": identity, "done": 0, "total": total, "history": [], "baseline": baseline,
            "best_loss": None, "best_step": None, "stale_evals": 0, "context": context, "data_context": data_context,
            "microbatch": batch, "adjustments": adjustments, "filtered": filtered, "precision": hw["precision"],
            "training_examples": len(train_rows), "evaluation_examples": len(validation[:6]), "trained_tokens": 0,
            "grouping": "single" if len(_groups(len(train_rows), seed, epochs, accumulation)) == 1 else "accumulated",
        }
    elif state["grouping"] == "single":
        groups = [[index] for group in groups for index in group]
    if state["context"] != context:
        state["baseline"] = _eval(model, tokenizer, validation[:6], context, device, generate_count=4, generation_tokens=120)
        if state["done"] < state["total"]:
            state.update(best_loss=None, best_step=None, stale_evals=0)
    if state["precision"] != hw["precision"]:
        adjustments = list(dict.fromkeys([*adjustments, f"precision {state['precision']} → {hw['precision']}"]))
    state.update(context=context, microbatch=batch, adjustments=adjustments, precision=hw["precision"])
    _prepare(model)
    if checkpoint:
        model = _adapter_load(model, checkpoint, True)
    else:
        model = _new_adapter(model, spec["revision"])
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable or any(parameter.requires_grad and "lora_" not in name for name, parameter in model.named_parameters()):
        raise RuntimeError("Only LoRA parameters may be trained")
    optimizer = torch.optim.AdamW(trainable, lr=plan["learning_rate"], weight_decay=.01, foreach=False)
    scheduler = _schedule(optimizer, state["total"], plan["warmup_fraction"])
    scaler = torch.amp.GradScaler("cuda", enabled=hw["precision"] == "fp16", init_scale=1024)
    if packed:
        optimizer.load_state_dict(packed["optimizer"])
        scheduler.load_state_dict(packed["scheduler"])
        if packed["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(packed["scaler"])
        _restore_rng(packed["rng"])
        del packed
    last_checkpoint = time.monotonic()
    stop = None
    interval = max(2, min(50, state["total"] // 5))
    while state["done"] < state["total"] and state["stale_evals"] < 5:
        now = time.monotonic()
        if now + reserve >= deadline:
            stop = "Time reserved for checkpoint and inference"
            break
        if _gpu_stats(device)["peak_fraction"] > spec["memory_limit"]:
            raise torch.OutOfMemoryError("Configured VRAM ceiling exceeded")
        host = _ram()
        if host["available"] < host["total"] * (1 - spec["memory_limit"]):
            stop = "Available system RAM below the configured headroom"
            break
        if _gpu_stats(device)["peak_fraction"] > spec["memory_target"] and batch > 1:
            batch = 1
            state["microbatch"] = 1
            state["adjustments"].append("microbatch reduced to 1 after crossing the VRAM target")
        values = None
        for _ in range(4):
            rows = [train_rows[index] for index in groups[state["done"]]]
            values = _train_step(model, rows, tokenizer, context, device, optimizer, scheduler, scaler, batch)
            if values is not None:
                break
        if values is None:
            raise FloatingPointError("FP16 gradient scaling could not recover")
        loss, gradient, tokens = values
        if _gpu_stats(device)["peak_fraction"] > spec["memory_limit"]:
            raise torch.OutOfMemoryError("Configured VRAM ceiling exceeded during training")
        state["done"] += 1
        state["trained_tokens"] += tokens
        metrics = {"step": state["done"], "loss": loss, "gradient_norm": gradient,
                   "tokens_per_second": tokens / max(.001, time.monotonic() - now), "lr": scheduler.get_last_lr()[0],
                   "vram": _gpu_stats(device), "ram": _ram(), "context": context, "microbatch": batch}
        final_step = state["done"] >= state["total"]
        evaluate = final_step or state["done"] % interval == 0
        improved = False
        if evaluate:
            assessment = _eval(model, tokenizer, validation[:6], context, device)
            metrics["validation_loss"] = assessment["loss"]
            improved = state["best_loss"] is None or assessment["loss"] < state["best_loss"] - 1e-4
            if improved:
                state.update(best_loss=assessment["loss"], best_step=state["done"], stale_evals=0)
            else:
                state["stale_evals"] += 1
        if evaluate or len(state["history"]) < 20 or state["done"] % 10 == 0:
            state["history"].append(metrics)
        publish = not final_step and state["stale_evals"] < 5 and now - last_checkpoint >= 20 * 60
        if improved or publish or final_step or state["stale_evals"] >= 5:
            checkpoint = _save_local(root, model, state, optimizer, scheduler, scaler, improved)
        if hook:
            hook(state["done"], state["total"], metrics, publish)
        if publish:
            last_checkpoint = time.monotonic()
    if stop and state["done"] > 0:
        if state["best_step"] is None:
            state["best_step"] = state["done"]
            state["best_loss"] = _eval(model, tokenizer, validation[:6], context, device)["loss"]
            improved = True
        else:
            improved = False
        checkpoint = _save_local(root, model, state, optimizer, scheduler, scaler, improved)
        if hook:
            hook(state["done"], state["total"], state["history"][-1], True)
    summary = {
        "trained": False, "model": spec["id"], "revision": spec["revision"], "done": state["done"],
        "total": state["total"], "resume": str(checkpoint.relative_to(out)) if checkpoint else None, "metrics": state,
    }
    if stop or time.monotonic() >= deadline:
        return {**summary, "status": "partial_resumable", "reason": stop or "Inference deadline reached"}

    best = _read(root / "index.json")["best"]
    del model, optimizer, trainable, scheduler, scaler
    _release()
    model, tokenizer = _load(spec, hw)
    model = _adapter_load(model, root / best, False)
    verification = _eval(model, tokenizer, validation[:6], context, device, generate_count=4, generation_tokens=120)
    if not verification["generation_examples"]:
        raise RuntimeError("No generation was attempted after reloading the saved adapter")
    prompt = tokenizer.encode(_render(tokenizer, _probe_conversation(), True), add_special_tokens=False)
    verification["live_region_tool"] = _exercise_tool(out, _generation(model, tokenizer, prompt, context, 72))
    summary["metrics"]["after_reload"] = verification
    summary["metrics"]["stopping_reason"] = "early_stopping" if state["stale_evals"] >= 5 else "budgeted_updates_completed"
    result = {**summary, "status": "ok", "trained": True, "adapter": "llm/adapter"}
    adapter_dir = out / "llm" / "adapter"
    if adapter_dir.exists():
        raise FileExistsError("Adapter export already exists for a different or incomplete run")
    temp = Path(tempfile.mkdtemp(prefix=".adapter-", dir=adapter_dir.parent))
    try:
        for filename in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copyfile(root / best / filename, temp / filename)
        tokenizer.save_pretrained(temp)
        _write(temp / "metadata.json", {"identity": identity, "spec": spec, "context": context, "plan": plan,
                                       "best_step": state["best_step"], "after_reload": verification,
                                       "completed_result": result})
        os.replace(temp, adapter_dir)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return result


def train(out: Path, examples: list[dict], cfg: dict, deadline: float, hook=None) -> dict:
    """Budgeted local QLoRA. The deadline is an absolute monotonic time."""
    import torch

    out = Path(out)
    cfg = {"mode": "SMOKE", **cfg}
    status_file = out / "llm_status.json"
    registry_file = out / "model_registry.json"
    root = out / "llm" / "checkpoints"
    metadata = out / "llm" / "adapter" / "metadata.json"
    if metadata.exists() and cfg["mode"] != "SMOKE":
        saved = _read(metadata)
        identity = _run_identity(examples, cfg)
        if all(saved["identity"].get(key) == value for key, value in identity.items()):
            result = saved["completed_result"]
            _write(status_file, result)
            _register_adapter(registry_file, metadata.parent, result)
            return result
    registry = _read(registry_file) if registry_file.exists() else probe(out, cfg)
    hw = _hardware()
    previous_gpu = registry.get("hardware", {}).get("gpu")
    moved_to_gpu = hw["gpu"] and not previous_gpu
    needs_full_probe = hw["gpu"] and registry["mode"] == "SMOKE" and cfg["mode"] != "SMOKE"
    if registry["requested"] != (cfg.get("llm") or PRIMARY) or moved_to_gpu or needs_full_probe:
        registry = probe(out, cfg)
    model = registry.get("selected")
    if model and model.get("id") in PINNED:
        pin = (cfg.get("llm_revision") if model["id"] == registry["requested"] else None) or PINNED[model["id"]]
        if model.get("revision") != pin:
            raise RuntimeError("Ревизия весов расходится с манифестом сборки")
    if cfg["mode"] == "SMOKE":
        result = {"status": "smoke_ok" if model else "skipped", "trained": False, "model": model["id"] if model else None,
                  "metrics": model.get("benchmark") if model else None, "reason": registry.get("reason"), "resume": None}
    elif not model:
        result = {"status": registry["status"], "trained": False, "model": None, "reason": registry.get("reason"),
                  "resume": "llm/checkpoints/index.json" if (root / "index.json").exists() else None}
    else:
        if not hw["gpu"]:
            result = {"status": "skipped", "trained": False, "model": model["id"], "reason": "CUDA GPU unavailable",
                      "resume": "llm/checkpoints/index.json" if (root / "index.json").exists() else None}
            _write(status_file, result)
            return result
        model = {**model, "memory_target": float(cfg.get("memory_target", model["memory_target"])),
                 "memory_limit": float(cfg.get("memory_limit", model["memory_limit"]))}
        context = min(2048, max(512, int(cfg.get("llm_max_length", 1024))))
        batch = min(4, max(1, int(cfg.get("llm_microbatch", 1))))
        adjustments = []
        result = None
        for _ in range(4):
            if time.monotonic() >= deadline:
                break
            try:
                result = _fit_once(out, examples, cfg, deadline, hook, model, hw, context, batch, adjustments)
                break
            except torch.OutOfMemoryError as exc:
                adjustments.append(_exception(exc))
                batch = 1
                context = max(336, context * 3 // 4)
                adjustments.append(f"OOM retry with context {context} and microbatch {batch}")
            except Exception as exc:
                from .storage import StorageError
                if isinstance(exc, StorageError):
                    raise
                result = {"status": "failed", "trained": False, "model": model["id"], "reason": _exception(exc)}
                break
            finally:
                _release()
        if result is None:
            result = {"status": "partial_resumable", "trained": False, "model": model["id"],
                      "reason": "Deadline reached or CUDA memory retries exhausted", "adjustments": adjustments}
        if "resume" not in result:
            result["resume"] = "llm/checkpoints/index.json" if (root / "index.json").exists() else None
    _write(status_file, result)
    if result.get("trained"):
        _register_adapter(registry_file, metadata.parent, result)
        if hook:
            hook(result["done"], result["total"], result["metrics"]["after_reload"], True)
    return result


def _register_adapter(registry_file, adapter, result):
    registry = _read(registry_file)
    config = _read(adapter / "adapter_config.json")
    registry["adapter"] = {
        "path": result["adapter"], "base": result["model"], "revision": result["revision"],
        "license": registry["selected"]["license"], "r": config["r"], "alpha": config["lora_alpha"],
        "dropout": config["lora_dropout"], "target_modules": config["target_modules"],
        "precision": result["metrics"]["precision"], "best_step": result["metrics"]["best_step"],
        "reload": result["metrics"]["after_reload"],
    }
    _write(registry_file, registry)


def generate(out: Path, messages: list[dict], max_new_tokens=192, *, expert=None) -> str:
    """Generate a local reply from the verified adapter, or a requested eligible expert."""
    with _INFERENCE_LOCK:
        return _route(Path(out), messages, max_new_tokens, expert)


def _route(out, messages, max_new_tokens, expert):
    adapter = out / "llm" / "adapter"
    metadata = _read(adapter / "metadata.json")
    hw = _hardware()
    if not hw["gpu"]:
        raise RuntimeError("CUDA GPU unavailable for the quantized advisor")
    count = int(max_new_tokens)
    if count < 1:
        raise ValueError("max_new_tokens must be positive")
    if expert:
        path = out / "model_registry.json"
        registry = _read(path)
        spec = registry["models"].get(expert, {})
        if (expert == metadata["spec"]["id"] or expert not in registry["experts"]
                or expert in LARGE_EXPERTS or spec.get("status") not in {"eligible_lazy", "ready_expert"}):
            raise RuntimeError(f"Independent expert unavailable: {expert}")
        reason = _expert_headroom(spec, hw)
        if reason:
            raise RuntimeError(reason)
        try:
            response = _generate_from(dict(spec), hw, messages, metadata["context"], count)
        except Exception as exc:
            spec.update(status="eligible_lazy", last_error=_exception(exc))
            _write(path, registry)
            raise
        spec.update(status="ready_expert", generated=True)
        spec.pop("last_error", None)
        _write(path, registry)
        return response
    return _generate_from(metadata["spec"], hw, messages, metadata["context"], count, adapter)


def _generate_from(spec, hw, messages, context, count, adapter=None):
    import torch

    torch_device = hw["device"]
    model = None
    try:
        torch.cuda.reset_peak_memory_stats(torch_device)
        model, tokenizer = _load(spec, hw, tokenizer_dir=adapter)
        if adapter:
            model = _adapter_load(model, adapter, False)
        model.eval()
        prompt = tokenizer.encode(_render(tokenizer, messages, True), add_special_tokens=False)
        text = _generation(model, tokenizer, prompt, context, count)
        memory = _gpu_stats(torch_device)
        if memory["peak_fraction"] > spec["memory_limit"]:
            raise RuntimeError("Inference exceeded the configured CUDA memory ceiling")
        return text
    finally:
        del model
        _release()
