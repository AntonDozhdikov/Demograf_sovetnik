import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from total_demography import advisor, llm


class TestAdvisorProtocols(unittest.TestCase):
    def test_strict_json_and_nested_tool_arguments(self):
        for raw in ('{"tool":"get_region_state","tool":"get_budget_balance","args":{"region":0}}',
                    '{"tool":"get_action_cost","args":{"region":0,"scale":1e999}}', '[]'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                llm._parse_object(raw)
        item = {"action_id": "F06", "scale": 20}
        call = {"tool": "compare_policy_packages", "args": {"region": 0, "packages": [[item], []]}}
        self.assertTrue(llm._tool_valid(call))
        for bad in ({"action_id": [], "scale": 20}, {"action_id": "F06", "scale": True},
                    {"action_id": "F06", "scale": float("inf")}, ["F06", 20]):
            call["args"]["packages"] = [[bad], []]
            self.assertFalse(llm._tool_valid(call))
        self.assertFalse(llm._tool_valid({"tool": "simulate_scenario", "args": {"region": 0, "scenario": "unknown"}}))

    def test_automatic_light_expert_and_large_metadata_never_load_large_weights(self):
        gib = 1 << 30
        hardware = {"gpu": "fixture", "capability": [8, 9], "vram_total": 24*gib, "vram_free": 23*gib,
                    "ram": {"total": 24*gib, "available": 20*gib}}

        def revision(model_id, cfg, revision=None):
            return {"id": model_id, "status": "verified", "weights": {"model.safetensors": gib}, "memory_limit": .84}

        with tempfile.TemporaryDirectory() as output, patch.object(llm, "_hardware", return_value=hardware), \
                patch.object(llm, "_versions", return_value={"bitsandbytes": "fixture"}), \
                patch.object(llm, "_revision", side_effect=revision), patch.object(llm, "_release"), \
                patch.object(llm, "_smoke", return_value={}) as smoke:
            result = llm.probe(Path(output), {"mode": "FULL_BUDGETED_12H"})
        self.assertEqual(result["experts"], [llm.LIGHT_EXPERT])
        self.assertEqual(result["models"][llm.LIGHT_EXPERT]["status"], "eligible_lazy")
        for model in llm.LARGE_EXPERTS:
            self.assertEqual(result["models"][model]["status"], "deferred")
        self.assertEqual(smoke.call_args.args[0]["id"], llm.PRIMARY)
        self.assertEqual(smoke.call_count, 1)

    def test_expert_failure_does_not_masquerade_as_independent_primary_response(self):
        gib = 1 << 30
        hardware = {"gpu": "fixture", "vram_total": 24*gib, "vram_free": 23*gib,
                    "ram": {"total": 24*gib, "available": 20*gib}}
        spec = {"id": llm.LIGHT_EXPERT, "status": "eligible_lazy", "memory_limit": .84,
                "weights": {"model.safetensors": gib}}
        with tempfile.TemporaryDirectory() as temporary, patch.object(llm, "_hardware", return_value=hardware), \
                patch.object(llm, "_generate_from", side_effect=RuntimeError("test expert load")) as generate:
            root = Path(temporary)
            llm._write(root / "model_registry.json", {"experts": [spec["id"]], "models": {spec["id"]: spec}})
            llm._write(root / "llm/adapter/metadata.json", {"spec": {"id": llm.PRIMARY}, "context": 512})
            with self.assertRaisesRegex(RuntimeError, "test expert load"):
                llm.generate(root, [], expert=spec["id"])
            generate.assert_called_once_with(spec, hardware, [], 512, 192)
            result = llm._read(root / "model_registry.json")["models"][spec["id"]]
            self.assertEqual(result["status"], "eligible_lazy")
            self.assertIn("test expert load", result["last_error"])

    def test_retrieval_cites_exact_source_without_writing_an_index(self):
        with tempfile.TemporaryDirectory() as output:
            root = Path(output)
            cited = advisor.retrieve(root, "law_414")
            self.assertEqual(cited[0]["evidence_id"], "law_414")
            self.assertTrue(cited[0]["revision"])
            self.assertTrue(cited[0]["url"].startswith("https://"))
            self.assertFalse((root / "advisor/index.json").exists())


class TestTextSFT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from transformers import Qwen3_5ForCausalLM
            import peft
        except (ImportError, ModuleNotFoundError) as exc:
            raise unittest.SkipTest(f"Optional LLM dependencies unavailable: {exc}") from exc
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch

        torch.set_num_threads(cls.threads)

    def test_text_backbone_and_adapter_resume(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig

        torch.manual_seed(27)
        config = Qwen3_5TextConfig(
            vocab_size=32, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
            linear_conv_kernel_dim=2, layer_types=["linear_attention", "full_attention"],
            rope_parameters={"rope_type": "default", "rope_theta": 10000., "mrope_section": [2, 1, 1]},
            eos_token_id=1, pad_token_id=0, tie_word_embeddings=True,
        )
        vision = Qwen3_5VisionConfig(
            depth=1, hidden_size=32, intermediate_size=48, num_heads=2,
            out_hidden_size=32, num_position_embeddings=16,
        )
        original = Qwen3_5ForConditionalGeneration(
            Qwen3_5Config(text_config=config, vision_config=vision, tie_word_embeddings=True),
        )
        words = ["[PAD]", "[EOS]", "[UNK]", "user", "assistant", "think", "Запрос", "tool", "args",
                 "get_region_state", "region", "0", "1", "2", '"', "{", "}", ":"]
        backend = Tokenizer(WordLevel(vocab={word: index for index, word in enumerate(words)}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]",
        )
        tokenizer.chat_template = (
            "{% for m in messages %}{{ m.role }} "
            "{% if m.role == 'assistant' %}think {% endif %}{{ m.content }} [EOS] {% endfor %}"
            "{% if add_generation_prompt %}assistant think {% endif %}"
        )
        messages = [{"role": "user", "content": "Запрос"}]
        examples = [
            {"messages": [{"role": "user", "content": "Запрос " + str(index)},
                          {"role": "assistant", "content": llm._json({
                "tool": "get_region_state", "args": {"region": index},
            })}], "split": "train" if index == 0 else "validation", "task": "tool"}
            for index in range(2)
        ]
        train, validation, _ = llm._data(tokenizer, examples, 64, 1)
        self.assertEqual(len(train), 1)
        self.assertEqual(len(validation), 1)
        prompt = llm._render(tokenizer, examples[0]["messages"][:-1], True)
        self.assertEqual(train[0][0], tokenizer.encode(prompt, add_special_tokens=False))
        self.assertEqual(train[0][1][-1], tokenizer.eos_token_id)
        self.assertTrue(llm._tool_valid(train[0][2]))
        self.assertFalse(llm._tool_valid({"tool": "get_region_state", "args": {"region": True}}))
        self.assertFalse(llm._tool_valid({"tool": "get_region_state", "args": {"region": 18}}))

        work = Path(os.environ.get("TEST_TMPDIR", "work"))
        work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="llm-test-", dir=work) as temporary:
            temporary = Path(temporary)
            base = temporary / "base"
            original.save_pretrained(base)
            model = llm._text_base(str(base), {"local_files_only": True, "token": False})
            self.assertTrue(torch.equal(
                original.model.language_model.layers[0].linear_attn.in_proj_qkv.weight,
                model.model.layers[0].linear_attn.in_proj_qkv.weight,
            ))
            self.assertFalse(any("visual" in name for name, _ in model.named_modules()))
            llm._prepare(model)
            model = llm._new_adapter(model)
            trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
            self.assertTrue(trainable)
            targets = {name.split(".")[-1] for name, module in model.named_modules() if hasattr(module, "lora_A")}
            self.assertTrue({"in_proj_qkv", "q_proj", "gate_proj"}.issubset(targets))
            self.assertNotIn("lm_head", targets)
            optimizer = torch.optim.AdamW(trainable, lr=1e-3)
            scheduler = llm._schedule(optimizer, 4, .04)
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            loss, gradient, seen = llm._train_step(model, train, tokenizer, 64, "cpu", optimizer, scheduler, scaler, 1)
            self.assertGreater(loss, 0)
            self.assertGreater(gradient, 0)
            self.assertGreater(seen, len(train[0][1]))
            state = {"done": 1, "key": "fixture"}
            saved = llm._save_local(temporary / "resume", model, state, optimizer, scheduler, scaler, best=True)
            after_checkpoint = random.random()
            state, restored, path = llm._checkpoints(temporary / "resume", "fixture")
            self.assertEqual(saved, path)
            self.assertEqual(state["done"], 1)
            self.assertTrue(restored["optimizer"]["state"])
            self.assertEqual(restored["scheduler"]["last_epoch"], 1)
            llm._restore_rng(restored["rng"])
            self.assertEqual(random.random(), after_checkpoint)

            reloaded = llm._text_base(str(base), {"local_files_only": True, "token": False})
            reloaded = llm._adapter_load(reloaded, path, False)
            for original_weight, restored_weight in zip(model.parameters(), reloaded.parameters()):
                self.assertTrue(torch.equal(original_weight, restored_weight))
            result = llm._eval(reloaded, tokenizer, validation, 64, "cpu", generate_count=1, generation_tokens=3)
            self.assertGreater(result["loss"], 0)
            self.assertEqual(result["generation_examples"], 1)

    def test_reserve_qwen3_uses_the_same_text_loader(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        config = Qwen3Config(
            hidden_size=32, intermediate_size=48, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, head_dim=16, vocab_size=32, tie_word_embeddings=True,
        )
        work = Path(os.environ.get("TEST_TMPDIR", "work"))
        work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="llm-reserve-test-", dir=work) as temporary:
            original = Qwen3ForCausalLM(config)
            original.save_pretrained(temporary)
            loaded = llm._text_base(temporary, {"local_files_only": True, "token": False})
            self.assertTrue(torch.equal(original.model.layers[0].self_attn.q_proj.weight,
                                        loaded.model.layers[0].self_attn.q_proj.weight))


if __name__ == "__main__":
    unittest.main()


def test_pinned_qwen_shards_and_standard_transformers_names():
    from types import SimpleNamespace
    names=['model.safetensors-00001-of-00002.safetensors','model.safetensors-00002-of-00002.safetensors']
    for group in (names,['model-00001-of-00001.safetensors'],['model.safetensors']):
        info=SimpleNamespace(card_data=SimpleNamespace(license='apache-2.0'),private=False,gated=False,
             sha=llm.PINNED[llm.PRIMARY],config={'model_type':'qwen3_5'},
             siblings=[SimpleNamespace(rfilename=k,size=1024) for k in group+['model.safetensors.index.json','consolidated.safetensors']])
        with patch('huggingface_hub.HfApi.model_info',return_value=info):
            assert list(llm._revision(llm.PRIMARY,{})['weights'])==group
