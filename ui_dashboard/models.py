"""Load Qwen2.5-3B once and switch between Base, Final SFT and DPO.

Both adapters sit on the same base model, so memory holds one copy of the
weights. The model loads on the first request, not at start-up.
"""
import json
import shutil
import threading
import time
import zipfile
from pathlib import Path

from src.data_prep import SYSTEM_PROMPT, build_prompt, normalize_text, truncate_tokens

from . import config
from .checks import lead_1

# The instruction used by inference notebooks 06 and 07 (the reported test scores).
STRICT_PROMPT = """
لخّص المقال التالي في جملة واحدة موجزة باللغة العربية الفصحى.

التزم بالتعليمات التالية بدقة:
- استخرج الحدث الرئيسي للمقال.
- استخدم المعلومات المذكورة في المقال فقط.
- لا تستخدم معلوماتك السابقة أو معلومات من خارج المقال.
- حافظ على أسماء الأشخاص والجهات والأماكن كما وردت.
- حافظ على الأرقام والتواريخ ووحدات القياس ومعانيها.
- لا تغير هوية الشخص الذي قام بالفعل أو الشخص الذي وقع عليه الفعل.
- لا تغير العلاقة بين الأسباب والنتائج.
- لا تحول الاحتمالات أو التوقعات أو الادعاءات إلى حقائق مؤكدة.
- لا تذكر أي معلومة لا يدعمها المقال.
- استخدم اللغة العربية فقط.

اكتب الملخص مباشرة دون مقدمة أو شرح.

المقال:
{article}
"""

SYSTEMS = {
    "lead1": "Lead-1",
    "base": "Zero-shot (Base 3B)",
    "sft": "Final SFT 3B",
    "dpo": "DPO 3B",
}
PROMPTS = {"strict": "Strict prompt (notebooks 06/07)", "training": "Training prompt (train_sft)"}


def _resolve_adapter(path):
    """Return a folder with adapter_config.json. Accepts a folder or a Kaggle ZIP."""
    path = Path(path)
    if path.is_dir():
        configs = sorted(path.rglob("adapter_config.json"), key=lambda p: len(p.parts))
        return configs[0].parent if configs else None
    archive = path if path.suffix == ".zip" else path.with_suffix(".zip")
    if not archive.is_file():
        return None
    target = archive.with_suffix("")
    if not any(target.rglob("adapter_config.json")):
        with zipfile.ZipFile(archive) as zf:
            members = [m for m in zf.namelist() if m.endswith("adapter_config.json")]
            if not members:
                return None
            prefix = min(members, key=len).rsplit("adapter_config.json", 1)[0]
            target.mkdir(parents=True, exist_ok=True)
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                with zf.open(prefix + name) as src, (target / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    return target


def _revision():
    """Pin the Hub revision; a local model folder (BASE_MODEL=path) has no revision."""
    return {} if Path(config.BASE_MODEL).is_dir() else {"revision": config.BASE_REVISION}


class ModelRunner:
    def __init__(self):
        self._lock = threading.Lock()
        self.model = None
        self.tokenizer = None
        self.adapters = {}
        self.device = None
        self.error = None
        self.tokenizer_only = None

    # ------------------------------------------------------------ status
    def adapter_paths(self):
        return {"sft": _resolve_adapter(config.SFT_ADAPTER), "dpo": _resolve_adapter(config.DPO_ADAPTER)}

    def available(self):
        """Which systems can answer right now (or after loading)."""
        paths = self.adapter_paths()
        return {
            "lead1": True,
            "base": config.ENABLE_MODELS,
            "sft": config.ENABLE_MODELS and paths["sft"] is not None,
            "dpo": config.ENABLE_MODELS and paths["dpo"] is not None,
        }

    def status(self):
        paths = self.adapter_paths()
        return {
            "models_enabled": config.ENABLE_MODELS,
            "loaded": self.model is not None,
            "device": self.device,
            "base_model": config.BASE_MODEL + ("" if Path(config.BASE_MODEL).is_dir() else f"@{config.BASE_REVISION[:8]}"),
            "sft_adapter": str(paths["sft"]) if paths["sft"] else f"missing: {config.SFT_ADAPTER}",
            "dpo_adapter": str(paths["dpo"]) if paths["dpo"] else f"missing: {config.DPO_ADAPTER}",
            "error": self.error,
        }

    # ------------------------------------------------------------ loading
    def _load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}.get(
            config.MODEL_DTYPE, torch.float16 if self.device == "cuda" else torch.bfloat16)
        self.tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL, **_revision())
        model = AutoModelForCausalLM.from_pretrained(
            config.BASE_MODEL, **_revision(), dtype=dtype,
            device_map={"": 0} if self.device == "cuda" else None, low_cpu_mem_usage=True)
        paths = self.adapter_paths()
        found = [(name, p) for name, p in paths.items() if p is not None]
        if found:
            from peft import PeftModel
            name, path = found[0]
            self._check_base(path)
            model = PeftModel.from_pretrained(model, str(path), adapter_name=name)
            for name, path in found[1:]:
                self._check_base(path)
                model.load_adapter(str(path), adapter_name=name)
            self.adapters = {name: str(path) for name, path in found}
        self.model = model.eval()

    @staticmethod
    def _check_base(path):
        base = json.loads((Path(path) / "adapter_config.json").read_text()).get("base_model_name_or_path", "")
        if base and Path(base).name != Path(config.BASE_MODEL).name:
            raise ValueError(f"{path} was trained on {base}, not {config.BASE_MODEL}.")

    def tokenizer_for_truncation(self):
        if self.tokenizer is not None:
            return self.tokenizer
        if self.tokenizer_only is None:
            from transformers import AutoTokenizer
            self.tokenizer_only = AutoTokenizer.from_pretrained(config.BASE_MODEL, **_revision())
        return self.tokenizer_only

    # ------------------------------------------------------------ inference
    def prepare(self, raw_text):
        """Same input pipeline as the data files: clean, then cut at 1024 Qwen tokens."""
        text = normalize_text(raw_text)
        try:
            return truncate_tokens(text, config.MAX_INPUT_TOKENS, self.tokenizer_for_truncation())
        except Exception:  # tokenizer not downloadable: keep the cleaned text
            return text, False

    def summarize(self, raw_text, system="sft", prompt="strict"):
        """Returns dict(summary, system, article, truncated, seconds)."""
        started = time.time()
        if system == "lead1":
            article = normalize_text(raw_text)
            return {"summary": lead_1(article), "system": system, "article": article,
                    "truncated": False, "seconds": round(time.time() - started, 2)}
        if not self.available().get(system):
            raise RuntimeError(f"{SYSTEMS.get(system, system)} is not available. "
                               "Check the adapter path on the status tab.")
        with self._lock:
            try:
                self._load()
                self.error = None
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                raise
            article, truncated = self.prepare(raw_text)
            summary = self._generate(article, system, prompt)
        return {"summary": summary, "system": system, "article": article,
                "truncated": truncated, "seconds": round(time.time() - started, 1)}

    def _generate(self, article, system, prompt):
        import torch

        if prompt == "training":
            messages = build_prompt(article)
        else:
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": STRICT_PROMPT.format(article=article.strip())}]
        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True,
        ).to(self.model.device)
        kwargs = dict(max_new_tokens=config.MAX_NEW_TOKENS, do_sample=False,
                      pad_token_id=self.tokenizer.pad_token_id)
        with torch.inference_mode():
            if system == "base" or not hasattr(self.model, "set_adapter"):
                if hasattr(self.model, "disable_adapter"):
                    with self.model.disable_adapter():
                        output = self.model.generate(**inputs, **kwargs)
                else:
                    output = self.model.generate(**inputs, **kwargs)
            else:
                self.model.set_adapter(system)
                output = self.model.generate(**inputs, **kwargs)
        answer = output[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(answer, skip_special_tokens=True).strip()


runner = ModelRunner()
