"""Inference backends for the MonkeyOCRv2 -> RAGFlow adapter.

The official parsing pipeline (``core_runner.py``) only ships vLLM backends and
imports ``vllm`` unconditionally at module import time.  This module provides:

1. ``load_core_runner()`` -- imports the official ``core_runner`` module,
   registering lightweight stub modules for ``vllm`` and
   ``modeling.modeling_monkeyocrv2_vllm`` when vLLM is not installed, so the
   (backend-agnostic) streaming pipeline can be reused as a library.
2. ``MonkeyOCRv2_HFParsing`` -- a plain HuggingFace ``transformers`` backend
   exposing the same ``batch_inference()`` / ``close()`` interface as the
   official backends.  Suitable for demos and small deployments; for
   production throughput use the official vLLM server (``serve.py``) and point
   this adapter at it via ``--server-url``.
3. ``AdapterBackendManager`` -- duck-type replacement for
   ``core_runner.BackendManager`` that instantiates the HF backend locally or
   delegates to the official HTTP server backend when ``server_url`` is set.
"""

from __future__ import annotations

import copy
import os
import sys
import threading
import types
import warnings
from pathlib import Path

import torch

def _default_parsing_dir() -> Path:
    """Locate the official ``parsing/`` directory.

    Preferred layout: this adapter lives inside the MonkeyOCRv2 repo
    (``<repo>/ragflow_adapter/``), so ``parsing/`` is a sibling.  Fall back
    to the legacy workspace layout (``<workspace>/MonkeyOCRv2/parsing``).
    """
    here = Path(__file__).resolve().parent
    for candidate in (here.parent / "parsing", here.parent.parent / "MonkeyOCRv2" / "parsing"):
        if (candidate / "core_runner.py").is_file():
            return candidate
    return here.parent / "parsing"


def _vllm_available() -> bool:
    """True only if a *real* vLLM is installed (not our stub)."""
    try:
        import importlib.util

        module = sys.modules.get("vllm")
        if module is not None:
            return bool(getattr(module, "__file__", None))
        return importlib.util.find_spec("vllm") is not None
    except Exception:
        return False


def _install_vllm_stub() -> None:
    """Register a minimal ``vllm`` module so ``core_runner`` imports cleanly."""
    if _vllm_available() or "vllm" in sys.modules:
        return

    stub = types.ModuleType("vllm")

    class SamplingParams:  # duck-type used only by the vLLM local backend
        def __init__(self, max_tokens=None, temperature=None, top_p=None, **kwargs):
            self.max_tokens = max_tokens
            self.temperature = temperature
            self.top_p = top_p
            for key, value in kwargs.items():
                setattr(self, key, value)

        def clone(self):
            return copy.deepcopy(self)

    stub.SamplingParams = SamplingParams
    stub.AsyncLLMEngine = None
    stub.AsyncEngineArgs = None
    sys.modules["vllm"] = stub


def _install_vllm_model_stub() -> None:
    """Pre-seed ``modeling.modeling_monkeyocrv2_vllm`` (imported by core_runner L1)."""
    if _vllm_available():
        return
    name = "modeling.modeling_monkeyocrv2_vllm"
    if name in sys.modules:
        return
    import importlib

    pkg = importlib.import_module("modeling")
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    setattr(pkg, "modeling_monkeyocrv2_vllm", mod)


def resolve_parsing_dir(parsing_dir: str | os.PathLike | None = None) -> Path:
    path = Path(
        parsing_dir
        or os.environ.get("MONKEYOCR_PARSING_DIR")
        or _default_parsing_dir()
    ).expanduser().resolve()
    if not (path / "core_runner.py").is_file():
        raise FileNotFoundError(
            f"core_runner.py not found under {path}. Set MONKEYOCR_PARSING_DIR "
            "or pass --parsing-dir to the MonkeyOCRv2 `parsing/` directory."
        )
    return path


def load_core_runner(parsing_dir: str | os.PathLike | None = None):
    """Import the official ``core_runner`` module (with vLLM stubs if needed)."""
    parsing_dir = resolve_parsing_dir(parsing_dir)
    _install_vllm_stub()
    if str(parsing_dir) not in sys.path:
        sys.path.insert(0, str(parsing_dir))
    _install_vllm_model_stub()
    import core_runner

    return core_runner


class MonkeyOCRv2_HFParsing:
    """HuggingFace transformers backend with the official backend interface."""

    def __init__(
        self,
        model_path: str,
        device: str | None = None,
        attn_implementation: str | None = None,
    ):
        from transformers import AutoModelForCausalLM, AutoProcessor

        self.model_path = model_path
        self.model_name = os.path.basename(str(model_path).rstrip("/"))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        use_cuda = self.device.startswith("cuda")

        if attn_implementation is None:
            try:
                import flash_attn  # noqa: F401

                attn_implementation = "flash_attention_2"
            except Exception:
                attn_implementation = "sdpa"

        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            dtype=torch.bfloat16 if use_cuda else torch.float32,
            attn_implementation=attn_implementation,
            device_map=self.device if use_cuda else None,
        )
        self.model.eval()
        self._lock = threading.Lock()
        self._closed = False

    def _generate_one(
        self,
        image,
        question: str,
        min_pixels=None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> str:
        """Single-image inference, strictly following ``parsing/core_runner.py``.

        * Image resize: ``core_runner.load_image`` with ``MOCR2_MAX_PIXELS``
          (same as both official backends, core_runner.py L282/L390).
        * Prompt envelope: ``core_runner.build_vllm_prompt`` (L87), the single
          prompt constructor shared by every parsing/ entrypoint (CLI,
          FastAPI, Gradio demo, local and server vLLM backends).
        * The rendered prompt equals the model's bundled chat_template.jinja
          output for the same system+user messages (verified byte-identical).
        """
        import core_runner  # already imported via load_core_runner()

        max_pixels = (
            int(os.environ["MOCR2_MAX_PIXELS"])
            if os.environ.get("MOCR2_MAX_PIXELS")
            else None
        )
        image = core_runner.load_image(
            image, max_pixels=max_pixels, min_pixels=min_pixels
        )
        prompt = core_runner.build_vllm_prompt(question)

        inputs = self.processor(
            text=[prompt], images=[image], padding=True, return_tensors="pt"
        )
        inputs = {
            k: (
                v.to(self.device, torch.bfloat16)
                if v.is_floating_point() and self.device.startswith("cuda")
                else v.to(self.device)
            )
            for k, v in inputs.items()
        }

        gen_kwargs = {"max_new_tokens": max_tokens or 10000}
        if temperature and temperature > 0:
            gen_kwargs.update(
                do_sample=True, temperature=temperature, top_p=top_p or 0.95
            )
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **gen_kwargs)
        new_ids = output_ids[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_ids, skip_special_tokens=True)[0]

    def batch_inference(
        self,
        images,
        questions,
        min_pixels=None,
        max_tokens: int = None,
        temperature: float = None,
        top_p: float = None,
        concurrency: int | None = None,
    ):
        if not images:
            return []
        if len(images) != len(questions):
            raise ValueError("images and questions must contain the same number of items.")
        if self._closed:
            raise RuntimeError("HF backend has already been closed.")
        # HF generate is not thread-safe; serialize all GPU calls.
        with self._lock:
            return [
                self._generate_one(
                    image, question, min_pixels, max_tokens, temperature, top_p
                )
                for image, question in zip(images, questions)
            ]

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            del self.model
            del self.processor
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class AdapterBackendManager:
    """Duck-type replacement for ``core_runner.BackendManager``.

    Picks the HTTP server backend when ``server_url`` is configured (works
    against the official vLLM ``serve.py``, no local vLLM install needed),
    otherwise falls back to the local HF transformers backend.
    """

    def __init__(self, parsing_dir: str | os.PathLike | None = None):
        self.parsing_dir = resolve_parsing_dir(parsing_dir)
        self._lock = threading.RLock()
        self._cached_key = None
        self._cached = None

    def get(self, config):
        core_runner = load_core_runner(self.parsing_dir)
        with self._lock:
            key = (
                "server" if config.server_url else "hf",
                config.server_url,
                config.served_model_name,
                str(Path(config.model_path).expanduser().resolve()),
                bool(config.skip_preprocess),
                int(config.preprocess_batch_size),
            )
            if self._cached_key != key:
                self._close_cached()
                core_runner.configure_runtime(config)
                if config.server_url:
                    model = core_runner.MonkeyOCRv2_ServerParsing(
                        config.server_url,
                        model_name=config.served_model_name,
                        timeout=config.request_timeout,
                        http_max_retries=config.http_max_retries,
                        http_retry_backoff=config.http_retry_backoff,
                    )
                    print(
                        f"[adapter] Using MonkeyOCRv2 server backend: "
                        f"{config.server_url} model={config.served_model_name}"
                    )
                else:
                    if not _vllm_available():
                        warnings.warn(
                            "vLLM is not installed; using the HuggingFace "
                            "transformers backend (demo/small-scale use). For "
                            "production, run the official vLLM serve.py and "
                            "pass --server-url.",
                            RuntimeWarning,
                        )
                    model = MonkeyOCRv2_HFParsing(config.model_path)
                    print(f"[adapter] Using HF backend with model: {config.model_path}")
                preprocessor = None
                if not config.skip_preprocess:
                    preprocessor = core_runner.Preprocessor(
                        config.model_path, batch_size=config.preprocess_batch_size
                    )
                self._cached = (preprocessor, model)
                self._cached_key = key
            return self._cached

    def _close_cached(self):
        if self._cached is None:
            return
        preprocessor, model = self._cached
        for obj in (preprocessor, model):
            close = getattr(obj, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        self._cached = None
        self._cached_key = None

    def close(self):
        with self._lock:
            self._close_cached()
