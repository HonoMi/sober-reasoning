import os
import lighteval
import torch
import functools
import logging
import re
import tempfile
from lighteval.logging.evaluation_tracker import EvaluationTracker
from lighteval.models.vllm.vllm_model import VLLMModelConfig
from lighteval.models.model_input import GenerationParameters
from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters
# from lighteval.utils.utils import EnvConfig
from datetime import datetime
import argparse
import json
from fsspec import url_to_fs
from packaging.version import InvalidVersion, Version

from chat_template_lib import get_instruction

__version__ = f"2.0_lighteval@{lighteval.__version__}"
logger = logging.getLogger(__name__)
_HARMONY_FINAL_PREFIX_RE = re.compile(r"^\s*(?:assistant\s+)?final\b[:\s]*", re.IGNORECASE)


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def normalize_parallel_type(parallel_type: str) -> str:
    normalized = parallel_type.lower().replace("-", "_")
    if normalized in {"data_parallel", "data", "dp"}:
        return "data_parallel"
    if normalized in {"model_parallel", "tensor_parallel", "tensor", "tp"}:
        return "model_parallel"
    raise argparse.ArgumentTypeError(f"Invalid parallel_type: {parallel_type}")


def patch_lighteval_vllm_data_parallel() -> None:
    from lighteval.models.vllm import vllm_model

    if getattr(vllm_model.VLLMModel, "_sober_vllm_dp_patch_installed", False):
        return

    original_create_auto_model = vllm_model.VLLMModel._create_auto_model

    @functools.wraps(original_create_auto_model)
    def wrapped_create_auto_model(self, config):
        model = original_create_auto_model(self, config)
        if config.data_parallel_size > 1 and config.tensor_parallel_size == 1:
            self.model_args.pop("distributed_executor_backend", None)
        return model

    vllm_model.VLLMModel._create_auto_model = wrapped_create_auto_model
    vllm_model.VLLMModel._sober_vllm_dp_patch_installed = True


def _is_enable_thinking_kwarg_error(exc: Exception) -> bool:
    message = str(exc)
    return "enable_thinking" in message and (
        "unexpected keyword argument" in message
        or "got an unexpected keyword argument" in message
        or "takes no keyword argument" in message
        or "takes no argument" in message
        or "macro" in message
    )


def patch_apply_chat_template_for_enable_thinking(enable_thinking: bool | None) -> None:
    if enable_thinking is None:
        return

    import transformers

    for class_name in ("PreTrainedTokenizerBase", "ProcessorMixin"):
        try:
            cls = getattr(transformers, class_name, None)
        except Exception as exc:
            import logging

            logging.getLogger(__name__).debug(
                "Skipping %s enable_thinking patch: %r", class_name, exc
            )
            continue
        if cls is None or not hasattr(cls, "apply_chat_template"):
            continue

        if not getattr(cls, "_sober_enable_thinking_patch_installed", False):
            original = cls.apply_chat_template

            @functools.wraps(original)
            def wrapped_apply_chat_template(
                self,
                *args,
                __original=original,
                **kwargs,
            ):
                patched_kwargs = dict(kwargs)
                default_enable_thinking = getattr(
                    type(self),
                    "_sober_default_enable_thinking",
                    None,
                )
                if (
                    default_enable_thinking is not None
                    and "enable_thinking" not in patched_kwargs
                ):
                    patched_kwargs["enable_thinking"] = default_enable_thinking
                try:
                    return __original(self, *args, **patched_kwargs)
                except Exception as exc:
                    if (
                        "enable_thinking" not in patched_kwargs
                        or not _is_enable_thinking_kwarg_error(exc)
                    ):
                        raise
                    patched_kwargs.pop("enable_thinking", None)
                    return __original(self, *args, **patched_kwargs)

            cls.apply_chat_template = wrapped_apply_chat_template
            cls._sober_enable_thinking_patch_installed = True

        cls._sober_default_enable_thinking = enable_thinking


def _normalize_model_name(model_name):
    if not isinstance(model_name, str):
        return None
    normalized = model_name.strip().strip('"').strip("'")
    return normalized or None


def _is_gemma4_model_name(model_name) -> bool:
    normalized = _normalize_model_name(model_name)
    if normalized is None:
        return False
    lowered = normalized.lower().replace("_", "-")
    return "gemma-4" in lowered or "gemma4" in lowered


def _is_llm_jp4_model_name(model_name) -> bool:
    normalized = _normalize_model_name(model_name)
    if normalized is None:
        return False
    lowered = normalized.lower().replace("_", "-")
    return "llm-jp-4" in lowered or "llmjp-4" in lowered


def _parse_version_or_none(version_string: str):
    try:
        return Version(version_string)
    except InvalidVersion:
        return None


def ensure_vllm_model_compatibility(model_name: str) -> None:
    if not _is_gemma4_model_name(model_name):
        return

    import transformers
    import vllm

    min_vllm = Version("0.19.0")
    min_transformers = Version("5.5.0")
    vllm_version_raw = getattr(vllm, "__version__", "unknown")
    transformers_version_raw = getattr(transformers, "__version__", "unknown")
    vllm_version = _parse_version_or_none(vllm_version_raw)
    transformers_version = _parse_version_or_none(transformers_version_raw)

    problems = []
    if vllm_version is None or vllm_version < min_vllm:
        problems.append(f"vllm>={min_vllm} is required (found {vllm_version_raw})")
    if transformers_version is None or transformers_version < min_transformers:
        problems.append(
            f"transformers>={min_transformers} is required (found {transformers_version_raw})"
        )

    if problems:
        raise ValueError(
            "Gemma 4 is not compatible with the current vLLM stack. "
            f"model={model_name}, vllm={vllm_version_raw}, transformers={transformers_version_raw}. "
            "Gemma 4 support was added in vLLM v0.19.0, and older versions fail while parsing the "
            "Gemma 4 rope_scaling configuration. "
            + "; ".join(problems)
        )


def _strip_harmony_final_prefix(text: str) -> str:
    return _HARMONY_FINAL_PREFIX_RE.sub("", text, count=1)


def _extract_harmony_content(tokenizer, token_ids: list[int], fallback_text: str) -> str:
    decoded_text = fallback_text
    if token_ids:
        try:
            decoded_text = tokenizer.decode(token_ids)
        except Exception as exc:
            logger.debug("Failed to decode Harmony token ids: %r", exc)

    if hasattr(tokenizer, "parse_response"):
        try:
            parsed = tokenizer.parse_response(decoded_text)
            content = parsed.get("content") if isinstance(parsed, dict) else None
            if isinstance(content, str) and content.strip():
                return content
        except Exception as exc:
            logger.debug("Failed to parse Harmony response: %r", exc)

    if token_ids and hasattr(tokenizer, "parse_harmony_message"):
        try:
            response_prefill = tokenizer.encode("<|start|>assistant")
            parsed_messages = tokenizer.parse_harmony_message(response_prefill + token_ids)
            last_content = None
            for message in parsed_messages:
                content = getattr(message, "content", None)
                if content is not None and getattr(content, "token_ids", None):
                    text = tokenizer.decode(content.token_ids)
                    if text.strip():
                        last_content = text
            if last_content is not None:
                return last_content
        except Exception as exc:
            logger.debug("Failed to parse Harmony token stream: %r", exc)

    return _strip_harmony_final_prefix(decoded_text)


def _rewrite_lighteval_model_responses(model, responses):
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None or (
        not hasattr(tokenizer, "parse_response")
        and not hasattr(tokenizer, "parse_harmony_message")
    ):
        return responses

    for response in responses:
        if not getattr(response, "text", None):
            continue

        output_tokens = list(getattr(response, "output_tokens", []) or [])
        response.text = [
            _extract_harmony_content(
                tokenizer,
                list(output_tokens[idx]) if idx < len(output_tokens) else [],
                text,
            )
            for idx, text in enumerate(response.text)
        ]

    return responses


def patch_lighteval_vllm_harmony_postprocess() -> None:
    from lighteval.models.vllm.vllm_model import AsyncVLLMModel, VLLMModel

    if getattr(VLLMModel, "_sober_harmony_postprocess_patch_installed", False):
        return

    original_greedy_until = VLLMModel.greedy_until

    @functools.wraps(original_greedy_until)
    def wrapped_greedy_until(self, *args, **kwargs):
        responses = original_greedy_until(self, *args, **kwargs)
        return _rewrite_lighteval_model_responses(self, responses)

    VLLMModel.greedy_until = wrapped_greedy_until
    VLLMModel._sober_harmony_postprocess_patch_installed = True

    original_async_greedy_until = AsyncVLLMModel.greedy_until

    @functools.wraps(original_async_greedy_until)
    async def wrapped_async_greedy_until(self, *args, **kwargs):
        responses = await original_async_greedy_until(self, *args, **kwargs)
        return _rewrite_lighteval_model_responses(self, responses)

    AsyncVLLMModel.greedy_until = wrapped_async_greedy_until
    AsyncVLLMModel._sober_harmony_postprocess_patch_installed = True


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        default="output",
        type=str,
        help="Directory to save the output files",
    )
    parser.add_argument(
        "--model", type=str, default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--repetition_penalty", type=float, default=None)
    parser.add_argument("--presence_penalty", type=float, default=None)
    parser.add_argument("--task", type=str, default="lighteval|aime24|0|0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=32768)
    parser.add_argument("--max_model_length", type=int, default=None)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--system_prompt", type=str, default=None)
    parser.add_argument("--system_instruction_name", type=str, default=None)
    parser.add_argument("--extra_user_instruction_name", type=str, default=None)
    parser.add_argument("--custom_tasks_directory", type=str, default=None)
    parser.add_argument("--enable_thinking", nargs="?", const=True, default=None, type=str_to_bool)
    parser.add_argument("--use_chat_template", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--launcher_type", type=str, default="VLLM")
    parser.add_argument("--parallel_type", type=normalize_parallel_type, default="data_parallel")
    parser.add_argument("--num_gpus", type=int, default=1)
    return parser.parse_args()


def _resolve_system_prompt(args) -> str | None:
    if args.system_instruction_name is not None and args.system_prompt is not None:
        raise ValueError("Use either --system_instruction_name or --system_prompt, not both.")

    if args.system_instruction_name is not None:
        return get_instruction(args.system_instruction_name)

    if args.system_prompt is not None:
        if os.path.exists(args.system_prompt):
            with open(args.system_prompt, "r") as f:
                return f.read()
        return args.system_prompt

    return None


def _resolve_extra_user_instruction(args) -> str | None:
    if args.extra_user_instruction_name is not None:
        return get_instruction(args.extra_user_instruction_name)

    return os.getenv("SOBER_EXTRA_USER_INSTRUCTION", None)


def _new_response_cache_dir(output_dir: str) -> str:
    # Lighteval's cache key omits rendered prompts and prompt-function bodies.
    # A fresh directory also protects --overwrite and prompt edits in the same output directory.
    parent = os.path.join(os.path.abspath(output_dir), ".lighteval_response_cache")
    os.makedirs(parent, exist_ok=True)
    return tempfile.mkdtemp(prefix="run-", dir=parent)


def main():
    start = datetime.now()
    args = parse_args()
    patch_apply_chat_template_for_enable_thinking(args.enable_thinking)
    ensure_vllm_model_compatibility(args.model)
    patch_lighteval_vllm_harmony_postprocess()
    fs, output_dir = url_to_fs(args.output_dir)

    max_model_length = args.max_model_length
    if args.max_model_length is None:
        print("max_model_length not set. Setting it to max_new_tokens.")
        max_model_length = args.max_new_tokens
    elif args.max_model_length == -1:
        print("max_model_length is -1. Setting it to None.")
        max_model_length = None

    folder = args.model.replace("/", "_")
    task_parts = args.task.split("|")
    task_name_for_path = task_parts[1] if task_parts[0] == "custom" and len(task_parts) > 1 else task_parts[0]
    fname = f"{args.seed}-{args.temperature}-{args.top_p}-{task_name_for_path}-{args.max_new_tokens}"
    if max_model_length != args.max_new_tokens:
        fname += f"-{max_model_length}"
    if not args.use_chat_template:
        fname += "-nochat"
    fpath = os.path.join(output_dir, folder, f"{fname}.json")
    if fs.exists(fpath) and not args.overwrite:
        print(f"File {fpath} already exists. Skipping.")
        return

    system_prompt = _resolve_system_prompt(args)
    extra_user_instruction = _resolve_extra_user_instruction(args)
    if extra_user_instruction is None:
        os.environ.pop("SOBER_EXTRA_USER_INSTRUCTION", None)
    else:
        os.environ["SOBER_EXTRA_USER_INSTRUCTION"] = extra_user_instruction

    # env_config = EnvConfig()

    evaluation_tracker = EvaluationTracker(
        output_dir=args.output_dir,
        save_details=True,
        push_to_hub=False,
        push_to_tensorboard=False,
        public=False,
        hub_results_org=None,
    )
    assert args.launcher_type == "VLLM", "Only VLLM is supported for now"
    pipeline_params = PipelineParameters(
        launcher_type=ParallelismManager.VLLM,
        # env_config=env_config,
        job_id=0,
        dataset_loading_processes=1,
        custom_tasks_directory=args.custom_tasks_directory,
        # override_batch_size=-1,  # Cannot override batch size when using VLLM
        num_fewshot_seeds=1,
        # max_samples=None,
        max_samples=args.max_samples,
        # use_chat_template=args.use_chat_template,
        # system_prompt=system_prompt,
        load_responses_from_details_date_id=None,
    )

    tensor_parallel_size = args.num_gpus if args.parallel_type == "model_parallel" else 1
    data_parallel_size = args.num_gpus if args.parallel_type == "data_parallel" else 1
    patch_lighteval_vllm_data_parallel()
    response_cache_dir = _new_response_cache_dir(output_dir)

    model_config = VLLMModelConfig(
        # pretrained=args.model,
        model_name=args.model,
        cache_dir=response_cache_dir,
        dtype=args.dtype,
        seed=args.seed,
        max_model_length=max_model_length,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
        data_parallel_size=data_parallel_size,
        trust_remote_code=_is_llm_jp4_model_name(args.model),
        system_prompt=system_prompt,
        generation_parameters=GenerationParameters(
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            presence_penalty=args.presence_penalty,
        ),
    )

    pipeline = Pipeline(
        tasks=args.task,
        pipeline_parameters=pipeline_params,
        evaluation_tracker=evaluation_tracker,
        model_config=model_config,
        metric_options={},
    )

    pipeline.evaluate()
    pipeline.show_results()
    results = pipeline.get_results()
    pipeline.save_and_push_results()

    data = {
        "start_time": start.isoformat(),
        "end_time": datetime.now().isoformat(),
        "total_evaluation_time_seconds": (datetime.now() - start).total_seconds(),
        "model": args.model,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "repetition_penalty": args.repetition_penalty,
        "presence_penalty": args.presence_penalty,
        "task": args.task,
        "max_new_tokens": args.max_new_tokens,
        "max_model_length": max_model_length,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "dtype": args.dtype,
        "seed": args.seed,
        "system_instruction_name": args.system_instruction_name,
        "system_prompt": system_prompt,
        "extra_user_instruction_name": args.extra_user_instruction_name,
        "extra_user_instruction": extra_user_instruction,
        "enable_thinking": args.enable_thinking,
        "use_chat_template": args.use_chat_template,
        "results": results["results"]["all"],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "version": __version__,
        "launcher_type": args.launcher_type,
        "parallel_type": args.parallel_type,
        "num_gpus": args.num_gpus,
        "tensor_parallel_size": tensor_parallel_size,
        "data_parallel_size": data_parallel_size,
        "response_cache_dir": response_cache_dir,
        "response_cache_policy": "fresh_execution",
        "device_name": torch.cuda.get_device_name(),
        # "lighteval_config": results["config_general"],
    }

    print(json.dumps(data, indent=2))
    fs.makedirs(os.path.join(output_dir, folder), exist_ok=True)
    with fs.open(fpath, "w") as f:
        f.write(json.dumps(data) + "\n")


if __name__ == "__main__":
    main()
