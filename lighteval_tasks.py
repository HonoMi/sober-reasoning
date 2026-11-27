# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Custom evaluation tasks for LightEval."""

import os
import random
from textwrap import dedent
from logging import getLogger

# from lighteval.metrics.dynamic_metrics import (
from lighteval.metrics.metrics import (
    ExprExtractionConfig,
    IndicesExtractionConfig,
    LatexExtractionConfig,
    # multilingual_extractive_match_metric,
    # MultilingualExtractiveMatchMetric as multilingual_extractive_match_metric,
)
from lighteval.metrics.metrics import Metrics, math_scorer
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc
from lighteval.utils.language import Language

_NO_SOBER_PROMPT = os.getenv("NO_SOBER_PROMPT", "0") == "1"
_PROMPT_THINK_TAG = os.getenv("SOBER_PROMPT_THINK_TAG", "0") == "1"

logger = getLogger(__name__)
_LOGGED_PROMPT_TASKS = set()

PROMPT_THINK_TAG_SUFFIX = "Enclose your reasoning process within <think>...</think>. <think>"


def log_first_prompt(task_name: str, query: str) -> None:
    task_key = task_name or "unknown"
    if task_key in _LOGGED_PROMPT_TASKS:
        return
    logger.info(
        "Task: %s; context prompt (starting on next line):\n%s",
        task_key,
        query,
    )
    _LOGGED_PROMPT_TASKS.add(task_key)


# Prompt template adapted from
# - simple-evals: https://github.com/openai/simple-evals/blob/6e84f4e2aed6b60f6a0c7b8f06bbbf4bfde72e58/math_eval.py#L17
# - Llama 3: https://huggingface.co/datasets/meta-llama/Llama-3.2-1B-Instruct-evals/viewer/Llama-3.2-1B-Instruct-evals__math__details?views%5B%5D=llama_32_1b_instruct_evals__math__details
# Note that it is important to have the final answer in a box for math-verify to work correctly

# MATH_QUERY_TEMPLATE = """
# Solve the following math problem efficiently and clearly.  The last line of your response should be of the following format: 'Therefore, the final answer is: $\\boxed{{ANSWER}}$. I hope it is correct' (without quotes) where ANSWER is just the final number or expression that solves the problem. Think step by step before answering.
# 
# {Question}
# """.strip()



if _NO_SOBER_PROMPT:
    MATH_QUERY_TEMPLATE = "{Question}"
else:
    MATH_QUERY_TEMPLATE = dedent(
        """
        Solve the following math problem efficiently and clearly.
 
        {Question}

        Think step by step about the reasoning process in the mind and then provide the user with only the final number or expression within \\boxed{{...}}, e.g. \\boxed{{42}}.
        """
    ).strip()


# Prompt template from simple-evals: https://github.com/openai/simple-evals/blob/83ed7640a7d9cd26849bcb3340125002ef14abbe/common.py#L14
# GPQA_QUERY_TEMPLATE = """
# Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.
# 
# {Question}
# 
# A) {A}
# B) {B}
# C) {C}
# D) {D}
# """.strip()

if _NO_SOBER_PROMPT:
    GPQA_QUERY_TEMPLATE = "{Question}"
else:
    GPQA_QUERY_TEMPLATE = dedent(
        """
        Answer the following multiple choice question.

        {Question}

        A) {A}
        B) {B}
        C) {C}
        D) {D}

        Think step by step about the reasoning process in the mind and then provide the user with only the letter choice (A, B, C, or D) within \\boxed{{...}}, e.g. \\boxed{{A}}, as your final response.
        """
    ).strip()


extra_user_instruction = os.getenv("SOBER_EXTRA_USER_INSTRUCTION", None)
if extra_user_instruction is not None:
    extra_user_instruction = extra_user_instruction.strip()
    extra_user_instruction = extra_user_instruction.replace('boxed{}', 'boxed{{}}')
    math_query_template_org = MATH_QUERY_TEMPLATE
    MATH_QUERY_TEMPLATE += " " + extra_user_instruction
    # show old and new
    logger.info(f"Original MATH_QUERY_TEMPLATE:\n{math_query_template_org}")
    logger.info(f"New MATH_QUERY_TEMPLATE:\n{MATH_QUERY_TEMPLATE}")

    gpqa_query_template_org = GPQA_QUERY_TEMPLATE
    GPQA_QUERY_TEMPLATE += " " + extra_user_instruction
    logger.info(f"Original GPQA_QUERY_TEMPLATE:\n{gpqa_query_template_org}")
    logger.info(f"New GPQA_QUERY_TEMPLATE:\n{GPQA_QUERY_TEMPLATE}")

if _PROMPT_THINK_TAG:
    math_query_template_org = MATH_QUERY_TEMPLATE
    MATH_QUERY_TEMPLATE = MATH_QUERY_TEMPLATE.rstrip() + "\n" + PROMPT_THINK_TAG_SUFFIX
    logger.info(f"Original MATH_QUERY_TEMPLATE:\n{math_query_template_org}")
    logger.info(f"New MATH_QUERY_TEMPLATE:\n{MATH_QUERY_TEMPLATE}")

    gpqa_query_template_org = GPQA_QUERY_TEMPLATE
    GPQA_QUERY_TEMPLATE = GPQA_QUERY_TEMPLATE.rstrip() + "\n" + PROMPT_THINK_TAG_SUFFIX
    logger.info(f"Original GPQA_QUERY_TEMPLATE:\n{gpqa_query_template_org}")
    logger.info(f"New GPQA_QUERY_TEMPLATE:\n{GPQA_QUERY_TEMPLATE}")



# latex_gold_metric = multilingual_extractive_match_metric(
#     language=Language.ENGLISH,
#     fallback_mode="first_match",
#     precision=5,
#     gold_extraction_target=(LatexExtractionConfig(),),
#     # Match boxed first before trying other regexes
#     pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig(boxed_match_priority=0)),
#     aggregation_function=max,
# )
# 
# expr_gold_metric = multilingual_extractive_match_metric(
#     language=Language.ENGLISH,
#     fallback_mode="first_match",
#     precision=5,
#     gold_extraction_target=(ExprExtractionConfig(),),
#     # Match boxed first before trying other regexes
#     pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig(boxed_match_priority=0)),
#     aggregation_function=max,
# )
# 
# gpqa_metric = multilingual_extractive_match_metric(
#     language=Language.ENGLISH,
#     gold_extraction_target=[IndicesExtractionConfig(prefix_for_extraction="NativeLetters")],
#     pred_extraction_target=[IndicesExtractionConfig(prefix_for_extraction="NativeLetters")],
#     precision=5,
# )


def math_prompt_fn(line, task_name: str = None):
    query = MATH_QUERY_TEMPLATE.format(Question=line["problem"])
    log_first_prompt(task_name, query)
    return Doc(
        task_name=task_name,
        query=query,
        choices=[line["solution"]],
        gold_index=0,
    )


def aime_prompt_fn(line, task_name: str = None):
    query = MATH_QUERY_TEMPLATE.format(Question=line["problem"])
    log_first_prompt(task_name, query)
    return Doc(
        task_name=task_name,
        query=query,
        choices=[line["answer"]],
        gold_index=0,
    )


def amc_prompt_fn(line, task_name: str = None):
    query = MATH_QUERY_TEMPLATE.format(Question=line["problem"])
    log_first_prompt(task_name, query)
    return Doc(
        task_name=task_name,
        query=query,
        choices=[line["answer"]],
        gold_index=0,
    )


def minerva_prompt_fn(line, task_name: str = None):
    try:
        query = MATH_QUERY_TEMPLATE.format(Question=line["problem"])
        log_first_prompt(task_name, query)
        return Doc(
            task_name=task_name,
            query=query,
            choices=[line["solution"]],
            gold_index=0,
        )
    except:
        import pudb; pudb.set_trace()
        raise



def olympiadbench_prompt_fn(line, task_name: str = None):
    query = MATH_QUERY_TEMPLATE.format(Question=line["question"])
    log_first_prompt(task_name, query)
    return Doc(
        task_name=task_name,
        query=query,
        choices=[line["answer"]],
        gold_index=0,
    )


def gpqa_prompt_fn(line, task_name: str = None):
    gold_index = random.randint(0, 3)
    choices = [line["Incorrect Answer 1"], line["Incorrect Answer 2"], line["Incorrect Answer 3"]]
    choices.insert(gold_index, line["Correct Answer"])
    query = GPQA_QUERY_TEMPLATE.format(
        A=choices[0], B=choices[1], C=choices[2], D=choices[3], Question=line["Question"]
    )
    log_first_prompt(task_name, query)
    return Doc(
        task_name=task_name,
        query=query,
        choices=["A", "B", "C", "D"],
        gold_index=gold_index,
        instruction=query,
    )


# Define tasks
aime24 = LightevalTaskConfig(
    name="sober_custom_aime24",
    # suite=["custom"],
    prompt_function=aime_prompt_fn,
    hf_repo="HuggingFaceH4/aime_2024",
    hf_subset="default",
    hf_avail_splits=["train"],
    evaluation_splits=["train"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=32768,
    metrics=[Metrics.avg_at_n_math(sample_params={"n": 1})],   # lighteval/tasks/tasks/aime.py
    version=1,
)
aime25 = LightevalTaskConfig(
    name="sober_custom_aime25",
    # suite=["custom"],
    prompt_function=aime_prompt_fn,
    hf_repo="yentinglin/aime_2025",
    hf_subset="default",
    hf_avail_splits=["train"],
    evaluation_splits=["train"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=32768,
    metrics=[Metrics.avg_at_n_math(sample_params={"n": 1})],
    version=1,
)
math_500 = LightevalTaskConfig(
    name="sober_custom_math_500",
    # suite=["custom"],
    prompt_function=math_prompt_fn,
    hf_repo="HuggingFaceH4/MATH-500",
    hf_subset="default",
    hf_avail_splits=["test"],
    evaluation_splits=["test"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=32768,
    metrics=[Metrics.avg_at_n_math(sample_params={"n": 1})],
    version=1,
)
gpqa_diamond = LightevalTaskConfig(
    name="sober_custom_gpqa_diamond",
    # suite=["custom"],
    prompt_function=gpqa_prompt_fn,
    hf_repo="Idavidrein/gpqa",
    hf_subset="gpqa_diamond",
    hf_avail_splits=["train"],
    evaluation_splits=["train"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=32768,  # needed for reasoning models like R1
    metrics=[Metrics.gpqa_instruct_metric],
    stop_sequence=[],  # no stop sequence, will use eos token
    # trust_dataset=True,
    version=1,
)
minerva = LightevalTaskConfig(
    name="sober_custom_minerva",
    # suite=["custom"],
    prompt_function=minerva_prompt_fn,
    hf_repo="knoveleng/Minerva-Math",
    hf_subset="default",
    hf_avail_splits=["train"],
    evaluation_splits=["train"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=32768,
    # metric=[latex_gold_metric],
    metrics=[Metrics.avg_at_n_math(sample_params={"n": 1})],
    version=1,
)
amc23 = LightevalTaskConfig(
    name="sober_custom_amc23",
    # suite=["custom"],
    prompt_function=amc_prompt_fn,
    hf_repo="knoveleng/AMC-23",
    hf_subset="default",
    hf_avail_splits=["train"],
    evaluation_splits=["train"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=32768,
    # metric=[expr_gold_metric],
    metrics=[Metrics.avg_at_n_math(sample_params={"n": 1})],
    version=1,
)
olympiadbench = LightevalTaskConfig(
    name="sober_custom_olympiadbench",
    # suite=["custom"],
    prompt_function=olympiadbench_prompt_fn,
    hf_repo="knoveleng/OlympiadBench",
    hf_subset="default",
    hf_avail_splits=["train"],
    evaluation_splits=["train"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=32768,
    # metric=[latex_gold_metric],
    metrics=[Metrics.avg_at_n_math(sample_params={"n": 1})],
    version=1,
)

# Add tasks to the table
TASKS_TABLE = []
TASKS_TABLE.append(aime24)
TASKS_TABLE.append(aime25)
TASKS_TABLE.append(math_500)
TASKS_TABLE.append(gpqa_diamond)
TASKS_TABLE.append(minerva)
TASKS_TABLE.append(amc23)
TASKS_TABLE.append(olympiadbench)

# MODULE LOGIC
if __name__ == "__main__":
    print([t.name if hasattr(t, "name") else t["name"] for t in TASKS_TABLE])
    print(len(TASKS_TABLE))
