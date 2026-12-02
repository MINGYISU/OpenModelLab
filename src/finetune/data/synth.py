"""Synthetic data from sampled completions, scored by the verifiable rewards used for RL.

  sft         rejection sampling / distillation: keep completions that earn the reward -> SFT messages
  preference  best vs worst completion of each prompt -> {"prompt", "chosen", "rejected"} for DPO
  mine        pass rate per prompt; keep prompts that are neither always solved nor never solved
              (GRPO learns nothing from a group whose rewards are all equal) -> RL records

Input records are the RL format: {"prompt"|"question": ..., "answer": ...}, or Countdown
{"target", "nums"}. Sampling goes through `finetune.eval.generation.generate`, so
`--inference-backend vllm` makes it fast; the selection functions below are pure.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

from finetune.data.rl import DEFAULT_SYSTEM_PROMPT, countdown_prompt, normalize_answer
from finetune.training.rewards import ANSWER_TAG, BOXED, total_reward

MODES = ("sft", "preference", "mine")


@dataclass
class Problem:
    prompt: str                     # the user message
    answer: str                     # what the rewards compare against (JSON for Countdown)
    record: dict = field(default_factory=dict)


def load_problems(records: list[dict]) -> list[Problem]:
    problems = []
    for index, record in enumerate(records, 1):
        if "target" in record and "nums" in record:
            prompt = countdown_prompt(record["target"], list(record["nums"]))
            answer = json.dumps({"target": record["target"], "nums": list(record["nums"])})
        else:
            prompt = record.get("prompt") or record.get("question")
            if not isinstance(prompt, str) or record.get("answer") is None:
                raise ValueError(f"Record {index}: needs string 'prompt' (or 'question') and an 'answer'")
            answer = normalize_answer(record["answer"])
        problems.append(Problem(prompt, answer, record))
    return problems


def has_explicit_answer(completion: str) -> bool:
    """An <answer> tag or \\boxed{}. Without one, the correctness reward falls back to the last
    number in the text, which a truncated reasoning trace can match by accident."""
    return bool(ANSWER_TAG.search(completion) or BOXED.search(completion))


def score_samples(samples: list[str], answer: str, rewards: list[str], weights: list[float] | None = None) -> list[float]:
    return [total_reward(sample, answer, rewards, weights)[0] for sample in samples]


def _usable(sample: str, require_answer: bool) -> bool:
    return bool(sample.strip()) and (has_explicit_answer(sample) or not require_answer)


def messages_for(problem: Problem, system: str | None) -> list[dict]:
    head = [{"role": "system", "content": system}] if system else []
    return head + [{"role": "user", "content": problem.prompt}]


def select_sft(problem: Problem, samples: list[str], scores: list[float], system: str | None,
               min_reward: float = 1.0, max_per_prompt: int = 1, require_answer: bool = True) -> list[dict]:
    """Up to `max_per_prompt` distinct completions with reward >= min_reward, best (then shortest) first."""
    ranked = sorted(range(len(samples)), key=lambda i: (-scores[i], len(samples[i])))
    kept, seen = [], set()
    for i in ranked:
        text = samples[i].strip()
        if scores[i] < min_reward or not _usable(text, require_answer) or text in seen:
            continue
        seen.add(text)
        kept.append({"messages": messages_for(problem, system) + [{"role": "assistant", "content": text}],
                     "answer": problem.answer, "reward": scores[i]})
        if len(kept) == max_per_prompt:
            break
    return kept


def select_preference(problem: Problem, samples: list[str], scores: list[float], system: str | None,
                      min_gap: float = 1.0, require_answer: bool = True, rng: random.Random | None = None) -> dict | None:
    """Chosen: a top-scoring completion with an explicit answer. Rejected: a lowest-scoring one.
    None when the prompt's rewards do not differ by at least `min_gap`."""
    rng = rng or random.Random(0)
    usable = [i for i, s in enumerate(samples) if s.strip()]
    candidates = [i for i in usable if _usable(samples[i], require_answer)]
    if not candidates or not usable:
        return None
    best = max(scores[i] for i in candidates)
    worst = min(scores[i] for i in usable)
    if best - worst < min_gap:
        return None
    chosen = rng.choice([i for i in candidates if scores[i] == best])
    rejected = rng.choice([i for i in usable if scores[i] == worst])
    return {"prompt": messages_for(problem, system), "chosen": samples[chosen].strip(),
            "rejected": samples[rejected].strip(), "chosen_reward": scores[chosen],
            "rejected_reward": scores[rejected], "answer": problem.answer}


def select_hard(problem: Problem, scores: list[float], min_reward: float = 1.0,
                min_pass_rate: float = 0.05, max_pass_rate: float = 0.95) -> dict | None:
    """The original record plus its pass rate, if the rate lies in [min_pass_rate, max_pass_rate]."""
    rate = sum(score >= min_reward for score in scores) / len(scores)
    if not min_pass_rate <= rate <= max_pass_rate:
        return None
    return {**problem.record, "pass_rate": rate, "num_samples": len(scores)}


def synthesize(mode: str, problems: list[Problem], completions: list[list[str]], rewards: list[str],
               reward_weights: list[float] | None = None, system: str | None = None, min_reward: float = 1.0,
               max_per_prompt: int = 1, require_answer: bool = True, min_gap: float = 1.0,
               min_pass_rate: float = 0.05, max_pass_rate: float = 0.95, seed: int = 0) -> tuple[list[dict], dict]:
    """Turn sampled completions into dataset rows; returns (rows, summary)."""
    if mode not in MODES:
        raise ValueError(f"Unknown synth mode {mode!r}; choose from {MODES}")
    rng = random.Random(seed)
    rows, solved, rates = [], 0, []
    for problem, samples in zip(problems, completions):
        scores = score_samples(samples, problem.answer, rewards, reward_weights)
        rate = sum(score >= min_reward for score in scores) / len(scores)
        rates.append(rate)
        solved += rate > 0
        if mode == "sft":
            rows += select_sft(problem, samples, scores, system, min_reward, max_per_prompt, require_answer)
        elif mode == "preference":
            pair = select_preference(problem, samples, scores, system, min_gap, require_answer, rng)
            rows += [pair] if pair else []
        else:
            hard = select_hard(problem, scores, min_reward, min_pass_rate, max_pass_rate)
            rows += [hard] if hard else []
    summary = {"mode": mode, "prompts": len(problems), "samples_per_prompt": len(completions[0]) if completions else 0,
               "rows": len(rows), "prompts_with_a_solution": solved,
               "mean_pass_rate": sum(rates) / len(rates) if rates else 0.0}
    return rows, summary


def run_synth(args) -> dict:
    """`finetune synth`: sample completions for the prompts in --data, then select rows for --mode."""
    from finetune.data.io import load_records
    from finetune.eval.generation import generate, load_for_inference
    from finetune.eval.vllm_inference import engine_options
    from finetune.utils import write_jsonl

    if args.mode == "preference" and args.num_samples < 2:
        raise ValueError("preference mode needs --num-samples >= 2")
    problems = load_problems(load_records(args.data, args.max_samples))
    system = DEFAULT_SYSTEM_PROMPT if args.system is None else (args.system or None)
    weights = [float(w) for w in args.reward_weights.split(",")] if args.reward_weights else None
    rewards = args.rewards.split(",")

    model, tokenizer = load_for_inference(args.model, args.revision, args.adapter, args.dtype,
                                          backend=args.inference_backend,
                                          tensor_parallel_size=args.tensor_parallel_size,
                                          vllm_options=engine_options(args))
    outputs = generate(model, tokenizer, [p.prompt for p in problems], args.max_new_tokens, args.temperature,
                       args.top_p, args.num_samples, chat=not args.raw,
                       template_kwargs=json.loads(args.template_kwargs), batch_size=args.batch_size,
                       system=system, backend=args.inference_backend)
    completions = [o if isinstance(o, list) else [o] for o in outputs]
    rows, summary = synthesize(args.mode, problems, completions, rewards, weights, system, args.min_reward,
                               args.max_per_prompt, not args.allow_unmarked_answers, args.min_gap,
                               args.min_pass_rate, args.max_pass_rate, args.seed)
    write_jsonl(args.output, rows)
    if args.samples_output:
        write_jsonl(args.samples_output, [{"prompt": p.prompt, "answer": p.answer, "completions": c,
                                           "scores": score_samples(c, p.answer, rewards, weights)}
                                          for p, c in zip(problems, completions)])
    return {**summary, "output": str(args.output)}
