import re
import unicodedata
from collections import Counter
from fractions import Fraction

SCORING_VERSION = "gsm8k-final-v3-percent-currency-unit-strict-response-v1"

TRANSPORT = {"http_error", "request_or_response_error"}

BLOCKING = TRANSPORT | {
    "empty_content_and_reasoning",
    "malformed_unicode",
    "wrong_choice_count",
    "finish_reason_is_not_stop",
    "prompt_tokens_mismatch",
    "highly_repetitive_output",
}

def numeric(text, *, percent_unit=False, latex_currency=False):
    if latex_currency:
        text = text.replace(r"\$", "$")
    text = text.strip().replace(",", "").replace("$", "").replace("−", "-")
    if percent_unit:
        text = text.removesuffix(r"\%").removesuffix("%").strip()
    text = re.sub(r"\\(?:dfrac|tfrac|frac)\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", text)
    text = text.removesuffix(".").strip()
    if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:/[-+]?\d+(?:\.\d+)?)?", text):
        return None
    try:
        parts = text.split("/")
        result = Fraction(parts[0])
        if len(parts) == 2:
            result /= Fraction(parts[1])
        return str(result)
    except (ValueError, ZeroDivisionError):
        return None

def final_answer(text, *, percent_unit=False, latex_currency=False):
    # Inspect the last explicit answer, never the last number in a reasoning trace.
    candidates = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        start, depth, end = match.end(), 1, match.end()
        while end < len(text) and depth:
            depth += (text[end] == "{") - (text[end] == "}")
            end += 1
        if depth == 0:
            candidates.append((match.start(), text[start : end - 1]))
    for match in re.finditer(
        r"(?:####|(?:final\s+)?answer\s*(?:is|:|=))\s*\$?([-+]?\d[\d,.]*(?:/\d+)?)",
        text,
        re.IGNORECASE,
    ):
        candidates.append((match.start(), match.group(1)))
    return (
        numeric(
            max(candidates)[1], percent_unit=percent_unit, latex_currency=latex_currency
        )
        if candidates
        else None
    )

def message_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(
            str(block.get("text", "")) for block in value if isinstance(block, dict)
        )
    return ""

def score_response(body, target, expected_prompt_tokens=None, legacy=False):
    flags = []
    if body.get("error"):
        flags.append("request_or_response_error")
    choices = body.get("choices") or []
    if len(choices) != 1:
        return dict(
            correct=False,
            answer=None,
            anomalies=flags + ["wrong_choice_count"],
            content="",
            reasoning="",
            answer_source=None,
        )
    choice = choices[0]
    message = choice.get("message") or {}
    content = message_text(message.get("content"))
    reasoning = message_text(message.get("reasoning")) or message_text(
        message.get("reasoning_content")
    )
    text = content + "\n" + reasoning
    finish = choice.get("finish_reason") or (
        choice.get("stop_reason") if legacy else None
    )
    if not text.strip():
        flags.append("empty_content_and_reasoning")
    if any(
        ch == "\ufffd"
        or unicodedata.category(ch) == "Cs"
        or (unicodedata.category(ch) == "Cc" and ch not in "\t\r\n")
        or 0xFDD0 <= ord(ch) <= 0xFDEF
        or ord(ch) & 0xFFFF in (0xFFFE, 0xFFFF)
        for ch in text
    ):
        flags.append("malformed_unicode")
    if re.search(r"([^\n]{8,80})\1{15,}", text):
        flags.append("highly_repetitive_output")
    if finish != "stop":
        flags.append("finish_reason_is_not_stop")
    usage = body.get("usage") or {}
    if (
        expected_prompt_tokens is not None
        and usage.get("prompt_tokens") != expected_prompt_tokens
    ):
        flags.append("prompt_tokens_mismatch")
    answer = final_answer(content, percent_unit=True, latex_currency=True)
    source = "content"
    if answer is None:
        answer = final_answer(reasoning, percent_unit=True, latex_currency=True)
        source = "reasoning"
    if answer is None:
        flags.append("no_explicit_numeric_final_answer")
    return dict(
        content=content,
        reasoning=reasoning,
        answer=answer,
        answer_source=source if answer is not None else None,
        correct=answer is not None and answer == target and not (BLOCKING & set(flags)),
        anomalies=flags,
        finish_reason=finish,
        usage=usage,
        scoring_version=SCORING_VERSION,
    )

def summarize(rows, expected):
    flags = Counter(flag for r in rows for flag in r["anomalies"])
    return dict(
        count=len(rows),
        expected=expected,
        correct=sum(r["correct"] for r in rows),
        accuracy=sum(r["correct"] for r in rows) / len(rows) if rows else None,
        anomalies=dict(flags),
        blocking=sum(bool(BLOCKING & set(r["anomalies"])) for r in rows),
        answer_from_reasoning=sum(r.get("answer_source") == "reasoning" for r in rows),
        by_mode={
            mode: dict(count=len(sub), correct=sum(r["correct"] for r in sub))
            for mode in sorted({r["mode"] for r in rows})
            if (sub := [r for r in rows if r["mode"] == mode])
        },
    )
