"""Reordenamiento con un LLM de las N mejores frases del trigrama, solo inferencia.

Lo usan los scripts de val y test y la demo: carga el LLM con su adaptador,
puntúa candidatas sin condicionar y condicionadas a los fonemas voraces, y
elige con los pesos ya fijados. No ajusta pesos ni lee referencias.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from src.inference.words import target_text, word_tokens

WEIGHTS = ("ngrama", "llm", "condicionada", "palabras")


def llm_text(sentence: str, spec: dict[str, Any]) -> str:
    """Candidata como frase para el LLM sin condicionar: mayúscula inicial y punto si se pide."""
    text = sentence.strip()
    if spec["mayuscula_inicial"] and text:
        text = text[0].upper() + text[1:]
    return text + "." if spec["punto_final"] else text


def unconditional_sequence(tokenizer: Any, sentence: str, spec: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Prompt (solo eos, como inicio de documento) y objetivo `frase + eos`."""
    target = tokenizer(llm_text(sentence, spec), add_special_tokens=False)["input_ids"]
    return [tokenizer.eos_token_id], target + [tokenizer.eos_token_id]


def conditional_sequence(tokenizer: Any, phones: str, sentence: str, data: dict[str, Any]) -> tuple[list[int], list[int]]:
    """El mismo formato que el entrenamiento del adaptador: fonemas, separador y texto limpio."""
    prompt = tokenizer(data["prefijo"] + phones + data["separador"], add_special_tokens=False)["input_ids"]
    target = tokenizer(" " + target_text(sentence), add_special_tokens=False)["input_ids"]
    return prompt, target + [tokenizer.eos_token_id]


@torch.inference_mode()
def sequence_log_probs(
    model: nn.Module, sequences: Sequence[tuple[list[int], list[int]]], *, batch_size: int, pad_id: int,
    device: torch.device, bf16: bool,
) -> list[float]:
    """Suma de log-probabilidades del objetivo dado su prompt, por lotes ordenados por longitud."""
    model.eval()
    order = sorted(range(len(sequences)), key=lambda index: len(sequences[index][0]) + len(sequences[index][1]))
    scores = [0.0] * len(sequences)
    for start in range(0, len(order), batch_size):
        chosen = order[start:start + batch_size]
        width = max(len(sequences[index][0]) + len(sequences[index][1]) for index in chosen)
        inputs = torch.full((len(chosen), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chosen), width), dtype=torch.long)
        targets = torch.full((len(chosen), width), -100, dtype=torch.long)
        for row, index in enumerate(chosen):
            prompt, target = sequences[index]
            tokens = prompt + target
            inputs[row, :len(tokens)] = torch.tensor(tokens)
            mask[row, :len(tokens)] = 1
            targets[row, len(prompt):len(tokens)] = torch.tensor(target)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
            logits = model(input_ids=inputs.to(device), attention_mask=mask.to(device)).logits
        # El token t se predice con la posición t − 1. Solo se normalizan las
        # posiciones del objetivo: el vocabulario de un LLM es muy grande.
        labels = targets[:, 1:].to(device)
        keep = labels.ne(-100)
        log_probs = torch.log_softmax(logits[:, :-1][keep].float(), dim=-1)
        picked = log_probs.gather(-1, labels[keep].unsqueeze(-1)).squeeze(-1)
        rows = torch.arange(len(chosen), device=device).unsqueeze(1).expand_as(labels)[keep]
        totals = torch.zeros(len(chosen), device=device, dtype=torch.float32).index_add_(0, rows, picked).tolist()
        for row, index in enumerate(chosen):
            scores[index] = float(totals[row])
    return scores


def load_language_model(spec: dict[str, Any], decoder: dict[str, Any], device: torch.device) -> tuple[Any, Any, str | None]:
    """LLM base en el dtype del perfil, con el adaptador LoRA cargado si se declara."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base, revision = decoder["modelo"]["base"], decoder["modelo"]["revision"]
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(base, revision=revision,
                                                 torch_dtype=getattr(torch, decoder["modelo"]["dtype"]))
    commit = getattr(model.config, "_commit_hash", None)
    if spec["adaptador"] is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec["adaptador"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model.to(device), tokenizer, commit


def candidate_scores(
    model: Any, tokenizer: Any, sentences: Sequence[str], phones: str, spec: dict[str, Any],
    data: dict[str, Any], device: torch.device,
) -> tuple[list[float], list[float]]:
    """Puntuaciones del LLM base y del adaptador condicionado a los fonemas, como en val."""
    common = {"batch_size": spec["batch_size"], "pad_id": tokenizer.pad_token_id, "device": device,
              "bf16": spec["ejecucion"]["bf16"]}
    llm = [0.0] * len(sentences)
    if spec["puntuaciones"]["llm"]:
        sequences = [unconditional_sequence(tokenizer, sentence, spec["texto_llm"]) for sentence in sentences]
        if spec["adaptador"] is not None:
            with model.disable_adapter():
                llm = sequence_log_probs(model, sequences, **common)
        else:
            llm = sequence_log_probs(model, sequences, **common)
    conditional = [0.0] * len(sentences)
    if spec["puntuaciones"]["condicionada"]:
        conditional = sequence_log_probs(
            model, [conditional_sequence(tokenizer, phones, sentence, data) for sentence in sentences], **common)
    return llm, conditional


def combined_scores(
    candidates: Sequence[Any], llm: Sequence[float], conditional: Sequence[float], weights: dict[str, float],
) -> list[float]:
    """Puntuación combinada por candidata: acústica + ngrama + llm + condicionada + palabras."""
    if not candidates or len(llm) != len(candidates) or len(conditional) != len(candidates):
        raise ValueError("Cada candidata necesita sus dos puntuaciones del LLM.")
    return [candidate.acoustic_score + weights["ngrama"] * candidate.language_score + weights["llm"] * llm_score
            + weights["condicionada"] * conditional_score + weights["palabras"] * len(word_tokens(candidate.sentence))
            for candidate, llm_score, conditional_score in zip(candidates, llm, conditional, strict=True)]


def choose_candidate(
    candidates: Sequence[Any], llm: Sequence[float], conditional: Sequence[float], weights: dict[str, float],
) -> int:
    """Índice de la candidata de mayor puntuación combinada; en empate, la primera del WFST.

    Misma combinación que CandidateTable: acústica + ngrama·trigrama + llm·LLM
    + condicionada·adaptador + palabras·número de palabras.
    """
    scores = combined_scores(candidates, llm, conditional, weights)
    return max(range(len(scores)), key=lambda index: (scores[index], -index))
