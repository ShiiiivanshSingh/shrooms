import json
import os
from pathlib import Path
from typing import List, Dict, Any
import torch
from transformers import AutoTokenizer
from .models import RobertaTriAttnConfig, RobertaTriAttnForHallucination


def load_checkpoint(path: str):
	ckpt = torch.load(path, map_location="cpu")
	backbone = ckpt.get("tokenizer", "roberta-base")
	model = RobertaTriAttnForHallucination(RobertaTriAttnConfig(backbone_name=backbone, pooling="attn"))
	model.load_state_dict(ckpt["state_dict"]) 
	model.eval()
	tok = AutoTokenizer.from_pretrained(backbone)
	return model, tok


def explain_tokens(tokenizer, input_ids, weights):
	toks = tokenizer.convert_ids_to_tokens(input_ids.tolist())
	w = weights.tolist()
	pairs = list(zip(toks, w))
	return pairs


def run_infer(ckpt_path: str, input_json: str, output_json: str):
	from .data import load_shroom_json
	records = load_shroom_json(input_json)
	model, tok = load_checkpoint(ckpt_path)
	outs: List[Dict[str, Any]] = []
	for rec in records:
		parts = []
		if rec.src:
			parts.append(f"[SRC] {rec.src}")
		if rec.tgt:
			parts.append(f"[TGT] {rec.tgt}")
		parts.append(f"[HYP] {rec.hyp}")
		text = " \n ".join(parts)
		enc = tok(text, max_length=384, padding="max_length", truncation=True, return_tensors="pt")
		with torch.no_grad():
			logits, _, rationale = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], labels=None, return_rationale=True)
			prob_h = torch.softmax(logits, dim=-1)[0, 1].item()
			label = "Hallucination" if prob_h >= 0.5 else "Not Hallucination"
			pairs = explain_tokens(tok, enc["input_ids"][0], rationale[0])
		outs.append({
			"id": rec.id,
			"prob_hallucination": prob_h,
			"label": label,
			"rationale": pairs,
		})
	Path(os.path.dirname(output_json) or ".").mkdir(parents=True, exist_ok=True)
	Path(output_json).write_text(json.dumps(outs, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
	import argparse
	ap = argparse.ArgumentParser()
	ap.add_argument("--ckpt", required=True)
	ap.add_argument("--input", required=True)
	ap.add_argument("--output", required=True)
	args = ap.parse_args()
	run_infer(args.ckpt, args.input, args.output) 