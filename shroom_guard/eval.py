import json
from pathlib import Path
from typing import Dict, Any
import torch
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, precision_recall_fscore_support
from transformers import AutoTokenizer
from .data import load_shroom_json
from .models import RobertaTriAttnConfig, RobertaTriAttnForHallucination


def evaluate(ckpt_path: str, data_path: str, out_json: str | None = None) -> Dict[str, Any]:
	ckpt = torch.load(ckpt_path, map_location="cpu")
	backbone = ckpt.get("tokenizer", "roberta-base")
	model = RobertaTriAttnForHallucination(RobertaTriAttnConfig(backbone_name=backbone, pooling="attn"))
	model.load_state_dict(ckpt["state_dict"]) 
	model.eval()
	tok = AutoTokenizer.from_pretrained(backbone)

	recs = load_shroom_json(data_path)
	labels, probs = [], []
	for rec in recs:
		parts = []
		if rec.src:
			parts.append(f"[SRC] {rec.src}")
		if rec.tgt:
			parts.append(f"[TGT] {rec.tgt}")
		parts.append(f"[HYP] {rec.hyp}")
		text = " \n ".join(parts)
		enc = tok(text, max_length=384, padding="max_length", truncation=True, return_tensors="pt")
		with torch.no_grad():
			logits, _, _ = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], labels=None, return_rationale=False)
			prob_h = torch.softmax(logits, dim=-1)[0, 1].item()
		probs.append(prob_h)
		if rec.label is not None:
			labels.append(rec.label)

	preds = [1 if p >= 0.5 else 0 for p in probs]
	acc = accuracy_score(labels, preds) if labels else None
	p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary") if labels else (None, None, None, None)
	try:
		auc = roc_auc_score(labels, probs) if labels else None
	except Exception:
		auc = None
	metrics = {"accuracy": acc, "precision": p, "recall": r, "f1": f1, "auc": auc}
	if out_json:
		Path(out_json).write_text(json.dumps({"metrics": metrics, "probs": probs}, ensure_ascii=False, indent=2), encoding="utf-8")
	return metrics


if __name__ == "__main__":
	import argparse
	ap = argparse.ArgumentParser()
	ap.add_argument("--ckpt", required=True)
	ap.add_argument("--data", required=True)
	ap.add_argument("--out", required=False)
	args = ap.parse_args()
	m = evaluate(args.ckpt, args.data, args.out)
	print(m) 