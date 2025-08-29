import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict, Any


LABEL_MAP = {"Hallucination": 1, "Not Hallucination": 0}


@dataclass
class ShroomRecord:
	id: Optional[int]
	src: Optional[str]
	tgt: Optional[str]
	hyp: str
	task: Optional[str]
	label_text: Optional[str]
	label: Optional[int]
	prob: Optional[float]
	meta: Dict[str, Any]


def load_shroom_json(path: str | Path) -> List[ShroomRecord]:
	p = Path(path)
	text = p.read_text(encoding="utf-8")
	data = None
	text_strip = text.strip()
	if not text_strip:
		return []
	# try array json first, otherwise jsonl
	try:
		data = json.loads(text_strip)
		if isinstance(data, dict):
			data = data.get("data") or data.get("examples") or []
	except json.JSONDecodeError:
		data = [json.loads(line) for line in text_strip.splitlines() if line.strip()]

	records: List[ShroomRecord] = []
	for ex in data:
		id_val = ex.get("id")
		src = ex.get("src")
		tgt = ex.get("tgt")
		hyp = ex.get("hyp") or ex.get("prediction") or ex.get("output") or ""
		task = ex.get("task")
		label_text = ex.get("label")
		label = LABEL_MAP.get(label_text) if label_text is not None else None
		prob = ex.get("p(Hallucination)") or ex.get("p_hallucination")
		meta = {k: v for k, v in ex.items() if k not in {"id", "src", "tgt", "hyp", "task", "label", "p(Hallucination)"}}
		records.append(ShroomRecord(id=id_val, src=src, tgt=tgt, hyp=hyp, task=task, label_text=label_text, label=label, prob=prob, meta=meta))
	return records


from torch.utils.data import Dataset


class ShroomDataset(Dataset):
	def __init__(self, records: List[ShroomRecord], tokenizer, max_length: int = 512):
		self.records = records
		self.tok = tokenizer
		self.max_length = max_length

	def __len__(self):
		return len(self.records)

	def __getitem__(self, idx):
		rec = self.records[idx]
		# concatenate tri-input: [SRC] ... [TGT] ... [HYP] ...
		parts = []
		if rec.src:
			parts.append(f"[SRC] {rec.src}")
		if rec.tgt:
			parts.append(f"[TGT] {rec.tgt}")
		parts.append(f"[HYP] {rec.hyp}")
		text = " \n ".join(parts)
		enc = self.tok(
			text,
			max_length=self.max_length,
			padding="max_length",
			truncation=True,
			return_tensors="pt",
			return_offsets_mapping=False,
		)
		item = {k: v.squeeze(0) for k, v in enc.items() if k != "offset_mapping"}
		if rec.label is not None:
			item["labels"] = int(rec.label)
		item["meta_id"] = -1 if rec.id is None else int(rec.id)
		return item 