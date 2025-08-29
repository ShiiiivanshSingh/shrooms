import math
import os
from pathlib import Path
from typing import Optional
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from accelerate import Accelerator
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from tqdm import tqdm
from .data import load_shroom_json, ShroomDataset
from .models import RobertaTriAttnConfig, RobertaTriAttnForHallucination


def train(
	train_path: str,
	val_path: Optional[str] = None,
	backbone: str = "roberta-base",
	batch_size: int = 16,
	lr: float = 2e-5,
	num_epochs: int = 3,
	warmup_ratio: float = 0.06,
	max_length: int = 384,
	out_dir: str = "outputs/shroom_guard",
	seed: int = 42,
):
	torch.manual_seed(seed)
	accel = Accelerator()
	os.makedirs(out_dir, exist_ok=True)

	tok = AutoTokenizer.from_pretrained(backbone)
	train_recs = load_shroom_json(train_path)
	val_recs = load_shroom_json(val_path) if val_path else []
	train_ds = ShroomDataset(train_recs, tok, max_length=max_length)
	val_ds = ShroomDataset(val_recs, tok, max_length=max_length) if val_recs else None

	model = RobertaTriAttnForHallucination(RobertaTriAttnConfig(backbone_name=backbone, pooling="attn"))
	opt = torch.optim.AdamW(model.parameters(), lr=lr)

	train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
	val_dl = DataLoader(val_ds, batch_size=batch_size) if val_ds else None

	t_total = num_epochs * math.ceil(len(train_dl))
	warmup_steps = int(warmup_ratio * t_total)
	sched = get_linear_schedule_with_warmup(opt, warmup_steps, t_total)

	model, opt, train_dl, val_dl, sched = accel.prepare(model, opt, train_dl, val_dl, sched)

	best_f1 = -1.0
	for epoch in range(num_epochs):
		model.train()
		pbar = tqdm(train_dl, disable=not accel.is_local_main_process)
		for batch in pbar:
			opt.zero_grad()
			logits, loss, _ = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch.get("labels"))
			accel.backward(loss)
			opt.step()
			sched.step()
			pbar.set_description(f"epoch {epoch+1} loss {loss.item():.4f}")

		if val_dl is not None:
			model.eval()
			all_labels, all_probs = [], []
			with torch.no_grad():
				for batch in val_dl:
					logits, _, _ = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=None)
					probs = torch.softmax(logits, dim=-1)[:, 1]
					all_probs.extend(accel.gather_for_metrics(probs).cpu().tolist())
					all_labels.extend(accel.gather_for_metrics(batch["labels"]).cpu().tolist())
			acc = accuracy_score(all_labels, [1 if p>=0.5 else 0 for p in all_probs])
			f1 = f1_score(all_labels, [1 if p>=0.5 else 0 for p in all_probs])
			try:
				auc = roc_auc_score(all_labels, all_probs)
			except Exception:
				auc = float("nan")
			if accel.is_local_main_process:
				print({"acc": acc, "f1": f1, "auc": auc})
				Path(out_dir).mkdir(parents=True, exist_ok=True)
				torch.save({"epoch": epoch+1, "state_dict": accel.get_state_dict(model), "tokenizer": backbone}, os.path.join(out_dir, "last.pt"))
				if f1 > best_f1:
					best_f1 = f1
					torch.save({"epoch": epoch+1, "state_dict": accel.get_state_dict(model), "tokenizer": backbone}, os.path.join(out_dir, "best.pt"))


if __name__ == "__main__":
	import argparse
	ap = argparse.ArgumentParser()
	ap.add_argument("--train", required=True)
	ap.add_argument("--val", required=False)
	ap.add_argument("--backbone", default="roberta-base")
	ap.add_argument("--batch_size", type=int, default=16)
	ap.add_argument("--lr", type=float, default=2e-5)
	ap.add_argument("--epochs", type=int, default=3)
	ap.add_argument("--warmup_ratio", type=float, default=0.06)
	ap.add_argument("--max_length", type=int, default=384)
	ap.add_argument("--out_dir", default="outputs/shroom_guard")
	ap.add_argument("--seed", type=int, default=42)
	args = ap.parse_args()
	train(
		train_path=args.train,
		val_path=args.val,
		backbone=args.backbone,
		batch_size=args.batch_size,
		lr=args.lr,
		num_epochs=args.epochs,
		warmup_ratio=args.warmup_ratio,
		max_length=args.max_length,
		out_dir=args.out_dir,
		seed=args.seed,
	) 