from dataclasses import dataclass
from typing import Optional, Tuple
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel


DEFAULT_BACKBONE = "roberta-base"


@dataclass
class RobertaTriAttnConfig(PretrainedConfig):
	model_type: str = "roberta_triattn"
	backbone_name: str = DEFAULT_BACKBONE
	hidden_dropout_prob: float = 0.1
	attn_dropout_prob: float = 0.1
	num_labels: int = 2
	pooling: str = "cls"
	use_attention_rationale: bool = True

	def __init__(self, **kwargs):
		backbone_name = kwargs.pop("backbone_name", DEFAULT_BACKBONE)
		super().__init__(**kwargs)
		self.backbone_name = backbone_name
		self.hidden_dropout_prob = kwargs.get("hidden_dropout_prob", 0.1)
		self.attn_dropout_prob = kwargs.get("attn_dropout_prob", 0.1)
		self.num_labels = kwargs.get("num_labels", 2)
		self.pooling = kwargs.get("pooling", "cls")
		self.use_attention_rationale = kwargs.get("use_attention_rationale", True)


class RobertaTriAttnForHallucination(PreTrainedModel):
	config_class = RobertaTriAttnConfig

	def __init__(self, config: RobertaTriAttnConfig):
		super().__init__(config)
		self.backbone_cfg = AutoConfig.from_pretrained(config.backbone_name)
		self.backbone = AutoModel.from_pretrained(config.backbone_name, config=self.backbone_cfg)
		hsz = self.backbone_cfg.hidden_size
		self.dropout = nn.Dropout(config.hidden_dropout_prob)
		self.attn = nn.Sequential(
			nn.Linear(hsz, hsz // 2),
			nn.Tanh(),
			nn.Dropout(config.attn_dropout_prob),
			nn.Linear(hsz // 2, 1),
		)
		self.classifier = nn.Linear(hsz, config.num_labels)
		self.post_init()

	def forward(
		self,
		input_ids: torch.Tensor,
		attention_mask: Optional[torch.Tensor] = None,
		token_type_ids: Optional[torch.Tensor] = None,
		labels: Optional[torch.Tensor] = None,
		return_rationale: bool = True,
	) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
		out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
		h = out.last_hidden_state
		if self.config.pooling == "cls":
			pooled = h[:, 0]
		else:
			logits_attn = self.attn(h).squeeze(-1)
			if attention_mask is not None:
				logits_attn = logits_attn.masked_fill(attention_mask == 0, -1e4)
			weights = torch.softmax(logits_attn, dim=-1)
			pooled = torch.bmm(weights.unsqueeze(1), h).squeeze(1)
		pooled = self.dropout(pooled)
		logits = self.classifier(pooled)
		loss = None
		if labels is not None:
			loss = nn.functional.cross_entropy(logits, labels)
		rationale = None
		if return_rationale:
			logits_attn = self.attn(h).squeeze(-1)
			if attention_mask is not None:
				logits_attn = logits_attn.masked_fill(attention_mask == 0, -1e4)
			rationale = torch.softmax(logits_attn, dim=-1)
		return logits, loss, rationale 