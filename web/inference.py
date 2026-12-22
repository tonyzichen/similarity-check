"""Load only exported local weights; never train or fetch a remote model."""

import hashlib
import json
import math


class Predictor:
    def __init__(self, settings):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        run = settings.run_dir
        model_dir = run / "best"
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        threshold = json.loads((run / "best_threshold.json").read_text(encoding="utf-8"))
        self.threshold = float(threshold["threshold"])
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError("Invalid validation threshold")
        self.max_length = config["max_length"]
        if type(self.max_length) is not int or self.max_length <= 0:
            raise ValueError("Invalid training max_length")
        # Version includes weights, tokenizer, threshold, and tokenization length.
        # Replacing any of these artifacts must invalidate application-side caches.
        digest = hashlib.sha256()
        artifacts = sorted(p for p in model_dir.iterdir() if p.is_file())
        if not any(p.suffix in {".safetensors", ".bin"} for p in artifacts):
            raise ValueError("Missing exported model weights")
        for path in artifacts:
            digest.update(path.name.encode())
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        digest.update(json.dumps([self.threshold, self.max_length]).encode())
        self.model_version = f"duplicate-{run.name}-{digest.hexdigest()[:16]}"
        device = settings.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True,
        ).to(self.device).eval()
        if self.model.config.num_labels != 2 or self.model.config.id2label.get(1) != "DUPLICATE":
            raise ValueError("Expected binary classifier with DUPLICATE at label 1")
        if self.max_length > self.model.config.max_position_embeddings:
            raise ValueError("Training max_length exceeds model capacity")

    def predict(self, text_a, text_b):
        import torch

        inputs = self.tokenizer(
            text_a, text_b, padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt",
        )
        with torch.inference_mode():
            logits = self.model(**{k: v.to(self.device) for k, v in inputs.items()}).logits
            score = float(logits.float().softmax(-1)[0, 1].cpu().item())
        return score
