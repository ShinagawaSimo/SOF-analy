"""Compute symmetric ONNX scores for question pairs."""

from pathlib import Path


class PairCrossEncoder:
    """Use the duplicate classifier in both directions to obtain a symmetric score."""

    def __init__(self, model_dir):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        padding_id = self.tokenizer.token_to_id("<pad>")
        if padding_id is None:
            raise ValueError("Expected a RoBERTa tokenizer with a <pad> token.")
        self.tokenizer.enable_padding(pad_id=padding_id, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {item.name for item in self.session.get_inputs()}

    def predict(self, pairs, max_tokens=192, batch_size=16):
        import numpy as np

        self.tokenizer.enable_truncation(max_length=max_tokens, strategy="longest_first")
        scores = []
        for offset in range(0, len(pairs), batch_size):
            batch = pairs[offset:offset + batch_size]
            both_orders = batch + [(right, left) for left, right in batch]
            encodings = self.tokenizer.encode_batch(both_orders)
            fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
            inputs = {
                name: np.asarray([getattr(encoding, fields[name]) for encoding in encodings], dtype=np.int64)
                for name in self.input_names
            }
            logits = self.session.run(None, inputs)[0]
            if logits.shape != (len(both_orders), 1):
                raise ValueError(f"Expected one duplicate logit per pair, got {logits.shape}.")
            probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits[:, 0].astype(np.float64), -80, 80)))
            scores.extend(((probabilities[:len(batch)] + probabilities[len(batch):]) / 2).tolist())
        return scores


def question_input(question, include_body):
    title = question["title"]
    if not include_body:
        return title
    body = question["body"][:1400]
    return f"{title}\n{body}" if body else title
