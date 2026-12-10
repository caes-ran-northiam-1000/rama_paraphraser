from __future__ import annotations



class RamaGenerator:
    """T5-compatible sequence-to-sequence paraphrase generator."""

    def __init__(self, model_name: str, device: str = "auto",
                 max_input_tokens: int = 512, max_output_tokens: int = 256):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self._torch = torch
        self.device = self._resolve_device(device)
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens = max_output_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @staticmethod
    def _resolve_device(device: str) -> str:
        import torch
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return device

    def generate(self, input_text: str, attempt: int = 1) -> str:
        prompt = f"paraphrase: {input_text}"
        batch = self.tokenizer(
            prompt, return_tensors="pt", truncation=True,
            max_length=self.max_input_tokens
        ).to(self.device)

        # Attempt two deliberately explores a different decoding region.
        temperature = 0.7 if attempt == 1 else 0.9
        top_p = 0.90 if attempt == 1 else 0.95
        with self._torch.inference_mode():
            output_ids = self.model.generate(
                **batch,
                max_new_tokens=self.max_output_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=50,
                repetition_penalty=1.3,
                no_repeat_ngram_size=3,
                num_return_sequences=1,
            )
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
