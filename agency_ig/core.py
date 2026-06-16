"""Core module: BERTAgent-based Integrated Gradients extraction."""

import re

import ftfy
import numpy as np
import pandas as pd
import spacy
import torch
from captum.attr import IntegratedGradients
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def _get_device():
    """Select CUDA if available, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class AgencyIG:
    """Extract word-level Integrated Gradients attributions using BERTAgent.

    Parameters
    ----------
    device : torch.device or None
        Compute device. Defaults to CUDA if available, else CPU.
    n_steps : int
        Number of Riemann-approximation steps for IG (default 300).
    max_length : int
        Maximum token length for the tokenizer (default 128).
    """

    MODEL_NAME = "EnchantedStardust/bertagent-best"
    REVISION = "5bae55efbd95dd51759d275410cea36c81109227"
    # RoBERTa special token IDs: 0 = <pad>, 2 = </s>
    SPECIAL_IDS = {0, 2}

    def __init__(self, device=None, n_steps=300, max_length=128):
        self.device = device or _get_device()
        self.n_steps = n_steps
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.MODEL_NAME, do_lower_case=True, revision=self.REVISION
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.MODEL_NAME, num_labels=1, revision=self.REVISION
        ).to(self.device)

        self.nlp = spacy.load("en_core_web_sm")

        # Populated after extract_ig()
        self.df = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_ig(self, sentences):
        """Compute IG attributions for a list of sentences.

        Returns a DataFrame with columns:
            text, agency, baseline, tokens, attributions
        """
        cleaned = self._clean_sentences(sentences)

        tokenized = self.tokenizer(
            cleaned,
            add_special_tokens=True,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_attention_mask=True,
            return_tensors="pt",
            return_token_type_ids=False,
            return_offsets_mapping=True,
        )

        dataset = TensorDataset(
            tokenized["input_ids"],
            tokenized["attention_mask"],
            tokenized["offset_mapping"],
        )
        dataloader = DataLoader(dataset, batch_size=1)

        self.model.eval()
        results = []

        for idx, batch in enumerate(tqdm(dataloader, desc="Computing IG")):
            input_ids = batch[0].to(self.device)
            attention_mask = batch[1].to(self.device)
            offset_mapping = batch[2]
            text = cleaned[idx]

            embeddings = self.model.roberta.embeddings.word_embeddings(
                input_ids
            ).detach()
            baseline = self._zero_baseline(input_ids, embeddings)

            # Closure over attention_mask for the IG forward function
            def forward_fn(embeds):
                out = self.model.roberta(
                    inputs_embeds=embeds, attention_mask=attention_mask
                )
                return self.model.classifier(out.last_hidden_state)

            embeddings.requires_grad = True
            ig = IntegratedGradients(forward_fn)
            attrs = ig.attribute(
                inputs=embeddings,
                baselines=baseline,
                internal_batch_size=1,
                target=0,
                n_steps=self.n_steps,
                return_convergence_delta=False,
            )
            # Sum over embedding dimension → per-token scalar
            attrs = attrs.sum(dim=2).squeeze(0).detach().cpu().numpy()

            # Map RoBERTa tokens → SpaCy tokens
            mapped = self._spacy_map(
                text, input_ids[0].cpu(), offset_mapping[0], attrs
            )

            # Agency and baseline scores
            with torch.no_grad():
                agency = self.model(
                    inputs_embeds=embeddings, attention_mask=attention_mask
                )["logits"].item()
                base_score = self.model(
                    inputs_embeds=baseline, attention_mask=attention_mask
                )["logits"].item()

            mapped["agency"] = agency
            mapped["baseline"] = base_score
            results.append(mapped)

            torch.cuda.empty_cache()

        self.df = pd.DataFrame(
            {
                "text": sentences,
                "agency": [r["agency"] for r in results],
                "baseline": [r["baseline"] for r in results],
                "tokens": [r["tokens"] for r in results],
                "attributions": [r["attributions"] for r in results],
            }
        )
        return self.df

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_sentences(sentences):
        """Collapse whitespace and fix encoding."""
        return [
            ftfy.fix_text(re.sub(r"\s\s+", " ", s).strip()) for s in sentences
        ]

    def _zero_baseline(self, input_ids, embeddings):
        """Zero baseline preserving special-token embeddings (CLS, SEP, PAD)."""
        baseline = torch.zeros_like(embeddings).to(self.device)
        for i, ids in enumerate(input_ids):
            for j, tok_id in enumerate(ids):
                if tok_id.item() in self.SPECIAL_IDS:
                    baseline[i, j, :] = embeddings[i, j, :]
        return baseline

    def _spacy_map(self, text, token_ids, offsets, attributions):
        """Align RoBERTa sub-word attributions to SpaCy word tokens."""
        roberta_tokens = self.tokenizer.convert_ids_to_tokens(token_ids.tolist())
        triplets = [
            (tok.replace("Ġ", ""), attr, off)
            for tok, attr, off in zip(roberta_tokens, attributions, offsets)
            if tok not in ("<pad>", "<s>", "</s>")
        ]
        f_tokens, f_attrs, f_offsets = zip(*triplets)

        doc = self.nlp(text)
        s_tokens = [t.text for t in doc]
        s_offsets = [(t.idx, t.idx + len(t.text)) for t in doc]
        s_attrs = np.zeros(len(s_tokens))

        si, ri = 0, 0
        while si < len(s_offsets) and ri < len(f_offsets):
            s_start, s_end = s_offsets[si]
            r_start, r_end = f_offsets[ri]
            if s_start <= r_start < s_end:
                s_attrs[si] += f_attrs[ri]
                if r_end <= s_end:
                    ri += 1
                else:
                    si += 1
            elif r_start < s_start:
                ri += 1
            else:
                si += 1

        return {
            "tokens": s_tokens,
            "attributions": s_attrs,
            "roberta_tokens": np.array(f_tokens),
            "roberta_attributions": np.array(f_attrs),
        }
