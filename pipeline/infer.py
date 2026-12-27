"""Ask a frozen model about each X-ray and save its scores.

Score = log P(yes) - log P(no) at the first answer token. Nothing is generated.
The X-ray is read once and its cached state is reused for all questions, which is what makes
a laptop run possible. Phase 2 compares this with the ordinary way.
"""
import copy
import csv
import hashlib
import os

import numpy as np
import pandas as pd

import settings as S

os.environ["USE_HUB_KERNELS"] = "NO"     # no outside code is fetched while a model runs

ASKS = [(f, i, p.format(f=q)) for f, q in S.QUESTIONS.items() for i, p in enumerate(S.PROMPTS)]
RATES = [(f, S.RATING.format(f=q)) for f, q in S.QUESTIONS.items()]
SCORE_COLS = [f"{f}|{i}" for f, i, _ in ASKS]
RATE_COLS = [f"{f}|rating" for f, _ in RATES]
# share of the probability on valid answers: one per yes/no wording, and one for the rating
MASS_COLS = [f"mass|{i}" for i in range(len(S.PROMPTS))] + ["mass|rating"]
FIELDS = ["image_id", *SCORE_COLS, *RATE_COLS, *MASS_COLS, "wording"]
# changes whenever a question or the grouping does, so old and new scores cannot be mixed
WORDING = hashlib.sha256(repr((ASKS, RATES, S.QUESTION_GROUP)).encode()).hexdigest()[:8]


# how much is calculated in 32-bit, cheapest first; the 4-bit weights are the same in all
ARITHMETICS = ["16bit",      # nothing
               "image32",    # the part that reads the picture
               "mixed32",    # everything except the inside of the 4-bit layers
               "full32"]     # everything


def set_arithmetic(model, how):
    """Widen a model that was loaded in 16-bit. It can only go up the list, never back."""
    import torch
    step = ARITHMETICS.index(how)
    if step == 0:
        return
    image = [m for n, m in model.named_modules()
             if n.rsplit(".", 1)[-1] in ("vision_tower", "multi_modal_projector", "visual")]
    if not image:
        raise ValueError("cannot find the part that reads the picture")
    for m in image:
        m.float()
    if step == 1:
        return
    words = model.get_input_embeddings()
    for m in model.modules():
        if hasattr(m, "compute_dtype"):                          # a 4-bit layer
            m.compute_dtype = torch.float32 if step == 3 else torch.bfloat16
            m.compute_type_is_set = True
        elif m is not words and m is not model.lm_head:
            for p in m.parameters(recurse=False):
                if p.is_floating_point():
                    p.data = p.data.float()
    # the big word table stays in 16-bit, which loses nothing; Gemma's scaling of the words is
    # redone in 32-bit, with the scale rounded as the model was trained with
    def widened(m, args, y):
        scale = getattr(m, "embed_scale", None)
        x = torch.nn.functional.embedding(args[0], m.weight).float()
        return x if scale is None else x * scale.to(m.weight.dtype).float()
    if not getattr(words, "widened", False):
        words.register_forward_hook(widened)
        words.widened = True


def first_ids(tok, words):
    return sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})


class VisionLanguageModel:
    def __init__(self, model, processor):
        self.model, self.processor = model, processor
        self.pixels, self.stamp = model.dtype, ""
        tok = processor.tokenizer
        self.yes = first_ids(tok, ["yes", "Yes", " yes", " Yes"])
        self.no = first_ids(tok, ["no", "No", " no", " No"])
        self.digits = [first_ids(tok, [str(k)]) for k in range(1, 6)]
        flat = [t for d in self.digits for t in d]
        if set(self.yes) & set(self.no) or len(set(flat)) != 5:
            raise ValueError("answers share a first token; this scoring cannot be used")
        if getattr(model.config.get_text_config(), "final_logit_softcapping", None):
            raise ValueError("this model bends its final scores; read() would be wrong")
        self.texts = [t for _, _, t in ASKS] + [t for _, t in RATES]

    @classmethod
    def load(cls, name, four_bit=True):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        kw = {"device_map": "auto", "dtype": torch.bfloat16}
        if four_bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                # the part that reads the picture stays at full precision
                llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "visual",
                                       "lm_head"],
                bnb_4bit_compute_dtype=torch.bfloat16)
        for local in (True, False):            # use the saved copy; download only if there is none
            try:
                return cls(
                    AutoModelForImageTextToText.from_pretrained(name, local_files_only=local,
                                                                **kw).eval(),
                    AutoProcessor.from_pretrained(name, local_files_only=local))
            except OSError:
                if not local:
                    raise

    def widen(self, how):
        """Set the arithmetic. Saved scores carry its name, so two kinds cannot be mixed."""
        import torch
        set_arithmetic(self.model, how)
        if how != "16bit":
            self.pixels, self.stamp = torch.float32, "+" + how
        return self

    def chat(self, text):
        """The full prompt as a string, cut where the question starts."""
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        s = self.processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
        at = s.rindex(text)
        return s[:at], s[at:]

    def encode(self, text, image):
        x = self.processor(text=[text], images=[image], return_tensors="pt",
                           add_special_tokens=False).to(self.model.device)
        x["pixel_values"] = x["pixel_values"].to(self.pixels)
        return x

    def ends_plain(self, image, texts):
        import torch
        out = []
        for t in texts:
            with torch.inference_mode():
                x = self.encode("".join(self.chat(t)), image)
                out.append(self.model.model(**x).last_hidden_state[0, -1])
        return torch.stack(out)

    def ends_fast(self, image, texts):
        start, _ = self.chat(texts[0])
        tails = [self.processor.tokenizer.encode(self.chat(t)[1], add_special_tokens=False)
                 for t in texts]
        return ends_from_prefix(self.model.model, self.encode(start, image), tails,
                                S.QUESTION_GROUP)

    def tokens_match(self, image):
        """The prefix plus each tail must be exactly the tokens of the ordinary prompt."""
        for t in self.texts:
            a, b = self.chat(t)
            whole = self.encode(a + b, image)["input_ids"][0].tolist()
            parts = self.encode(a, image)["input_ids"][0].tolist() + \
                self.processor.tokenizer.encode(b, add_special_tokens=False)
            if whole != parts:
                return False
        return True

    def read(self, h):
        """Last hidden states (questions x width) -> one row of numbers.

        The few answer tokens are scored in 32-bit. In 16-bit, scores near 20 come in steps of
        0.125, which would add rounding noise to every log-odds.
        """
        import torch
        from accelerate.utils import align_module_device
        head, n = self.model.lm_head, len(ASKS)
        def pick(rows, tokens):
            bias = 0 if head.bias is None else head.bias[tokens].float()
            return (rows.float() @ head.weight[tokens].float().T + bias).logsumexp(1)
        # align_module_device brings the weights in when part of the model sits in normal memory
        with torch.inference_mode(), align_module_device(head, h.device):
            y, no = pick(h[:n], self.yes), pick(h[:n], self.no)
            d = torch.stack([pick(h[n:], k) for k in self.digits], 1).softmax(1)
            rating = d @ torch.arange(1.0, 6.0, device=d.device)
            p = head(h.to(head.weight.dtype)).float().softmax(-1)
            answers = p[:n][:, self.yes + self.no].sum(1).view(-1, len(S.PROMPTS)).mean(0)
            digits = p[n:][:, [t for k in self.digits for t in k]].sum(1).mean()
        return [*(y - no).tolist(), *rating.tolist(), *answers.tolist(), digits.item()]

    def score(self, image, fast=True):
        f = self.ends_fast if fast else self.ends_plain
        return self.read(f(image, self.texts))


def ends_from_prefix(body, prefix, tails, group):
    """Run the image once, then the question tails in small groups on copies of its cache.

    `body` is the model without its output layer. Returns the last hidden state per question.
    The group size is the same for every X-ray, so rounding affects them all alike.
    """
    import torch
    dev, past, out = prefix["input_ids"].device, prefix["input_ids"].shape[1], []
    with torch.inference_mode():
        image_cache = body(**prefix, use_cache=True).past_key_values
        delta = getattr(body, "rope_deltas", None)      # read once, straight after the image
        delta = None if delta is None else int(delta[0, 0])
        for at in range(0, len(tails), group):
            part = tails[at:at + group]
            n, longest = len(part), max(map(len, part))
            ids = torch.zeros((n, longest), dtype=torch.long, device=dev)
            mask = torch.zeros((n, past + longest), dtype=torch.long, device=dev)
            for i, t in enumerate(part):
                ids[i, :len(t)] = torch.tensor(t, device=dev)
                mask[i, :past + len(t)] = 1
            cache = copy.deepcopy(image_cache)
            cache.batch_repeat_interleave(n)
            extra = {}
            if delta is not None:      # Qwen numbers image tokens in 3-D, so say where text resumes
                pos = torch.arange(past + delta, past + delta + longest, device=dev)
                extra["position_ids"] = pos.view(1, 1, -1).expand(3, n, -1)
            h = body(input_ids=ids, attention_mask=mask, past_key_values=cache, use_cache=True,
                     **extra).last_hidden_state
            out.append(h[torch.arange(n, device=dev),
                         torch.tensor([len(t) - 1 for t in part], device=dev)])
    return torch.cat(out)


class Classifier:
    """TorchXRayVision DenseNet trained on MIMIC-CXR, which none of our test data comes from."""
    NAMES = {"Cardiomegaly": "Cardiomegaly", "Pleural effusion": "Effusion",
             "Atelectasis": "Atelectasis", "Pneumothorax": "Pneumothorax",
             "Lung opacity": "Lung Opacity"}

    def __init__(self, weights):
        import torch
        import torchxrayvision as xrv
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.xrv, self.model = xrv, xrv.models.DenseNet(weights=weights).eval().to(self.dev)
        self.at = [self.model.pathologies.index(v) for v in self.NAMES.values()]

    def score(self, image, fast=True):
        import torch
        from torchvision.transforms.functional import center_crop, resize
        x = torch.from_numpy(np.array(image.convert("L"), dtype=np.float32))[None]
        x = center_crop(resize(x / 255 * 2048 - 1024, 224, antialias=True), 224)
        with torch.inference_mode():
            p = self.model(x[None].to(self.dev))[0, self.at].double().clamp(1e-6, 1 - 1e-6)
        s = torch.logit(p).tolist()
        k = len(S.PROMPTS)
        return [*(v for v in s for _ in range(k)), *(1 + 4 * p).tolist(), *[1.0] * len(MASS_COLS)]


def load(key, four_bit=True, arithmetic=None):
    name = S.MODELS[key]
    if key == "densenet":
        return Classifier(name)
    how = arithmetic or S.ARITHMETIC[key]
    if not four_bit and how != "16bit":
        raise NotImplementedError("the full model is only set up for 16-bit arithmetic")
    return VisionLanguageModel.load(name, four_bit).widen(how)


def finished(path, stamp=""):
    """Image ids already saved. A line cut short by a crash is removed first."""
    if not path.exists():
        return set()
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    if lines and lines[0].strip() != ",".join(FIELDS):
        raise ValueError(f"{path.name} has other columns; rename it before starting again")
    good = [x for x in lines if x.endswith("\n") and x.count(",") == len(FIELDS) - 1]
    if len(good) != len(lines):
        path.write_text("".join(good), encoding="utf-8")
    if any(x.rstrip().rsplit(",", 1)[1] != WORDING + stamp for x in good[1:]):
        raise ValueError(f"{path.name} was made with other questions or arithmetic; "
                         "rename it first")
    return {x.split(",", 1)[0] for x in good[1:]}


def run(scorer, images, path, fast=True, every=200):
    """Append one line per X-ray, so a stopped run carries on where it left off."""
    import time
    stamp = getattr(scorer, "stamp", "")
    done, new, start = finished(path, stamp), 0, time.time()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if path.stat().st_size == 0:
            w.writerow(FIELDS)
        for row, im in images(done):
            w.writerow([row.image_id, *(f"{v:.5f}" for v in scorer.score(im, fast)),
                        WORDING + stamp])
            fh.flush()
            new += 1
            if new % every == 0:
                print(f"{new} X-rays, {(time.time() - start) / new:.2f} s each", flush=True)
    return new, (time.time() - start) / max(new, 1)


def load_scores(path):
    """One row per X-ray: mean log-odds per finding, plus the parts used in phase 5."""
    d = pd.read_csv(path, dtype={"image_id": str}).drop_duplicates("image_id")
    out = {"image_id": d.image_id, "answer_mass": d[MASS_COLS[:-1]].mean(axis=1),
           **{c: d[c] for c in MASS_COLS}}
    for f in S.QUESTIONS:
        p = d[[f"{f}|{i}" for i in range(len(S.PROMPTS))]]
        out[f"{f}|mean"], out[f"{f}|spread"] = p.mean(axis=1), p.std(axis=1)
        out[f"{f}|first"], out[f"{f}|rating"] = p.iloc[:, 0], d[f"{f}|rating"]
    return pd.DataFrame(out)
