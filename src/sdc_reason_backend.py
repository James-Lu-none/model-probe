"""Single offline Qwen backend. No model imports during replay."""
from adapters.base import placement, tokenizer
from lsf_confirm_data import require
from sdc_reason_design import BATCH, parse, tokens


def split_response(tok, ids, stops, budget, numeric):
    require(0 < len(ids) <= budget, "bad generated length")
    end = next((i for i, v in enumerate(ids) if v in stops), len(ids))
    stopped = end < len(ids)
    require(stopped or len(ids) == budget, "generation stopped without EOS")
    text = tok.decode(ids[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    work, answer = parse(text, not stopped, numeric)
    # Preserve actual generated tokenization whenever the final line is aligned.
    # Never pass a token containing the natural answer to the two readouts.
    work_ids = tokens(tok, work)
    if tok.decode(ids[:len(work_ids)], clean_up_tokenization_spaces=False) == work:
        work_ids = ids[:len(work_ids)]
    require(tok.decode(work_ids, clean_up_tokenization_spaces=False) == work, "work round trip")
    return dict(text=text, generated_ids=ids[:end+int(stopped)], work_ids=work_ids,
                truncated=not stopped, natural=answer)


def readout_prompts(plan, work, neutral):
    padding = (neutral * (1+len(work)//len(neutral)))[:len(work)]
    prompts = [(plan["prompt_ids"] + material + t["prompt_ids"], t["candidate_ids"])
               for material in (work, padding) for t in plan["tails"]]
    half = len(plan["tails"])
    require(all(len(x[0]) == len(y[0]) for x, y in zip(prompts[:half], prompts[half:], strict=True)),
            "neutral length mismatch")
    return prompts


def pad_id(tok):
    return tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


class Backend:
    def __init__(self, spec, runtime):
        import torch
        from transformers import AutoModelForCausalLM, GenerationConfig
        from truth_cell_scores import score_candidates
        self.torch, self.score = torch, score_candidates
        self.tok, path, actual = tokenizer(spec)
        require(actual == runtime, "runtime or tokenizer drift")
        devices = placement(spec, path, torch)
        self.gpus = spec.gpus
        self.net = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, device_map=devices, local_files_only=True,
            use_safetensors=True, trust_remote_code=False).eval()
        self.net.requires_grad_(False)
        require(all(p.dtype == torch.bfloat16 and p.device.type == "cuda" for p in self.net.parameters())
                and {p.device.index for p in self.net.parameters()} == set(range(spec.gpus))
                and self.net.device == self.net.get_input_embeddings().weight.device,
                "unexpected precision, layout or offload")
        # Llama has no pad token. Left padding is masked, and positions after EOS are cut, so
        # padding with the chat EOS cannot change any generated or scored token.
        pad = pad_id(self.tok)
        self.config = GenerationConfig(do_sample=False, num_beams=1, use_cache=True,
                                       pad_token_id=pad,
                                       eos_token_id=self.net.generation_config.eos_token_id)
        eos = self.config.eos_token_id
        self.stops = sorted(set((eos if isinstance(eos, list) else [eos]) + [self.tok.eos_token_id]))
        require(pad is not None and self.tok.eos_token_id in
                (eos if isinstance(eos, list) else [eos]), "unexpected end tokens")
        self.hardware = dict(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                             eos=self.stops, pad=pad)
        if spec.gpus > 1:
            self.hardware.update(gpus=spec.gpus, placement={k: str(v) for k, v in devices.items()})

    def generate(self, plans):
        torch = self.torch
        budget = plans[0]["budget"]
        width = max(len(p["prompt_ids"]) for p in plans)
        require(width+budget <= self.net.config.max_position_embeddings, "generation exceeds context")
        inputs, masks = [], []
        for p in plans:
            ids = p["prompt_ids"]
            missing = width-len(ids)
            inputs.append([pad_id(self.tok)]*missing + ids)
            masks.append([0]*missing+[1]*len(ids))
        with torch.inference_mode():
            seq = self.net.generate(input_ids=torch.tensor(inputs, device=self.net.device),
                                    attention_mask=torch.tensor(masks, device=self.net.device),
                                    generation_config=self.config, max_new_tokens=budget)
        return [split_response(self.tok, ids, self.stops, budget, len(p["tails"]) == 1)
                for p, ids in zip(plans, seq[:, width:].tolist(), strict=True)]

    def collect(self, mode, plans, neutral):
        if mode == "P":
            return [dict(scores=self.score(self.net, [(q["prompt_ids"], q["candidate_ids"])
                                                      for q in p["direct"]], BATCH)) for p in plans]
        samples = self.generate(plans)
        for p, sample in zip(plans, samples, strict=True):
            prompts = readout_prompts(p, sample["work_ids"], neutral)
            results = self.score(self.net, prompts, BATCH)
            n = len(p["tails"])
            sample.update(scores=results[:n], neutral=results[n:])
        return samples
