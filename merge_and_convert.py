"""Phase 3, Part C (Steps 1-2): merge the best Part A adapter, check it, make a Q4_K_M GGUF, upload it.

    python merge_and_convert.py merge   --adapter cv-assistant-team11/team11-qlora --method qlora --status final
    python merge_and_convert.py convert                 # merged model -> F16 GGUF -> Q4_K_M GGUF -> checks
    python merge_and_convert.py upload                  # Q4_K_M GGUF + model card -> private Hub repo
    python merge_and_convert.py all     --adapter ... --method ... --status ...

Which adapter? The professor says: deploy the BETTER of the two Part A models (standard LoRA or
standard QLoRA), decided on the graded test questions. Not the Unsloth adapter, and not simply the
lower validation loss. Until that decision exists, use --status provisional: every output then
goes to results/phase3/deployment_provisional/ and is labelled provisional.

Step 1 (merge): the adapter is ALWAYS merged into the original 16-bit (fp16) base model, even for a
QLoRA adapter. Verification compares the adapter attached to the fp16 base (before merging) with
the merged fp16 model (after merging): same prompts, same greedy decoding. For a QLoRA adapter it
also answers with the adapter on the 4-bit base (how it was trained) and reports that difference
SEPARATELY: it is caused by switching the base from 4-bit to fp16, not by merging.

Step 2 (convert): llama.cpp convert_hf_to_gguf.py -> F16 GGUF, llama-quantize -> Q4_K_M, then the
GGUF metadata is read back to check the architecture, tensor types, tokenizer and chat template.

Outputs (small, committed): results/phase3/deployment[_provisional]/
  merge_verification.csv, merge_summary.json, gguf_metadata.json, conversion_log.txt, upload_record.json
Large files (NOT committed): <phase3.outputs.work_dir>/deployment[_provisional]/{merged, gguf}
"""
from __future__ import annotations

import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from src.config import base_arg_parser, load_config
from src import phase3 as p3h

LLAMA_FTYPE = {15: "MOSTLY_Q4_K_M", 1: "MOSTLY_F16", 0: "ALL_F32", 7: "MOSTLY_Q8_0"}


# ============================================================================ helpers
def dirs(cfg, status: str) -> tuple[Path, Path]:
    sub = "deployment" if status == "final" else "deployment_provisional"
    return p3h.results_dir(cfg, sub), p3h.work_dir(cfg, sub)


def free():
    """Call after `del model`: return the GPU memory before the next model is loaded."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def next_token_logits(model, tokenizer, question: str, enable_thinking: bool) -> torch.Tensor:
    enc = tokenizer(p3h.prompt_text(tokenizer, question, enable_thinking), return_tensors="pt",
                    add_special_tokens=False).to(next(model.parameters()).device)
    return model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits[0, -1].float().cpu()


def run_questions(model, tokenizer, questions, gen_cfg, enable_thinking, label):
    print(f"\n--- {label}")
    out = {}
    for q in questions:
        g = p3h.generate_answer(model, tokenizer, q["question"], gen_cfg, enable_thinking)
        g["logits"] = next_token_logits(model, tokenizer, q["question"], enable_thinking)
        out[str(q["id"])] = g
        print(f"  [{q['id']:>2}] {g['model_answer'][:110]!r}")
    return out


def first_divergence(a: list[int], b: list[int]):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def resolve_adapter(adapter: str) -> dict:
    """Read adapter_config.json from a local folder or a (private) Hub repo."""
    if Path(adapter).exists():
        path = Path(adapter) / "adapter_config.json"
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(adapter, "adapter_config.json", token=p3h.get_hf_token())
    return json.loads(Path(path).read_text())


# ============================================================================ Step 1: merge
def cmd_merge(cfg, args):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    P, M = cfg["phase3"], cfg["phase3"]["merge"]
    adapter = args.adapter or M["adapter"]
    method = args.method or M["adapter_method"]
    status = args.status or M["adapter_status"]
    if not adapter:
        sys.exit("No adapter given. Use --adapter <hub repo or folder> or set phase3.merge.adapter in config.yaml.")
    if method not in ("lora", "qlora"):
        sys.exit("--method must be 'lora' or 'qlora' (the Part A run the adapter comes from).")
    res, work = dirs(cfg, status)
    merged_dir = Path(args.merged_dir) if args.merged_dir else work / "merged"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Adapter: {adapter} ({method}, {status}); base: {P['base_model']}; device: {device}")
    if status != "final":
        print("PROVISIONAL run: outputs are for testing the pipeline only, not for the report.")

    # --- the adapter must belong to this base model and match the Part A settings
    acfg = resolve_adapter(adapter)
    adapter_checks = {
        "adapter_base_model": acfg.get("base_model_name_or_path"),
        "r": acfg.get("r"), "lora_alpha": acfg.get("lora_alpha"),
        "target_modules": sorted(acfg.get("target_modules") or []),
        "matches_config": (acfg.get("r") == P["lora"]["r"] and acfg.get("lora_alpha") == P["lora"]["lora_alpha"]
                           and sorted(acfg.get("target_modules") or []) == sorted(P["lora"]["target_modules"])),
    }
    base_name = str(acfg.get("base_model_name_or_path", ""))
    if base_name and base_name.split("/")[-1].lower().replace("-unsloth-bnb-4bit", "").replace("-bnb-4bit", "") \
            != P["base_model"].split("/")[-1].lower():
        sys.exit(f"The adapter was trained on {base_name}, not {P['base_model']}.")
    print("Adapter config:", adapter_checks)

    # --- tokenizer: the adapter's copy if it has one (Part A saved it), else the base model's
    base_tok = AutoTokenizer.from_pretrained(P["base_model"])
    try:
        tokenizer = AutoTokenizer.from_pretrained(adapter, token=p3h.get_hf_token())
        tok_source = "adapter"
    except Exception:
        tokenizer, tok_source = base_tok, "base model"
    if tokenizer.chat_template != base_tok.chat_template:
        sys.exit("The adapter's tokenizer has a different chat template from the base model. Investigate first.")
    from src.data import load_test_questions
    tests = [t for t in load_test_questions(cfg) if str(t["id"]) in {str(i) for i in M["verify_question_ids"]}]
    gen = cfg["generation"]
    think = P["enable_thinking"]

    # --- (a) fp16 base + adapter, NOT merged  (reference)
    base = AutoModelForCausalLM.from_pretrained(P["base_model"], dtype=torch.float16, device_map={"": device})
    model = PeftModel.from_pretrained(base, adapter, token=p3h.get_hf_token())
    model.eval()
    before = run_questions(model, tokenizer, tests, gen, think, "fp16 base + adapter (before merging)")

    # --- (b) merge_and_unload: W <- W + (alpha/r) * B @ A, then the LoRA layers are removed
    merged = model.merge_and_unload()
    merged.eval()
    after = run_questions(merged, tokenizer, tests, gen, think, "merged fp16 model (after merging)")

    # --- save the standalone model + tokenizer (+ chat template)
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    p3h.write_json(merged_dir / "cv_assistant_merge_info.json", {
        "base_model": P["base_model"], "adapter": adapter, "method": method, "status": status,
        "dtype": "float16", "merged_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    del merged, model, base
    free()

    # --- (c) reload from disk WITHOUT peft: proves the model is standalone
    reloaded = AutoModelForCausalLM.from_pretrained(merged_dir, dtype=torch.float16, device_map={"": device})
    standalone = {
        "adapter_config_json_present": (merged_dir / "adapter_config.json").exists(),
        "lora_weights_in_state_dict": any("lora_" in k for k in reloaded.state_dict()),
        "model_class": type(reloaded).__name__,
        "files": sorted(p.name for p in merged_dir.iterdir()),
        "size_gb": round(p3h.folder_size_mb(merged_dir) / 1024, 3),
    }
    standalone["ok"] = (not standalone["adapter_config_json_present"] and not standalone["lora_weights_in_state_dict"]
                        and "Peft" not in standalone["model_class"])
    reload_out = run_questions(reloaded, tokenizer, tests, gen, think, "merged model reloaded from disk (no PEFT)")
    del reloaded
    free()

    # --- (d) optional: adapter on the 4-bit base, as the QLoRA model was trained and evaluated
    four = {}
    if method == "qlora" and M["compare_with_4bit_base"] and torch.cuda.is_available() and not args.skip_4bit:
        q = P["quantization"]
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
                                 bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]),
                                 bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"])
        base4 = AutoModelForCausalLM.from_pretrained(P["base_model"], quantization_config=bnb,
                                                     dtype=torch.float16, device_map={"": 0})
        m4 = PeftModel.from_pretrained(base4, adapter, token=p3h.get_hf_token())
        m4.eval()
        four = run_questions(m4, tokenizer, tests, gen, think, "4-bit NF4 base + adapter (how QLoRA was trained)")
        del m4, base4
        free()

    # --- compare and save
    rows = []
    for t in tests:
        i = str(t["id"])
        b, a, r = before[i], after[i], reload_out[i]
        diff = (b["logits"] - a["logits"]).abs().max().item()
        row = {
            "id": i, "question": t["question"], "should_refuse": int(t["should_refuse"]),
            "expected_answer": t["expected_answer"],
            "answer_adapter_fp16_before_merge": b["model_answer"],
            "answer_merged_fp16": a["model_answer"],
            "answer_merged_reloaded": r["model_answer"],
            "identical_text_before_vs_after_merge": int(b["model_answer"] == a["model_answer"]),
            "first_divergent_token_before_vs_after": first_divergence(b["new_token_ids"], a["new_token_ids"]),
            "next_token_logits_max_abs_diff": round(diff, 5),
            "same_top1_next_token": int(b["logits"].argmax() == a["logits"].argmax()),
            "identical_text_merged_vs_reloaded": int(a["model_answer"] == r["model_answer"]),
            "answer_adapter_4bit_base": four.get(i, {}).get("model_answer", "not run"),
            "identical_text_4bit_vs_fp16_adapter": (int(four[i]["model_answer"] == b["model_answer"])
                                                    if i in four else ""),
            "adapter": adapter, "method": method, "status": status,
        }
        rows.append(row)
    p3h.write_csv(res / "merge_verification.csv", rows, list(rows[0].keys()))

    n = len(rows)
    same = sum(r["identical_text_before_vs_after_merge"] for r in rows)
    top1 = sum(r["same_top1_next_token"] for r in rows)
    if same == n:
        verdict = "PASS: merged model gives exactly the same answers as the adapter"
    elif top1 == n and all((r["first_divergent_token_before_vs_after"] or 0) >= 10 for r in rows):
        verdict = ("PASS with fp16 rounding: first tokens identical; a later near-tie token differs in "
                   f"{n - same} answer(s). Read them in merge_verification.csv")
    else:
        verdict = "CHECK: answers differ early. Do not convert until this is understood"
    summary = {
        "status": status, "adapter": adapter, "method": method, "base_model": P["base_model"],
        "merge_base_dtype": "float16", "device": device, "tokenizer_source": tok_source,
        "verified_question_ids": [r["id"] for r in rows], "generation": {**gen, "enable_thinking": think},
        "adapter_checks": adapter_checks, "standalone_check": standalone, "merged_dir": str(merged_dir),
        "identical_answers_before_vs_after_merge": f"{same}/{n}",
        "same_top1_next_token": f"{top1}/{n}",
        "max_next_token_logit_diff": max(r["next_token_logits_max_abs_diff"] for r in rows),
        "identical_answers_merged_vs_reloaded": f"{sum(r['identical_text_merged_vs_reloaded'] for r in rows)}/{n}",
        "four_bit_base_comparison": (f"{sum(int(r['identical_text_4bit_vs_fp16_adapter'] or 0) for r in rows)}/{n} "
                                     "identical (difference caused by the base precision, not by merging)")
        if four else "not run",
        "verdict": verdict,
        "versions": p3h.library_versions(),
    }
    p3h.write_json(res / "merge_summary.json", summary)
    print("\n" + json.dumps({k: summary[k] for k in ("identical_answers_before_vs_after_merge",
                                                     "same_top1_next_token", "max_next_token_logit_diff",
                                                     "identical_answers_merged_vs_reloaded",
                                                     "four_bit_base_comparison", "verdict")}, indent=1))
    print("standalone:", standalone["ok"], "| saved:", merged_dir)
    if not standalone["ok"]:
        sys.exit("The saved model is not standalone (adapter files or LoRA weights found).")
    p3h.backup_to_drive(cfg, res, res.name)
    return summary


# ============================================================================ Step 2: GGUF
class Log:
    def __init__(self, path: Path):
        self.path = path
        path.write_text(f"# conversion log {time.strftime('%Y-%m-%d %H:%M:%S')}\n", encoding="utf-8")

    def run(self, cmd: list[str], cwd=None, check=True) -> str:
        line = "$ " + " ".join(str(c) for c in cmd)
        print(line, flush=True)
        t0 = time.perf_counter()
        p = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True)
        out = (p.stdout or "") + (p.stderr or "")
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(f"\n{line}\n(exit {p.returncode}, {time.perf_counter() - t0:.1f} s)\n{out}\n")
        if check and p.returncode != 0:
            print(out[-3000:])
            sys.exit(f"Command failed (exit {p.returncode}). Full output in {self.path}")
        return out

    def note(self, text: str):
        print(text)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


def ensure_llama_cpp(cfg, log: Log, llama_dir: Path) -> dict:
    G = cfg["phase3"]["gguf"]
    if not (llama_dir / "convert_hf_to_gguf.py").exists():
        log.run(["git", "clone", "--depth", "1", G["llama_cpp_repo"], llama_dir])
        if G["llama_cpp_ref"]:
            log.run(["git", "fetch", "--depth", "1", "origin", G["llama_cpp_ref"]], cwd=llama_dir)
            log.run(["git", "checkout", "FETCH_HEAD"], cwd=llama_dir)
    commit = log.run(["git", "rev-parse", "HEAD"], cwd=llama_dir).strip()
    date = log.run(["git", "log", "-1", "--format=%cd"], cwd=llama_dir).strip()
    quantize = llama_dir / "build" / "bin" / "llama-quantize"
    if not quantize.exists():
        log.note("Building llama-quantize (CPU only, a few minutes)...")
        log.run(["cmake", "-B", "build", "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF",
                 "-DLLAMA_BUILD_EXAMPLES=OFF", "-DCMAKE_BUILD_TYPE=Release"], cwd=llama_dir)
        log.run(["cmake", "--build", "build", "--config", "Release", "-j", "4", "--target", "llama-quantize"],
                cwd=llama_dir)
    # Check that the commands we use exist in THIS llama.cpp version before running them
    conv_help = log.run([sys.executable, "convert_hf_to_gguf.py", "--help"], cwd=llama_dir)
    q_help = log.run([quantize, "--help"], cwd=llama_dir, check=False)
    for flag in ("--outfile", "--outtype"):
        if flag not in conv_help:
            sys.exit(f"convert_hf_to_gguf.py in this llama.cpp version has no {flag} option.")
    if cfg["phase3"]["gguf"]["quant_type"] not in q_help:
        sys.exit(f"llama-quantize in this version does not list {cfg['phase3']['gguf']['quant_type']}.")
    supported = log.run([sys.executable, "convert_hf_to_gguf.py", "--print-supported-models"],
                        cwd=llama_dir, check=False)
    if "Qwen3ForCausalLM" not in supported:
        sys.exit("This llama.cpp version does not list Qwen3ForCausalLM as a supported model.")
    return {"repo": G["llama_cpp_repo"], "commit": commit, "commit_date": date, "quantize_binary": str(quantize)}


def read_gguf(path: Path, gguf_py: Path) -> dict:
    """Read a GGUF file back and return the facts we check."""
    sys.path.insert(0, str(gguf_py))
    from gguf import GGUFReader  # the reader that ships with this llama.cpp version
    from collections import Counter
    with open(path, "rb") as f:
        magic = f.read(4)
    r = GGUFReader(path)

    def val(key):
        f = r.fields.get(key)
        if f is None:
            return None
        try:
            return f.contents()
        except Exception:
            part = f.parts[f.data[0]]
            return bytes(part).decode("utf-8") if part.dtype.kind == "u" and part.dtype.itemsize == 1 else part.tolist()

    tokens = r.fields.get("tokenizer.ggml.tokens")
    types = Counter(t.tensor_type.name for t in r.tensors)
    return {
        "file": path.name, "size_bytes": path.stat().st_size, "size_gib": round(path.stat().st_size / 1024 ** 3, 4),
        "magic_ok": magic == b"GGUF", "gguf_version": val("GGUF.version"),
        "architecture": val("general.architecture"), "name": val("general.name"),
        "file_type": val("general.file_type"), "file_type_name": LLAMA_FTYPE.get(val("general.file_type")),
        "quantization_version": val("general.quantization_version"),
        "context_length": val(f"{val('general.architecture')}.context_length"),
        "block_count": val(f"{val('general.architecture')}.block_count"),
        "tensor_count": len(r.tensors), "tensor_types": dict(types),
        "tokenizer_model": val("tokenizer.ggml.model"), "tokenizer_pre": val("tokenizer.ggml.pre"),
        "vocab_size": len(tokens.data) if tokens else None,
        "eos_token_id": val("tokenizer.ggml.eos_token_id"), "padding_token_id": val("tokenizer.ggml.padding_token_id"),
        "bos_token_id": val("tokenizer.ggml.bos_token_id"),
        "add_bos_token": val("tokenizer.ggml.add_bos_token"),
        "chat_template": val("tokenizer.chat_template"),
    }


def cmd_convert(cfg, args):
    from transformers import AutoConfig, AutoTokenizer
    G = cfg["phase3"]["gguf"]
    status = args.status or cfg["phase3"]["merge"]["adapter_status"]
    res, work = dirs(cfg, status)
    summary_path = res / "merge_summary.json"
    merge = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    merged_dir = Path(args.merged_dir or merge.get("merged_dir") or work / "merged")
    if not (merged_dir / "config.json").exists():
        sys.exit(f"No merged model in {merged_dir}. Run the merge step first.")
    if merge and not merge.get("verdict", "").startswith("PASS") and not args.force:
        sys.exit(f"Merge verdict was '{merge.get('verdict')}'. Fix that first (or use --force).")
    out = work / "gguf"
    out.mkdir(parents=True, exist_ok=True)
    log = Log(res / "conversion_log.txt")
    llama_dir = Path(args.llama_cpp_dir) if args.llama_cpp_dir else Path(cfg["phase3"]["outputs"]["work_dir"]) / "llama.cpp"
    llama = ensure_llama_cpp(cfg, log, llama_dir)
    f16 = out / f"{G['file_stem']}-F16.gguf"
    q4 = out / f"{G['file_stem']}-{G['quant_type']}.gguf"

    # 1) Hugging Face folder -> 16-bit GGUF (weights + tokenizer + chat template in one file)
    t0 = time.perf_counter()
    log.run([sys.executable, llama_dir / "convert_hf_to_gguf.py", merged_dir, "--outfile", f16, "--outtype", G["outtype"]])
    t_convert = time.perf_counter() - t0
    # 2) 16-bit GGUF -> Q4_K_M
    t0 = time.perf_counter()
    log.run([llama["quantize_binary"], f16, q4, G["quant_type"]])
    t_quant = time.perf_counter() - t0

    # 3) read both files back and check them
    tok = AutoTokenizer.from_pretrained(merged_dir)
    hf_cfg = AutoConfig.from_pretrained(merged_dir)
    meta_f16 = read_gguf(f16, llama_dir / "gguf-py")
    meta_q4 = read_gguf(q4, llama_dir / "gguf-py")
    ct = meta_q4.pop("chat_template") or ""
    meta_f16.pop("chat_template", None)
    checks = {
        "magic_bytes_GGUF": meta_q4["magic_ok"] and meta_f16["magic_ok"],
        "architecture_is_qwen3": meta_q4["architecture"] == "qwen3",
        "q4_file_type_is_Q4_K_M": meta_q4["file_type_name"] == "MOSTLY_Q4_K_M",
        "same_tensor_count_f16_q4": meta_q4["tensor_count"] == meta_f16["tensor_count"],
        "block_count_matches_hf": meta_q4["block_count"] == hf_cfg.num_hidden_layers,
        "vocab_size_matches_hf_config": meta_q4["vocab_size"] == hf_cfg.vocab_size,
        "eos_is_im_end": meta_q4["eos_token_id"] == tok.convert_tokens_to_ids("<|im_end|>"),
        "padding_matches_tokenizer": meta_q4["padding_token_id"] == tok.pad_token_id,
        "chat_template_identical_to_tokenizer": ct == (tok.chat_template or ""),
        "chat_template_supports_enable_thinking": "enable_thinking" in ct,
        "has_q4_K_tensors": "Q4_K" in meta_q4["tensor_types"],
    }
    f16b, q4b = meta_f16["size_bytes"], meta_q4["size_bytes"]
    metadata = {
        "status": status, "adapter": merge.get("adapter"), "method": merge.get("method"),
        "base_model": cfg["phase3"]["base_model"], "merged_dir": str(merged_dir),
        "llama_cpp": llama, "commands": {
            "convert": f"python convert_hf_to_gguf.py {merged_dir} --outfile {f16.name} --outtype {G['outtype']}",
            "quantize": f"llama-quantize {f16.name} {q4.name} {G['quant_type']}"},
        "seconds": {"convert_f16": round(t_convert, 1), "quantize": round(t_quant, 1)},
        "f16": meta_f16, "q4_k_m": meta_q4,
        "size": {"f16_bytes": f16b, "q4_k_m_bytes": q4b, "f16_gib": round(f16b / 1024 ** 3, 3),
                 "q4_k_m_gib": round(q4b / 1024 ** 3, 3), "reduction_bytes": f16b - q4b,
                 "reduction_percent": round(100 * (1 - q4b / f16b), 2), "q4_as_fraction_of_f16": round(q4b / f16b, 4)},
        "chat_template_sha256": __import__("hashlib").sha256(ct.encode()).hexdigest(),
        "chat_template_note": "Qwen3 template embedded in the GGUF. It turns thinking off only when the caller passes "
                              "enable_thinking=false (or the deployer's template adds an empty <think></think> block).",
        "q4_k_m_sha256": p3h.file_sha256(q4),
        "checks": checks, "all_checks_passed": all(checks.values()),
    }
    p3h.write_json(res / "gguf_metadata.json", metadata)
    (res / "chat_template_from_gguf.jinja").write_text(ct, encoding="utf-8")
    log.note(json.dumps({"size": metadata["size"], "checks": checks}, indent=1))
    if args.test_prompt:
        smoke_test_gguf(cfg, log, llama_dir, q4, tok, metadata, res)
    if not metadata["all_checks_passed"]:
        sys.exit("Some GGUF checks failed; see gguf_metadata.json before uploading.")
    print(f"\nQ4_K_M GGUF: {q4} ({metadata['size']['q4_k_m_gib']} GiB, "
          f"{metadata['size']['reduction_percent']}% smaller than F16)")
    p3h.backup_to_drive(cfg, res, res.name)
    return metadata


def smoke_test_gguf(cfg, log, llama_dir, q4, tok, metadata, res):
    """Optional: one greedy answer from the GGUF on the CPU with llama.cpp, using the exact prompt
    string from the Hugging Face template (thinking off). Builds llama-completion if needed."""
    binary = llama_dir / "build" / "bin" / "llama-completion"
    if not binary.exists():
        log.run(["cmake", "--build", "build", "--config", "Release", "-j", "4", "--target", "llama-completion"],
                cwd=llama_dir, check=False)
    if not binary.exists():
        log.note("llama-completion could not be built; skipping the GGUF smoke test.")
        return
    from src.data import load_test_questions
    q = next(t for t in load_test_questions(cfg) if str(t["id"]) == "1")
    prompt = p3h.prompt_text(tok, q["question"], cfg["phase3"]["enable_thinking"])
    text = log.run([binary, "-m", q4, "-p", prompt, "-n", str(cfg["generation"]["max_new_tokens"]),
                    "--temp", "0", "-no-cnv", "--no-warmup", "-t", "4"], check=False)
    metadata["gguf_smoke_test"] = {"question_id": q["id"], "prompt_format": "Qwen3 template, thinking off",
                                   "output_tail": text[-1500:]}
    p3h.write_json(res / "gguf_metadata.json", metadata)


# ============================================================================ upload
def cmd_upload(cfg, args):
    from huggingface_hub import HfApi
    H, G = cfg["phase3"]["hub"], cfg["phase3"]["gguf"]
    status = args.status or cfg["phase3"]["merge"]["adapter_status"]
    res, work = dirs(cfg, status)
    meta = json.loads((res / "gguf_metadata.json").read_text())
    if not meta["all_checks_passed"]:
        sys.exit("gguf_metadata.json shows failed checks. Not uploading.")
    if status != "final" and not args.allow_provisional_upload:
        sys.exit("This GGUF is PROVISIONAL. The team repo should only receive the final model. "
                 "Use --repo <a test repo> --allow_provisional_upload to test the upload.")
    repo = args.repo or H["gguf_repo"]
    q4 = work / "gguf" / meta["q4_k_m"]["file"]
    if p3h.file_sha256(q4) != meta["q4_k_m_sha256"]:
        sys.exit("The GGUF on disk is not the file that was checked. Run convert again.")

    token = p3h.get_hf_token()
    api = HfApi(token=token)
    who = api.whoami()                                   # fails here if not logged in (token never printed)
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(repo).private:
        sys.exit(f"{repo} exists and is PUBLIC. Make it private on the Hub (Settings) and run upload again.")

    card = model_card(cfg, meta, res)
    (work / "gguf" / "README.md").write_text(card, encoding="utf-8")
    files = [q4, work / "gguf" / "README.md", res / "gguf_metadata.json"]
    if args.include_f16:
        files.append(work / "gguf" / meta["f16"]["file"])
    for f in files:
        print(f"Uploading {f.name} ...")
        api.upload_file(path_or_fileobj=str(f), path_in_repo=f.name, repo_id=repo,
                        commit_message=f"Phase 3 Part C: {f.name} ({status})")

    info = api.model_info(repo, files_metadata=True)
    remote = {s.rfilename: s.size for s in info.siblings}
    record = {
        "repo": repo, "url": f"https://huggingface.co/{repo}", "private": info.private, "status": status,
        "uploaded_by": who.get("name"), "commit": info.sha, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "files": {f.name: {"local_bytes": f.stat().st_size, "remote_bytes": remote.get(f.name),
                           "size_matches": remote.get(f.name) == f.stat().st_size} for f in files},
    }
    p3h.write_json(res / "upload_record.json", record)
    print(json.dumps(record, indent=1))
    if not info.private or not all(v["size_matches"] for v in record["files"].values()):
        sys.exit("Upload check failed (repo not private or file sizes differ).")
    print(f"\nDone: {record['url']} (private). Hand this link to the deployment teammate.")


def model_card(cfg, meta, res) -> str:
    merge = json.loads((res / "merge_summary.json").read_text()) if (res / "merge_summary.json").exists() else {}
    s = meta["size"]
    return f"""---
base_model: {cfg['phase3']['base_model']}
tags: [gguf, qwen3, llama.cpp, cv-assistant]
---
# CV Assistant — Qwen3-1.7B fine-tuned, {cfg['phase3']['gguf']['quant_type']} GGUF ({meta['status']})

Team 11 project for *Building LLM Systems*. Answers first-year students' CV-writing questions and
declines questions it cannot answer.

- Base model: `{cfg['phase3']['base_model']}`
- Adapter merged: `{meta.get('adapter')}` ({meta.get('method')}), merged into the fp16 base model
- Merge check: {merge.get('verdict', 'see merge_summary.json')}
- Conversion: llama.cpp `{meta['llama_cpp']['commit'][:10]}`: `convert_hf_to_gguf.py --outtype f16`, then `llama-quantize {cfg['phase3']['gguf']['quant_type']}`
- File size: {s['q4_k_m_gib']} GiB ({s['reduction_percent']}% smaller than the {s['f16_gib']} GiB F16 GGUF)
- Chat template: the native Qwen3 template is embedded. The model was fine-tuned with **thinking off**:
  each assistant turn starts with an empty `<think>\\n\\n</think>\\n\\n` block. Use a prompt format that
  produces it (Qwen3 template with `enable_thinking=false`), stop on `<|im_end|>`, temperature 0.

Limitations: a student project. Check its advice; it is not professional career guidance.
"""


# ============================================================================ main
def main():
    parser = base_arg_parser(__doc__)
    parser.add_argument("step", choices=["merge", "convert", "upload", "all"])
    parser.add_argument("--adapter", help="Hub repo id or folder of the selected Part A adapter")
    parser.add_argument("--method", choices=["lora", "qlora"])
    parser.add_argument("--status", choices=["provisional", "final"])
    parser.add_argument("--merged_dir")
    parser.add_argument("--llama_cpp_dir")
    parser.add_argument("--skip_4bit", action="store_true", help="skip the 4-bit base comparison")
    parser.add_argument("--test_prompt", action="store_true", help="also answer one question with the GGUF (CPU)")
    parser.add_argument("--force", action="store_true", help="convert even if the merge check did not pass")
    parser.add_argument("--repo", help="override phase3.hub.gguf_repo")
    parser.add_argument("--include_f16", action="store_true", help="also upload the large F16 GGUF")
    parser.add_argument("--allow_provisional_upload", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    if args.step in ("merge", "all"):
        cmd_merge(cfg, args)
        gc.collect()
    if args.step in ("convert", "all"):
        cmd_convert(cfg, args)
    if args.step in ("upload", "all"):
        cmd_upload(cfg, args)


if __name__ == "__main__":
    main()
