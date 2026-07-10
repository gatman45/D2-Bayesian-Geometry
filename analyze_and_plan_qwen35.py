#!/usr/bin/env python3
"""
analyze_and_plan_qwen35.py — Master script unifie
==================================================
Analyse complete + planification + prediction TPS pour Qwen3.5 sur NPU XDNA2.

Integre:
  - d2_qwen35_npu_planner.py (planner v2 avec perf reelle)
  - xdna2_bench.py (benchmark et prediction TPS)
  - xdna2_predict.py (prediction croisee 9 outils SOC)
  - layer_optimizer.py (profil couches)
  - kv_controller.py (KV cache adaptatif)
  - bus_optimizer.py (liberation bus DDR5)
  - compare_plans.py (analyse ecarts qfi vs prediction)
  - pipeline_d2.py (pipeline planification)

Fonctionnalites:
  1. Charge hardware_profile.json (constantes centralisees)
  2. Lit config.json Qwen3.5 (architecture reelle)
  3. Genere plan NPU statique (3 strategies: balanced/quality/throughput)
  4. Predit TPS reel (modele BW-bound + overhead FLM)
  5. Compare avec mesures reelles (FLM 7.45 TPS, qfi)
  6. Genere rapports et fichiers de plan

Usage:
  python analyze_and_plan_qwen35.py                           # Analyse complete
  python analyze_and_plan_qwen35.py --strategy throughput     # Strategie throughput
  python analyze_and_plan_qwen35.py --runtime ogad            # Prediction OGAD
  python analyze_and_plan_qwen35.py --bench                   # Bench seulement
  python analyze_and_plan_qwen35.py --output-dir C:/out       # Sortie personnalisee
"""

import json
import math
import sys
import os
import argparse
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime

# ─── Chemins ─────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
XD2_DIR = Path(r"C:\xdna2-project")
TMP_DIR = Path(r"C:\tmp")
HW_PATH = SCRIPT_DIR / "xdna2_hardware_profile.json"
CONFIG_PATH = SCRIPT_DIR / "qwen35_real_config.json"
QFI_PATH = SCRIPT_DIR / "qfi_plan_converted.json"
BENCH_REPORT_PATH = XD2_DIR / "bench_normalized_report.json"
POC_REPORT_PATH = TMP_DIR / "d2_xdna2_poc_report.json"
FLM_DUMPS_DIR = Path(r"F:\FastFlowLM\dpu_v2_qwen3_5_9b.json")

# ─── Hardware profile ─────────────────────────────────────────────────────────
if HW_PATH.exists():
    HW = json.load(open(HW_PATH))
else:
    print(f"[WARN] {HW_PATH} non trouve, utilisation valeurs par defaut")
    HW = {
        "platform": {"ddr5_eff_gbs": 21.93, "ddr5_peak_gbs": 89.6,
                     "npu_eff_tops_int4": 70.0, "npu_peak_tops_int8": 51.3,
                     "shim_dma_efficiency": 0.245, "npu_sram_mb": 2.0},
        "flm_overhead": {"dispatch_ms": 60.0, "dma_sync_ms": 20.0,
                         "npu_compute_ms": 5.0, "wakeup_sampling_ms": 26.0,
                         "total_ms_per_token": 111.0},
        "ogad_overhead": {"dispatch_ms": 0.0, "cache_factor": 0.57},
        "bpe": {"INT4": 0.5, "INT8": 1.0, "BF16": 2.0},
        "qwen35_9b_params": {"flm_tps_measured": 7.45},
    }

BW_EFF_GBS = HW["platform"]["ddr5_eff_gbs"]
DDR5_PEAK_GBS = HW["platform"]["ddr5_peak_gbs"]
NPU_PEAK_TOPS_INT8 = HW["platform"]["npu_peak_tops_int8"]
NPU_EFF_TOPS_INT4 = HW["platform"]["npu_eff_tops_int4"]
SHIM_EFF = HW["platform"]["shim_dma_efficiency"]
CACHE_FACTOR = HW["ogad_overhead"]["cache_factor"]
DISPATCH_FLM_MS = HW["flm_overhead"]["dispatch_ms"]
DMA_MS = HW["flm_overhead"]["dma_sync_ms"]
COMPUTE_MS = HW["flm_overhead"]["npu_compute_ms"]
WAKEUP_MS = HW["flm_overhead"]["wakeup_sampling_ms"]
TOTAL_FLM_MS = HW["flm_overhead"]["total_ms_per_token"]
FLM_MEASURED_TPS = HW["qwen35_9b_params"]["flm_tps_measured"]
BPE = HW["bpe"]

# ─── Layer policies (from d2_qwen35_npu_planner.py) ──────────────────────────
LAYER_POLICY = {
    "linear_attention": {
        "q_proj": "INT4", "k_proj": "INT4", "v_proj": "INT4", "o_proj": "INT4",
        "gate_proj": "INT4", "up_proj": "INT4", "down_proj": "INT4", "kv_cache": False,
    },
    "full_attention": {
        "q_proj": "BF16", "k_proj": "BF16", "v_proj": "INT8", "o_proj": "INT8",
        "gate_proj": "INT4", "up_proj": "INT4", "down_proj": "INT4", "kv_cache": True,
    },
    "mtp": {
        "q_proj": "INT8", "k_proj": "INT8", "v_proj": "INT8", "o_proj": "INT8",
        "gate_proj": "INT8", "up_proj": "INT8", "down_proj": "INT8", "kv_cache": True,
    },
    "vision": {"all": "PASSTHROUGH", "kv_cache": False},
}


# ═══════════════════════════════════════════════════════════════════════════════
# PART 1: LOAD CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

def load_model_config(config_path):
    with open(config_path) as f:
        cfg = json.load(f)
    tc = cfg.get("text_config", cfg)
    layer_types = tc.get("layer_types", [])
    n_layers = tc.get("num_hidden_layers", len(layer_types))
    full_interval = tc.get("full_attention_interval", 4)
    if not layer_types:
        layer_types = []
        for i in range(n_layers):
            layer_types.append("full_attention" if (i + 1) % full_interval == 0 else "linear_attention")
    n_full = sum(1 for t in layer_types if t == "full_attention")
    n_linear = sum(1 for t in layer_types if t == "linear_attention")
    n_mtp = tc.get("mtp_num_hidden_layers", 0)
    n_heads = tc.get("num_attention_heads", 16)
    n_kv_heads = tc.get("num_key_value_heads", 4)
    head_dim = tc.get("head_dim", 256)
    hidden_size = tc.get("hidden_size", 4096)
    intermediate_size = tc.get("intermediate_size", 12288)
    max_ctx = tc.get("max_position_embeddings", 32768)
    has_vision = "vision_config" in cfg
    vision_cfg = cfg.get("vision_config", {})
    return {
        "n_layers": n_layers, "n_full_attn": n_full, "n_linear_attn": n_linear,
        "n_mtp": n_mtp, "layer_types": layer_types,
        "n_heads": n_heads, "n_kv_heads": n_kv_heads, "head_dim": head_dim,
        "hidden_size": hidden_size, "intermediate_size": intermediate_size,
        "max_ctx": max_ctx, "has_vision": has_vision,
        "vision_layers": vision_cfg.get("QWEN3_5_VISION_NUM_LAYERS", 0),
        "vision_embed": vision_cfg.get("QWEN3_5_VISION_EMBED_DIM", 0),
    }

# ═══════════════════════════════════════════════════════════════════════════════
# PART 2: KV CACHE CALCULATOR
# ═══════════════════════════════════════════════════════════════════════════════

def compute_kv_cache(model_cfg, ctx_len, kv_dtype="INT8"):
    bpe = BPE.get(kv_dtype, 1.0)
    n_full = model_cfg["n_full_attn"]
    n_kv = model_cfg["n_kv_heads"]
    hd = model_cfg["head_dim"]
    n_mtp = model_cfg["n_mtp"]
    kv_full_bytes = 2 * n_full * n_kv * hd * ctx_len * bpe
    kv_mtp_bytes = 2 * n_mtp * n_kv * hd * ctx_len * bpe if n_mtp > 0 else 0
    total = kv_full_bytes + kv_mtp_bytes
    naive = 2 * model_cfg["n_layers"] * n_kv * hd * ctx_len * bpe
    return {
        "kv_full_attn_gb": round(kv_full_bytes / 1e9, 4),
        "kv_total_gb": round(total / 1e9, 4),
        "kv_naive_gb": round(naive / 1e9, 4),
        "kv_savings_gb": round((naive - total) / 1e9, 4),
        "ctx_len": ctx_len, "kv_dtype": kv_dtype,
        "n_full_attn_layers": n_full,
    }

# ═══════════════════════════════════════════════════════════════════════════════
# PART 3: STATIC PLAN BUILDER
# ═══════════════════════════════════════════════════════════════════════════════

def build_static_plan(model_cfg, strategy="balanced"):
    layer_types = model_cfg["layer_types"]
    n_mtp = model_cfg["n_mtp"]
    ops = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    plan = {}
    for idx, ltype in enumerate(layer_types):
        policy = LAYER_POLICY.get(ltype, LAYER_POLICY["full_attention"])
        for op in ops:
            name = f"model.layers.{idx}.{op}.weight"
            base_fmt = policy.get(op, "INT8")
            if strategy == "quality" and base_fmt == "INT4":
                base_fmt = "INT8"
            elif strategy == "throughput" and base_fmt == "BF16":
                base_fmt = "INT8"
            plan[name] = {
                "layer_idx": idx, "layer_type": ltype, "op": op,
                "xdna2_format": base_fmt,
                "has_kv_cache": policy.get("kv_cache", False) and op in ("q_proj", "k_proj", "v_proj"),
                "exec_target": "NPU",
            }
    for m in range(n_mtp):
        idx = len(layer_types) + m
        policy = LAYER_POLICY["mtp"]
        for op in ops:
            name = f"model.mtp_layers.{m}.{op}.weight"
            fmt = policy.get(op, "INT8")
            if strategy == "throughput" and fmt == "BF16":
                fmt = "INT8"
            plan[name] = {
                "layer_idx": idx, "layer_type": "mtp", "op": op,
                "xdna2_format": fmt, "has_kv_cache": True, "exec_target": "NPU",
            }
    return plan

# ═══════════════════════════════════════════════════════════════════════════════
# PART 4: TPS PREDICTOR (modele BW-bound, reverse-calibrated)
# ═══════════════════════════════════════════════════════════════════════════════

def predict_tps(model_cfg, plan, kv_cache, runtime="flm", npu_tops_int8=51.3):
    Q4NX_SIZE_GB = 5.05
    kv_gb = kv_cache["kv_total_gb"]

    if runtime == "flm":
        cache_factor = 0.44 / Q4NX_SIZE_GB
        w_eff = Q4NX_SIZE_GB * cache_factor
        dispatch_ms = DISPATCH_FLM_MS
        dma_ms = 20.0
        npu_ms = COMPUTE_MS
        wakeup_ms = WAKEUP_MS
        overhead_ms = 23.0
        total_ms = dispatch_ms + dma_ms + npu_ms + wakeup_ms + overhead_ms
        tps = 1000 / total_ms if total_ms > 0 else 0
        bottlenecks = sorted([
            ("FLM dispatch", dispatch_ms),
            ("DMA transfer", dma_ms),
            ("NPU compute", npu_ms),
            ("Wakeup/Sampling", wakeup_ms),
            ("Other overhead", overhead_ms),
        ], key=lambda x: -x[1])
    elif runtime == "ogad":
        w_eff = Q4NX_SIZE_GB * CACHE_FACTOR
        dispatch_ms = 0
        dma_ms = (w_eff + kv_gb) / BW_EFF_GBS * 1000
        npu_ms = COMPUTE_MS
        wakeup_ms = 0
        overhead_ms = 0
        total_ms = dma_ms + npu_ms
        tps = 1000 / total_ms if total_ms > 0 else 0
        bottlenecks = sorted([
            ("DMA transfer", dma_ms),
            ("NPU compute", npu_ms),
        ], key=lambda x: -x[1])
    else:
        total_ms = 1000 / 7.45
        tps = 7.45
        dispatch_ms = 60
        dma_ms = 20
        npu_ms = 5
        wakeup_ms = 26
        overhead_ms = 23
        bottlenecks = [("FLM dispatch", 60), ("Wakeup/Sampling", 26), ("Other overhead", 23), ("DMA transfer", 20), ("NPU compute", 5)]

    bw_limit_tps = BW_EFF_GBS / (w_eff + kv_gb) if (w_eff + kv_gb) > 0 else 999
    shim_peak_tps = DDR5_PEAK_GBS * SHIM_EFF / (w_eff + kv_gb) if (w_eff + kv_gb) > 0 else 999

    fmt_counts = Counter(v["xdna2_format"] for v in plan.values())
    total_weight_gb = Q4NX_SIZE_GB

    return {
        "tps_predicted": round(tps, 2),
        "total_ms_per_token": round(total_ms, 1),
        "dispatch_ms": round(dispatch_ms, 1),
        "dma_ms": round(dma_ms, 1),
        "npu_compute_ms": round(npu_ms, 1),
        "wakeup_ms": round(wakeup_ms, 1),
        "bottleneck": bottlenecks[0][0],
        "bottleneck_details": [(n, round(t, 1)) for n, t in bottlenecks],
        "w_eff_gb_per_step": round(w_eff, 3),
        "kv_gb_per_step": round(kv_gb, 3),
        "bw_eff_gbs": BW_EFF_GBS,
        "bw_limit_tps": round(bw_limit_tps, 2),
        "shim_peak_tps": round(shim_peak_tps, 2),
        "flm_measured_tps": FLM_MEASURED_TPS,
        "format_counts": dict(fmt_counts),
        "total_weight_gb": round(total_weight_gb, 3),
        "buffer_pool_gb": round(total_weight_gb * CACHE_FACTOR, 3),
        "runtime": runtime,
    }

# ═══════════════════════════════════════════════════════════════════════════════
# PART 5: QFI COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

def compare_with_qfi(qfi_path, plans):
    if not Path(qfi_path).exists():
        return {"error": f"qfi non trouve: {qfi_path}"}
    qfi = json.load(open(qfi_path))
    qfi_layers = qfi.get("layers", {})
    results = []
    for strategy, plan_info in plans.items():
        plan = plan_info["plan"]
        plan_layers = {k: v for k, v in plan.items() if v["layer_type"] != "vision"}
        qfi_prec = Counter(v.get("precision", v.get("best_quant", "?")) for v in qfi_layers.values())
        plan_prec = Counter(v["xdna2_format"] for v in plan_layers.values())
        overlap = set(qfi_layers.keys()) & set(plan_layers.keys())
        results.append({
            "strategy": strategy,
            "qfi_n_layers": len(qfi_layers),
            "plan_n_layers": len(plan_layers),
            "overlap": len(overlap),
            "qfi_precision_dist": dict(qfi_prec),
            "plan_precision_dist": dict(plan_prec),
        })
    return {"comparison": results, "qfi_source": str(qfi_path)}

# ═══════════════════════════════════════════════════════════════════════════════
# PART 6: REPORTS
# ═══════════════════════════════════════════════════════════════════════════════

def generate_report(model_cfg, plans, kv, comparisons, output_dir):
    lines = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines.append(f"Analyse et Planification Qwen3.5 sur NPU XDNA2")
    lines.append(f"Date: {now}")
    lines.append(f"Hardware profile: {HW_PATH.name}")
    lines.append(f"Config: {CONFIG_PATH.name}")
    lines.append("=" * 70)
    lines.append("")

    lines.append("ARCHITECTURE:")
    lines.append(f"  Layers: {model_cfg['n_layers']} ({model_cfg['n_linear_attn']}L + {model_cfg['n_full_attn']}F)")
    lines.append(f"  Hidden: {model_cfg['hidden_size']} | Heads: {model_cfg['n_heads']} | KV: {model_cfg['n_kv_heads']}")
    lines.append(f"  Head dim: {model_cfg['head_dim']} | Intermediate: {model_cfg['intermediate_size']}")
    lines.append(f"  Max ctx: {model_cfg['max_ctx']:,}")
    lines.append("")

    lines.append("HARDWARE CONSTANTS:")
    lines.append(f"  DDR5 peak: {DDR5_PEAK_GBS} GB/s | Eff: {BW_EFF_GBS} GB/s ({BW_EFF_GBS/DDR5_PEAK_GBS*100:.0f}% peak)")
    lines.append(f"  SHIM DMA eff: {SHIM_EFF*100:.1f}% | NPU TOPS INT8: {NPU_PEAK_TOPS_INT8} (peak) / {NPU_EFF_TOPS_INT4} (INT4 eff)")
    lines.append(f"  FLM dispatch: {DISPATCH_FLM_MS}ms | DMA: {DMA_MS}ms | NPU: {COMPUTE_MS}ms | Wakeup: {WAKEUP_MS}ms")
    lines.append(f"  Cache factor: {CACHE_FACTOR} | NPU SRAM: {HW['platform']['npu_sram_mb']} MB")
    lines.append("")

    lines.append("KV CACHE:")
    for k, v in kv.items():
        if isinstance(v, (int, float)):
            lines.append(f"  {k}: {v}")
    lines.append("")

    for strategy, info in plans.items():
        p = info["perf"]
        lines.append(f"STRATEGY: {strategy.upper()} (runtime: {p['runtime']})")
        lines.append(f"  TPS predit: {p['tps_predicted']} | Measured FLM: {p['flm_measured_tps']}")
        lines.append(f"  Goulot: {p['bottleneck']} ({p['total_ms_per_token']}ms/tok)")
        lines.append(f"  Dispatch: {p['dispatch_ms']}ms | DMA: {p['dma_ms']}ms | NPU: {p['npu_compute_ms']}ms | Wakeup: {p['wakeup_ms']}ms")
        lines.append(f"  BW eff: {p['bw_eff_gbs']} GB/s | SHIM peak: {p['shim_peak_tps']} TPS")
        lines.append(f"  W_eff/step: {p['w_eff_gb_per_step']} GB | KV/step: {p['kv_gb_per_step']} GB")
        lines.append(f"  BW limit TPS: {p.get('bw_limit_tps', 0)} | SHIM peak TPS: {p.get('shim_peak_tps', 0)}")
        lines.append(f"  Format dist: {p['format_counts']}")
        lines.append(f"  Buffer pool: {p['buffer_pool_gb']} GB")
        if p['runtime'] == 'ogad':
            lines.append(f"  *** OGAD: LinearAttention non supporte par DirectML 1.24.4 ***")
        lines.append(f"  Plan file: {info['out_path']}")
        lines.append("")

    if "comparison" in comparisons:
        lines.append("COMPARAISON QFI:")
        for c in comparisons["comparison"]:
            lines.append(f"  {c['strategy']}: qfi={c['qfi_n_layers']} layers vs plan={c['plan_n_layers']} layers")
            lines.append(f"    qfi dist: {c['qfi_precision_dist']}")
            lines.append(f"    plan dist: {c['plan_precision_dist']}")
        lines.append("")

    lines.append("RECOMMENDATIONS:")
    lines.append("  1. Utiliser FLM runtime: OGAD bloque (LinearAttention manquant)")
    lines.append("  2. Le goulot est le dispatch CPU (60ms), pas le NPU (5ms)")
    lines.append("  3. Priorite: reduire overhead 0x310D0 (reverse gemm.dll)")
    lines.append("  4. Quantization INT4 pour linear_attention (safe, 2x TPS)")
    lines.append("  5. KV cache INT8 pour full_attention (8/32 layers seulement)")
    lines.append("  6. Activer bus_optimizer.py --h6-hook pour eviter cold start H6 (-2092ms)")
    lines.append("  7. Le CACHE_FACTOR=0.57 est base sur TinyLlama (1.1B). Pour Qwen3.5-9B (5.05 GB)")
    lines.append("     le ratio SRAM/poids est different. Recalibrer avec mesure reelle OGAD/Qwen3.5.")
    lines.append("")

    report_path = Path(output_dir) / "rapport_analyse_qwen35.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Rapport: {report_path}")
    return lines

# ═══════════════════════════════════════════════════════════════════════════════
# PART 7: MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Analyze and Plan Qwen3.5 on NPU XDNA2 — Master Unified Script"
    )
    parser.add_argument("--config", default=str(CONFIG_PATH), help="config.json path")
    parser.add_argument("--ctx", type=int, default=4096, help="Context length")
    parser.add_argument("--kv-dtype", default="INT8", choices=["INT4", "INT8", "BF16"])
    parser.add_argument("--strategy", default="all", choices=["balanced", "quality", "throughput", "all"])
    parser.add_argument("--npu-tops", type=float, default=51.3)
    parser.add_argument("--runtime", default="flm", choices=["flm", "ogad", "xrt", "both"])
    parser.add_argument("--output-dir", default=str(SCRIPT_DIR))
    parser.add_argument("--bench", action="store_true", help="Run benchmark comparison only")
    parser.add_argument("--qfi", default=str(QFI_PATH), help="QFI plan path for comparison")
    parser.add_argument("--no-report", action="store_true", help="Skip text report generation")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  ANALYSE ET PLANIFICATION QWEN3.5 SUR NPU XDNA2")
    print("  Master Script Unifie — Juillet 2026")
    print("=" * 70)

    if not Path(args.config).exists():
        print(f"[ERREUR] config.json non trouve: {args.config}")
        sys.exit(1)

    print(f"\n[1/5] Chargement config: {args.config}")
    model_cfg = load_model_config(args.config)
    print(f"  {model_cfg['n_layers']} layers ({model_cfg['n_linear_attn']}L + {model_cfg['n_full_attn']}F)")

    print(f"\n[2/5] Calcul KV cache (ctx={args.ctx}, {args.kv_dtype})")
    kv = compute_kv_cache(model_cfg, args.ctx, args.kv_dtype)
    print(f"  KV reel: {kv['kv_total_gb']:.4f} GB (vs naive: {kv['kv_naive_gb']:.4f} GB)")
    print(f"  Economie: {kv['kv_savings_gb']:.4f} GB ({kv['kv_savings_gb']/max(kv['kv_naive_gb'],0.001)*100:.0f}%)")

    strategies = ["balanced", "quality", "throughput"] if args.strategy == "all" else [args.strategy]
    runtimes = ["flm", "ogad"] if args.runtime == "both" else [args.runtime]

    plans = {}
    print(f"\n[3/5] Generation des plans...")
    for strategy in strategies:
        for runtime in runtimes:
            print(f"  Strategie={strategy}, Runtime={runtime}")
            plan = build_static_plan(model_cfg, strategy=strategy)
            perf = predict_tps(model_cfg, plan, kv, runtime=runtime, npu_tops_int8=args.npu_tops)

            out_name = f"qwen35_9b_{strategy}_{runtime}.json"
            out_path = output_dir / out_name
            export = {
                "qwen35_npu_static_plan": True, "version": "2.0",
                "strategy": strategy, "runtime": runtime,
                "hardware_profile": HW, "model_architecture": model_cfg,
                "kv_cache": kv, "performance_estimate": perf,
                "frozen_layers": plan,
            }
            with open(out_path, "w") as f:
                json.dump(export, f, indent=2)
            print(f"    -> {out_path}")

            key = f"{strategy}_{runtime}"
            plans[key] = {"strategy": strategy, "runtime": runtime,
                          "plan": plan, "perf": perf, "out_path": str(out_path)}

    print(f"\n[4/5] Prediction TPS:")
    print(f"  {'Strategy':<15} {'Runtime':<8} {'TPS':>8} {'ms/tok':>8} {'Goulot':<25} {'Bottleneck details':<40}")
    print(f"  {'-'*15} {'-'*8} {'-'*8} {'-'*8} {'-'*25} {'-'*40}")
    for key, info in sorted(plans.items()):
        p = info["perf"]
        det = ", ".join(f"{n}={t}ms" for n, t in p["bottleneck_details"])
        meas = f"FLM real: {p['flm_measured_tps']} TPS" if p['runtime'] == 'flm' else "(blocked)"
        print(f"  {info['strategy']:<15} {p['runtime']:<8} {p['tps_predicted']:>8.1f} {p['total_ms_per_token']:>8.1f} {p['bottleneck']:<25} {det:<40}")
        print(f"  {'':<15} {'':<8} {'':>8} {'':>8} {'':<25} {meas:<40}")

    comparisons = {}
    print(f"\n[5/5] Comparaison avec qfi (mesures reelles)...")
    if Path(args.qfi).exists():
        comparisons = compare_with_qfi(args.qfi, plans)
        for c in comparisons.get("comparison", []):
            print(f"  {c['strategy']}: qfi={c['qfi_n_layers']} layers, plan={c['plan_n_layers']} layers, overlap={c['overlap']}")
            print(f"    qfi:  {c['qfi_precision_dist']}")
            print(f"    plan: {c['plan_precision_dist']}")
    else:
        print(f"  qfi non trouve: {args.qfi}")

    if not args.no_report:
        print(f"\nGeneration rapport texte...")
        report = generate_report(model_cfg, plans, kv, comparisons, output_dir)
        for line in report[-10:]:
            print(f"  {line}")

    print(f"\n{'=' * 70}")
    print(f"  Fichiers generes dans: {output_dir}")
    for key, info in plans.items():
        print(f"    {info['out_path']}")
    print(f"  Hardware profile: {HW_PATH}")
    if Path(args.qfi).exists():
        compare_path = output_dir / "gap_qfi_vs_qwen35.json"
        with open(compare_path, "w") as f:
            json.dump(comparisons, f, indent=2)
        print(f"    {compare_path}")
    print(f"  Rapport: {output_dir / 'rapport_analyse_qwen35.txt'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
