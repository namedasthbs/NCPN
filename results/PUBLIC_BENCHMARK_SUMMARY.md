# NCPN v2.5 Public-Benchmark Transfer, 5-Shape Policy-Shift & Hard TCO Summary

- **Teacher**: `gemini-4-neon` (blinded to gold labels; zero-gold live DB / schema verifier)
- **Student**: `Qwen/Qwen2.5-0.5B-Instruct` (0.5B LoRA, `r=8`, bounded `M_LTM` = 21544 bytes, replay = 10175 bytes)

## 1. Public-Benchmark Transfer (Official Sierra τ-bench SHA-256 DB Hash)

| Domain | N | Prior Qwen-7B Teacher | NCPN v2.5 + Gemini 4 Neon | 95% Wilson CI | Live Exec OK |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sierra τ-bench Retail (Messy Human) | 61 | 14.29% (N=28) | **91.80%** | [82.2%, 96.5%] | 98.4% |
| Sierra τ-bench Airline (Messy Human) | 15 | — | **66.67%** | [41.7%, 84.8%] | 100.0% |
| **Combined Public Transfer** | **76** | — | **86.84%** | [77.5%, 92.7%] | — |

## 2. 5-Shape Multi-Domain Policy-Shift Coverage (N = 100 Eval)

| Policy-Shift Shape | Tools | Uncompiled Base 0.5B | Day-0 (Atomic Invalidation) | Post-Sleep NCPN v2.5 | Fast 0.5B Rate |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `threshold_decrease` | `issue_refund` | 0.0% | 100.0% | **100.0%** | 60.0% |
| `threshold_increase` | `scale_service` | 0.0% | 100.0% | **100.0%** | 100.0% |
| `rule_reversal` | `freeze_card` | 0.0% | 100.0% | **100.0%** | 100.0% |
| `schema_change` | `flag_coldchain_breach` | 0.0% | 100.0% | **100.0%** | 100.0% |
| `multi_tool_atomic` | `scale_service, file_sar_alert` | 0.0% | 100.0% | **100.0%** | 90.0% |
| **Aggregate (N=100)** | 5 shapes | 0.0% | 100.0% | **100.0%** | **90.0%** |

- Paired McNemar (Post-Sleep NCPN v2.5 vs Stale): `p = 0.0` (`b=100`, `c=0`)

## 3. Hard Token, Latency & Dollar TCO Accounting (Post-Sleep Serving)

- **NCPN v2.5** Mean Latency: `131.4 ms` (p50 `62.3 ms`, p95 `747.0 ms`) vs **Teacher-Always** `680.0 ms`
- **Teacher Tokens / Req**: NCPN `9.7` vs Teacher-Always `96.2`

| Pricing Tier | Teacher-Always ($/1k req) | NCPN v2.5 ($/1k req) | Serving Cost Reduction | Compile Cost ($) | Break-Even N* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Flash ($0.30 / $2.50 per 1M) | $0.0880 | **$0.0160** | **81.8%** | $0.0139 | **194** |
| Pro/Neon ($1.25 / $10.00 per 1M) | $0.3555 | **$0.0431** | **87.9%** | $0.0352 | **113** |
| Frontier ($2.50 / $15.00 per 1M) | $0.5765 | **$0.0654** | **88.7%** | $0.0529 | **104** |
