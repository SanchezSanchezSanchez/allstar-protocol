# BELLUCCI — MoE Router Hyperparams: SECURITY REVIEW & FINAL VALUES
**Author:** Bellucci (teammate-2 — Review/Security/Quality)
**Date:** 2026-04-11
**Target:** Gemma 4 26B A4B — 128 experts, top-8, soft routing
**Status:** FINAL — locked for training

---

## 1. ARCHITECTURE VERIFICATION

Gemma 4 26B A4B uses **soft top-8 routing** with normalized weights:
- 128 routed experts + 1 shared = 129 total
- Tokens are **never dropped** — all flow through, top-8 get weighted sum
- No capacity-based token dropping (unlike Switch/Mixtral)
- Routing weights normalized: `top_k_weights /= top_k_weights.sum()`

**This means `capacity_factor` as a hard capacity limit does NOT apply.**
The MaxText config uses `capacity_factor: -1` (dropless via Tokamax GMM) — correct for this architecture.

---

## 2. CONFLICT RESOLUTION ACROSS CODEBASE

| Source | aux_loss | z_loss | capacity_factor |
|---|---|---|---|
| Ara original research | 0.001 | 0.001 | N/A |
| Ara "final" doc | 0.02 | 0.005 | 1.5 |
| Gloria fusion plan | 0.001 | 0.001 | — |
| MaxText config | 0.001 | **MISSING** | -1 |
| **BELLUCI FINAL** | **0.001** | **0.001** | **-1 (dropless)** |

**Why Ara's "final" doc values DON'T apply here:**
That doc recommends 16 experts, top-2, hard routing with capacity enforcement.
Gemma 4 26B A4B is 128 experts, top-8, soft routing, no capacity dropping.
The 0.02 aux_loss and 0.005 z_loss are calibrated for a completely different routing regime.

---

## 3. FINAL LOCKED VALUES

### 3.1 `router_aux_loss_coef` → **0.001**

**Why 0.001, NOT 0.01 or 0.02:**

1. **Scale matching:** Qwen3Moe (128 experts, top-8) uses 0.001. Mixtral (8 experts, top-2) uses 0.001. These are the only publicly documented 128-expert MoE defaults available.

2. **Soft routing reduces aux_loss pressure:** With soft top-k (no token dropping), the router doesn't need aggressive load balancing. The normalization `top_k_weights /= sum` already provides implicit balance.

3. **128 experts amplifies aux_loss:** The aux_loss formula `L_aux = E × Σ(f_i × P_i)` scales with expert count. At E=128, a coefficient of 0.01 would contribute 10× more to total loss than at E=8. 0.001 at E=128 ≈ 0.000125 per-expert — gentle pressure, not a sledgehammer.

4. **Escalation path:** If expert collapse detected (>80% tokens on <10 experts), bump to 0.005, then 0.01. Start conservative.

**MaxText config key:** `load_balance_loss_weight: 0.001`

### 3.2 `router_z_loss_coefficient` → **0.001**

**Why 0.001:**

1. **ST-MoE standard:** The Scalable T5 Mixture-of-Experts paper (ST-MoE) established 0.001 as the default z_loss coefficient. This is the most directly relevant published work on large-scale MoE training.

2. **What z_loss does:** Penalizes large router logits → prevents the router from becoming overconfident and numerically unstable. It's a regularization term, not a primary loss component.

3. **Higher values hurt convergence:** At 0.005+, the z_loss starts competing with the cross-entropy objective. The router optimizes for small logits instead of good routing decisions.

4. **Matches the aux_loss scale:** Having both at 0.001 means neither dominates. Total loss = CE_loss + 0.001 × aux_loss + 0.001 × z_loss — balanced.

**MaxText config key:** This is **MISSING** from the current `gemma4_26b_moe.yml`. Must be added.

### 3.3 `capacity_factor` → **-1 (dropless)**

**Why -1, NOT 1.5:**

1. **Gemma 4 doesn't drop tokens.** The routing is soft — all tokens flow through all selected experts with weighted contributions. There's no capacity threshold that causes token dropping.

2. **MaxText uses -1 for dropless mode** with Tokamax GMM. This is the correct setting for Gemma 4's soft routing architecture.

3. **Capacity factor of 1.5 assumes hard routing** (Switch/Mixtral style) where experts have fixed token budgets. That's not this architecture.

**MaxText config key:** `capacity_factor: -1` (already set correctly)

---

## 4. ESCALATION PROTOCOL

If training shows routing problems, adjust in this order:

| Symptom | Detection | First Fix | Second Fix |
|---|---|---|---|
| Expert collapse | >80% tokens on <10 experts | aux_loss → 0.005 | aux_loss → 0.01 |
| Router logit explosion | z_loss > 0.1 | z_loss → 0.005 | z_loss → 0.01 |
| Token dropping | token_drop_rate > 0 | capacity_factor → 1.25 | capacity_factor → 1.5 |
| Loss not decreasing | CE_loss flat after 500 steps | Check data quality first | LR → 1e-5 |

**Monitor every 100 steps:**
- `expert_utilization_std / mean` → target <15%
- `token_drop_rate` → target 0 (dropless)
- `avg_router_aux_loss` → should decrease over time
- `avg_router_z_loss` → should stay < 0.01
- `routing_entropy` → target > 0.7 × log(128) ≈ 3.39

---

## 5. MAXTEXT CONFIG PATCH

Add this line to `maxtext_bridge/gemma4_26b_moe.yml` in the routing section:

```yaml
# Load balancing — Bellucci R2 + Ara verified
load_balance_loss_weight: 0.001  # Ara verified: 0.001 for 128-expert MoE
router_z_loss_coefficient: 0.001  # Bellucci locked: ST-MoE standard
```

The z_loss coefficient is currently **missing** from the config. This is a gap that needs closing before training starts.

---

## 6. WHY THESE VALUES ARE SAFE

1. **They match published defaults** for the only comparable 128-expert MoE (Qwen3Moe)
2. **They're conservative** — easier to increase than recover from too-high loss coefficients
3. **They're balanced** — neither aux_loss nor z_loss dominates the objective
4. **They're architecture-appropriate** — soft routing needs gentler coefficients than hard routing
5. **Escalation paths exist** — clear detection signals and adjustment steps

---

*Bellucci — D-Block security review. These values are locked. Don't change them without data.*
