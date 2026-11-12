"""Headroom of per-question budget selection among Gemma's native budgets (no GPU, no model).

Uses stored per-item predictions for stock-140/280/560 and the measured TTFT of each budget.
Reports, per dataset:
  - fixed budgets (the frontier a router must beat) and the random-mixture line between them;
  - an oracle ROUTER (picks the cheapest budget that answers correctly, pays for that one only);
  - an oracle CASCADE (tries 140, then 280, then 560, and pays for every budget it tried);
  - how often a lower budget is right when the highest is wrong (non-monotonicity).
Right = ANLS >= 0.5. Oracles are upper bounds: they also exploit chance disagreements.

Usage: python scripts/16_oracle_budget_router.py
"""
import json, os

RES = os.path.join(os.path.dirname(__file__), "..", "outputs", "results", "smoke_armA")
T = {"stock-140": 105.4, "stock-280": 124.9, "stock-560": 227.5}  # TTFT ms, A40, outputs/results/latency
B = list(T)
R = {}
for line in open(os.path.join(RES, "preds.jsonl")):
    r = json.loads(line)
    R[(r["setting"], r["ds"], r["qid"])] = r["anls"]

for ds in ["InfographicVQA", "DocVQA"]:
    qs = sorted({q for (s, d, q) in R if d == ds and s == "stock-140"})
    n = len(qs)
    a = lambda s, q: R[(s, ds, q)]
    ok = lambda s, q: a(s, q) >= 0.5
    print(f"\n## {ds} (n={n})")
    for s in B:
        print(f"   fixed {s}: ANLS {sum(a(s, q) for q in qs) / n:.3f} at {T[s]:.0f} ms")
    acc = cost_r = cost_c = 0.0
    pick = dict.fromkeys(B, 0)
    for q in qs:
        right = [s for s in B if ok(s, q)]
        ch = right[0] if right else "stock-140"          # router: nothing works -> spend the minimum
        acc += a(ch, q); pick[ch] += 1; cost_r += T[ch]
        tried = B[: B.index(right[0]) + 1] if right else B  # cascade: pays for every attempt
        cost_c += sum(T[s] for s in tried)
    print(f"   oracle router : ANLS {acc / n:.3f} at mean {cost_r / n:.0f} ms; picks "
          + ", ".join(f"{s} {pick[s] / n:.0%}" for s in B))
    print(f"   oracle cascade: ANLS {acc / n:.3f} at mean {cost_c / n:.0f} ms (pays for each budget tried)")
    a140, a560 = sum(a("stock-140", q) for q in qs) / n, sum(a("stock-560", q) for q in qs) / n
    for label, c in [("router", cost_r / n), ("cascade", cost_c / n)]:
        w = (c - T["stock-140"]) / (T["stock-560"] - T["stock-140"])
        print(f"   random mixture of stock-140/560 at the oracle {label}'s mean latency: ANLS {a140 + w * (a560 - a140):.3f}")
    low_right = sum(ok("stock-140", q) or ok("stock-280", q) for q in qs)
    nm = sum((ok("stock-140", q) or ok("stock-280", q)) and not ok("stock-560", q) for q in qs)
    print(f"   non-monotonic: {nm} questions ({nm / n:.1%}) are right at 140 or 280 but wrong at 560 "
          f"({nm / low_right:.1%} of the questions a lower budget gets right)")
    print(f"   need 560 (wrong at 140 and 280, right at 560): {sum(ok('stock-560', q) and not ok('stock-140', q) and not ok('stock-280', q) for q in qs) / n:.1%}; "
          f"right at no budget: {sum(not any(ok(s, q) for s in B) for q in qs) / n:.1%}")
