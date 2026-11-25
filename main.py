from __future__ import annotations

import argparse

from model.tv_model import TVParams, run_model, theory, TITLES

VARIANTS = {
    "base": TVParams(),
    "mod1": TVParams(batch=2),
    "mod2": TVParams(p_direct=0.4),
    "mod3": TVParams(extra_stage=True),
}

LABELS = {
    "W_mean": "Середній час перебування телевізора, хв",
    "W_std": "СКВ часу перебування, хв",
    "W_min": "Мінімальний час перебування, хв",
    "W_max": "Максимальний час перебування, хв",
    "S_mean": "Середній час обслуговування (без очікування), хв",
    "Wq_insp": "Середнє очікування контролю на 1 телевізор, хв",
    "Wq_adj": "Середнє очікування налаштування на 1 телевізор, хв",
    "U_ctrl": "Завантаження контролерів",
    "U_adj": "Завантаження настроювача",
    "U_extra": "Завантаження контролера дод. етапу",
    "Lq_insp": "Середня черга на контроль",
    "Lq_adj": "Середня черга на налаштування",
    "throughput": "Продуктивність, телевізорів/хв",
    "insp_per_tv": "Середня кількість перевірок одного телевізора",
    "share_returned": "Частка телевізорів, що поверталися на налаштування",
    "n_done": "Кількість врахованих телевізорів",
}


def main():
    ap = argparse.ArgumentParser(
        description="Імітаційна модель B16 (стохастична мережа Петрі)"
    )
    ap.add_argument("--variant", choices=list(VARIANTS), default="base")
    ap.add_argument(
        "--tmod", type=float, default=100_000.0, help="час моделювання, хв"
    )
    ap.add_argument(
        "--twarm", type=float, default=10_000.0, help="перехідний період, хв"
    )
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--trace", action="store_true", help="вивести протокол перших 40 подій"
    )
    a = ap.parse_args()

    prm = VARIANTS[a.variant]
    res, sim = run_model(
        prm,
        t_mod=a.tmod,
        t_warm=a.twarm,
        seed=a.seed,
        trace=a.trace,
        trace_limit=40,
    )
    if a.trace:
        print(
            "Протокол подій (M - маркірування позицій, b - зайняті канали переходів):"
        )
        print(
            "  позиції:", ", ".join(f"{p.short}={p.name}" for p in sim.net.places)
        )
        for e in sim.trace:
            print(
                f"  t={e['t']:9.3f}  {e['kind']:6s} {e['transition']:22s} M={e['marking']} b={e['buffers']}"
            )
        print()
    print(
        f"Модель: {sim.net.name}; T_mod = {a.tmod:g} хв, T_warm = {a.twarm:g} хв, подій: {sim.n_events}"
    )
    for k, lab in LABELS.items():
        v = res.get(k)
        if v is not None and v == v:
            print(f"  {lab:55s} {v:12.4f}")
    th = theory(prm)
    print("Балансові оцінки: ", ", ".join(f"{k}={v:.4f}" for k, v in th.items()))


if __name__ == "__main__":
    main()
