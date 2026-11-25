from __future__ import annotations

import json

from common import RESULTS, TVParams, run_model, theory

T_VER = 100_000.0
W_VER = 10_000.0

CASES = [
    ("Базові: надх. U[3,5; 7,5], перевірка U[6; 12], налашт. U[20; 40] хв, p = 0,15, m = 2, k = 1", TVParams()),
    ("Інтервал надходження U[5,5; 9,5] хв", TVParams(arr_a=5.5, arr_b=9.5)),
    ("Інтервал надходження U[2,5; 6,5] хв", TVParams(arr_a=2.5, arr_b=6.5)),
    ("Тривалість перевірки U[4; 8] хв", TVParams(insp_a=4, insp_b=8)),
    ("Тривалість налаштування U[10; 20] хв", TVParams(adj_a=10, adj_b=20)),
    ("Ймовірність браку p = 0", TVParams(p_fail=0.0)),
    ("Ймовірність браку p = 0.3", TVParams(p_fail=0.3)),
    ("Контролерів m = 3", TVParams(n_controllers=3)),
    ("Настроювачів k = 2", TVParams(n_adjusters=2)),
    (
        "Детерміновані: надх. 10, перевірка 9, p = 0",
        TVParams(arr_a=10, arr_b=10, insp_a=9, insp_b=9, p_fail=0.0),
    ),
    (
        "Детерміновані: надх. 100, перевірка 9, налашт. 30, p = 1, усі на упаковування",
        TVParams(
            arr_a=100,
            arr_b=100,
            insp_a=9,
            insp_b=9,
            adj_a=30,
            adj_b=30,
            p_fail=1.0,
            p_direct=1.0,
        ),
    ),
    (
        "Детерміновані: надх. 10, перевірка 9, дод. контроль 5, p = 0.1",
        TVParams(
            arr_a=10, arr_b=10, insp_a=9, insp_b=9, p_fail=0.1, extra_stage=True
        ),
    ),
    ("Модифікація 1 (по 2 телевізори)", TVParams(batch=2)),
    ("Модифікація 2 (40 % прямо на упаковування)", TVParams(p_direct=0.4)),
    ("Модифікація 3 (додатковий контроль)", TVParams(extra_stage=True)),
]


def main():
    out = []
    for i, (name, prm) in enumerate(CASES):
        r, sim = run_model(prm, t_mod=T_VER, t_warm=W_VER, seed=2024 + i)
        th = theory(prm)
        row = {
            "name": name,
            "params": prm.__dict__,
            "theory": th,
            "sim": {
                k: r[k]
                for k in (
                    "throughput",
                    "U_ctrl",
                    "U_adj",
                    "insp_per_tv",
                    "adj_per_tv",
                    "Lq_insp",
                    "Lq_adj",
                    "W_mean",
                    "W_min",
                    "W_max",
                    "S_mean",
                    "U_extra",
                    "L_system",
                    "n_done",
                    "in_system_end",
                )
            },
        }
        out.append(row)
        print(
            f"{name:65s} lam={th['lambda']:.4f}/{r['throughput']:.4f} "
            f"Uc={th['rho_ctrl']:.3f}/{r['U_ctrl']:.3f} Ua={th['rho_adj']:.3f}/{r['U_adj']:.3f} "
            f"N={th['insp_per_tv']:.3f}/{r['insp_per_tv']:.3f} W={r['W_mean']:.1f} "
            f"Wmin={r['W_min']:.2f} Wmax={r['W_max']:.1f} S={th['S_mean']:.2f}/{r['S_mean']:.2f}"
        )
    json.dump(
        out, open(f"{RESULTS}/verification.json", "w"), ensure_ascii=False, indent=1
    )


if __name__ == "__main__":
    main()
