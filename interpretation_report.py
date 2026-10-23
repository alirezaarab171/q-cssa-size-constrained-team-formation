"""Step 10 - Persian interpretation report (outputs/interpretation_report_fa.md) built from the result tables.

Contains: method, assumptions, limitations, the real executed results, the three-way network analysis,
the algorithm comparison, the final decision table and the claims that the data do NOT support.
"""
from __future__ import annotations

import json

import pandas as pd

from common import base_parser, load_config, out_path


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args)
    T = lambda *p: pd.read_csv(out_path(cfg, *p))
    audit = json.load(open(out_path(cfg, "audit", "audit_summary.json")))
    cross = json.load(open(out_path(cfg, "tables", "layer_cross_statistics.json")))
    k = T("tables", "k_analysis.csv")
    comb = T("tables", "combined_tradeoff.csv")
    cls = T("results", "classical_summary.csv")
    q = T("tables", "qaoa_summary.csv")
    ex = T("results", "exact_results.csv")
    pen = T("results", "penalty_validation.csv")
    idm = T("networks", "id_map.csv")
    inf = json.load(open(out_path(cfg, "tables", "layer_inference.json")))
    val = T("circuits", "validation_summary.csv") if out_path(cfg, "circuits", "validation_summary.csv").exists() else None
    anon = dict(zip(idm.person_id, idm.anon_label))
    at = lambda t: "، ".join(sorted(anon.get(x, x) for x in str(t).split()))
    ks, ko = k[k.layer == "sci"].set_index("K"), k[k.layer == "soc"].set_index("K")
    c50 = comb[comb.scenario == "comb_a0.50"]
    qm = q[(q.lambda_spec == "main") & q.scenario.isin(["sci", "soc"])]
    qx, qxy = qm[qm.mixer == "x"], qm[qm.mixer == "xy_ring"]
    ql = q[q.lambda_spec != "main"]
    c = cls[cls.scenario.isin(["sci", "soc"])]
    hit = c.groupby("method").hit_rate.mean()
    L = []
    A = L.append
    A("# گزارش تفسیر نتایج (فقط نتایج اجراشده)\n")
    A("همهٔ اعداد این گزارش مستقیماً از فایل‌های خروجی پوشهٔ `outputs/` خوانده شده‌اند.\n")
    A("## ۱. داده و فرض‌ها")
    A(f"- فایل خام {audit['shape'][0]} ردیف دارد؛ {audit['n_respondents']} پاسخ‌دهنده از {audit['n_people']} نفر، هر کدام با دو ردیف (`scientific` و `non_scientific`).")
    A(f"- پاسخ‌نداده‌ها: NR1 تا NR{len(audit['non_respondents'])} ({len(audit['non_respondents'])} نفر) — امتیازهای خروجی آن‌ها صفر فرض نشده است.")
    A("- هر شرکت‌کننده پرسش‌نامهٔ خودش را شخصاً و جداگانه تکمیل کرده است؛ پاسخ‌ها توسط تیم پژوهش گردآوری و برای تحلیل آماده شده‌اند. دادهٔ خام عمومی نیست (درخواست دسترسی: Alireza Arab، alireza.arab82@ut.ac.ir).")
    A("- قرارداد: ردیف = ارزیاب، ستون = فرد ارزیابی‌شده؛ صفر قطر = خودارزیابی ثبت نشده (نه دادهٔ گمشده). زیرشبکهٔ ۲۰×۲۰ در هر دو لایه کامل است (۳۸۰ رابطهٔ جهت‌دار).")
    A("- فرض: `non_scientific` همان «تعامل اجتماعی و فرهنگی» است و Very Low=1 … Very High=5 (از روی تصویر پرسش‌نامه).")
    A("- مقیاس گزینهٔ «هیچ رابطه‌ای» ندارد؛ امتیاز ۱ هم «خیلی کم» و هم «بدون رابطه» را شامل می‌شود.\n")
    A("## ۲. مدل")
    A("- هدف: F(x)=Σ_{i<j} c_ij x_i x_j با c_ij=W_ij+W_ji و قید Σx_i=K. این تابع دو جهت هر جفت را جمع می‌کند و عدم‌تقارن را به‌عنوان معیار تصمیم جدا نمی‌کند.")
    A("- QUBO: E=λK²+λ(1−2K)Σx_i+Σ(2λ−c_ij)x_ix_j ؛ c0=λK², q_i=λ(1−2K), q_ij=2λ−c_ij ؛ در قالب ماتریسی Q_ii=q_i و Q_ij=q_ij/2.")
    A(f"- کران λ: شرط کافی λ>c_max·K (=10K). λ=200 (کران محافظه‌کارانهٔ 190) در تحلیل اصلی. اعتبارسنجی روی همهٔ 2^20 حالت: برای λ=200، 10K+1 و 20K در {int(pen[pen.lambda_spec!='0.5K'].argmin_feasible.sum())} از {len(pen[pen.lambda_spec!='0.5K'])} نمونه کمینهٔ سراسری دقیقاً K عضو داشت؛ λ=0.5K در {int((~pen[pen.lambda_spec=='0.5K'].argmin_feasible).sum())} از {len(pen[pen.lambda_spec=='0.5K'])} نمونه شکست خورد.\n")
    A("## ۳. شبکهٔ علمی (تحلیل مستقل)")
    for K in ks.index:
        r = ks.loc[K]
        A(f"- K={K}: F*={r.F_opt:.0f}، D={r.D_opt:.2f}، روابط ≥۴: {100*r.strong4:.0f}%، =۵: {100*r.strong5:.0f}%، جواب‌های هم‌ارز={int(r.n_optimal)}، پایداری={r.perturb_mean_jaccard:.2f} — تیم: {at(r.team)}")
    A("- ترکیب تیم بهینهٔ علمی بین K=6 و K=7 به خوشهٔ دیگری جابه‌جا می‌شود؛ پایداری کمتر از لایهٔ اجتماعی است.\n")
    A("## ۴. شبکهٔ اجتماعی (تحلیل مستقل)")
    for K in ko.index:
        r = ko.loc[K]
        A(f"- K={K}: F*={r.F_opt:.0f}، D={r.D_opt:.2f}، روابط ≥۴: {100*r.strong4:.0f}%، =۵: {100*r.strong5:.0f}%، جواب‌های هم‌ارز={int(r.n_optimal)}، پایداری={r.perturb_mean_jaccard:.2f} — تیم: {at(r.team)}")
    A("")
    A("## ۵. ترکیب دو لایه")
    vb, sf, qap = inf["vertex_bootstrap"], inf["signflip"], inf["qap_spearman"]
    A(f"- همبستگی رابطه‌ها: اسپیرمن {cross['spearman_tie_level']:.2f} (vertex bootstrap 95% CI {vb['spearman']['ci_low']:.2f} تا {vb['spearman']['ci_high']:.2f}؛ آزمون QAP با {qap['permutations']} جایگشت p={qap['p_value_two_sided']:.4f}).")
    A(f"- تفاوت سطح: میانگین تفاوت اجتماعی منهای علمی {vb['mean_diff']['estimate']:.2f} واحد در مقیاس ۱ تا ۵ است؛ {sf['n_raters_positive']} از ۲۰ ارزیاب امتیاز اجتماعی بالاتری داده‌اند. آزمون دقیق sign-flip در سطح ارزیاب (واحد بازنمونه‌گیری = ارزیاب، {sf['n_patterns']} الگو) p={sf['p_value_two_sided_exact']:.3f} می‌دهد، اما بازهٔ اطمینان vertex bootstrap ({vb['mean_diff']['ci_low']:.2f} تا {vb['mean_diff']['ci_high']:.2f}) صفر را شامل می‌شود. مقدار p ویلکاکسون قبلی ({cross['wilcoxon_p']:.1e}) استقلال ۳۸۰ رابطه را فرض می‌کرد و دیگر به‌عنوان شاهد استفاده نمی‌شود.")
    A(f"- همپوشانی روابط قوی (Jaccard) فقط {cross['jaccard_strong_tie_sets_ge4']:.2f}.")
    A(f"- تیم بهینهٔ یک لایه تا {100*(1-comb[comb.scenario=='sci'].share_of_soc_opt.min()):.0f}% از بهینهٔ لایهٔ دیگر را از دست می‌دهد.")
    A(f"- هدف وزن‌دار نرمال‌شده با α=0.5 برای همهٔ Kها دست‌کم {100*c50.min_share.min():.0f}% از بهینهٔ هر دو لایه را حفظ می‌کند و روی مرز پارتو قرار دارد.")
    A("- **توصیه:** تحلیل اصلی = دو تحلیل مستقل. ادغام فقط به‌صورت تحلیل تکمیلی، پس از نرمال‌سازی جداگانهٔ هر لایه، با α اعلام‌شده و همراه با مرز پارتو. یکسان بودن مقیاس ۱ تا ۵ دلیل کافی برای جمع خام نیست.\n")
    A("## ۶. مقایسهٔ الگوریتم‌ها (معیار: نزدیکی به optimum دقیق)")
    A("- حل دقیق (شمارش کامل همهٔ C(20,K) تیم) مرجع optimum است. زمان‌های اجرا روی سرور ابری اندازه‌گیری شده‌اند و در این گزارش و مقاله به‌عنوان معیار مقایسه به کار نمی‌روند.")
    for m, lab in [("tabu_search", "Tabu"), ("simulated_annealing", "SA"), ("multistart_greedy", "Greedy چندشروعی"), ("genetic_algorithm", "ژنتیک"),
                   ("greedy", "Greedy"), ("local_search_1swap", "جست‌وجوی محلی"), ("random", "تصادفی (۴۰۹۶)")]:
        A(f"- {lab}: نرخ رسیدن به optimum = {100*hit[m]:.1f}%")
    qc = json.load(open(out_path(cfg, "tables", "qaoa_claims.json")))
    x1, x2, y1, y2, xa, ya = qc["x_p1"], qc["x_p2"], qc["xy_p1"], qc["xy_p2"], qc["x_all"], qc["xy_all"]
    A("- تعریف‌ها (جدا از هم): P_opt = احتمال دقیق اینکه یک شات یکی از تیم‌های بهینه باشد (جمع روی همهٔ optimumهای هم‌ارز)؛ Hit rate = سهم شروع‌هایی که بهترین تیم feasible در ۴۰۹۶ شات‌شان optimum است؛ Gap = فاصلهٔ نسبی بهترین تیم نمونه‌گیری‌شده تا optimum. همهٔ این مقادیر از زاویه‌ها و seedهای ذخیره‌شدهٔ هر شروع دوباره محاسبه و با مقادیر ذخیره‌شده دقیقاً تطبیق داده شده‌اند.")
    A(f"- QAOA با mixer استاندارد X: میانگین احتمال feasible در هر instance {100*x1['p_f_inst_min']:.0f}–{100*x1['p_f_inst_max']:.0f}% در p=1 و {100*x2['p_f_inst_min']:.0f}–{100*x2['p_f_inst_max']:.0f}% در p=2 (در برابر {100*x1['p_f_unif_min']:.2f}–{100*x1['p_f_unif_max']:.0f}% برای نمونه‌گیری یکنواخت)، اما نسبت تقریب شرطی عملاً برابر نمونه‌گیری یکنواخت است (بیشینهٔ اختلاف میانگین instance = {xa['abs_dr_inst_max']:.4f}؛ برای تک‌شروع‌ها {xa['abs_dr_start_max']:.4f}). بیشینهٔ P_opt در همهٔ شروع‌های X برابر {100*xa['p_opt_start_max']:.3f}% است.")
    A(f"- Hit با مخرج: QAOA-X در p=1 {x1['hits']}/{x1['starts']} و در p=2 {x2['hits']}/{x2['starts']}؛ baseline (b) (همان تعداد تیم feasible تصادفی) {x1['hits_b']}/{x1['starts']} و {x2['hits_b']}/{x2['starts']}؛ baseline (a) (همان تعداد کل شات از همهٔ رشته‌ها) {x1['hits_a']}/{x1['starts']} و {x2['hits_a']}/{x2['starts']}.")
    A(f"- همگرایی COBYLA: X در p=1 {x1['converged']}/{x1['starts']} همگرا و {x1['exhausted']} شروع با اتمام بودجه؛ X در p=2 فقط {x2['converged']}/{x2['starts']} همگرا و {x2['exhausted']} شروع با اتمام بودجه (نتایج p=2 کران پایین‌اند، نه optimum همگرا)؛ XY: {y1['converged']}/{y1['starts']} در p=1 و {y2['converged']}/{y2['starts']} در p=2.")
    A(f"- QAOA با mixer XY (توسعه، حافظ وزن هامینگ): نسبت تقریب شرطی به‌طور میانگین {ya['dr_mean_over_starts']:.3f} بالاتر از یکنواخت (میانگین روی {ya['starts']} شروع = میانگین روی {ya['instances']} instance؛ p=1: {y1['dr_mean']:.3f}، p=2: {y2['dr_mean']:.3f})؛ Hit در p=1 {y1['hits']}/{y1['starts']} و در p=2 {y2['hits']}/{y2['starts']} در برابر baseline (b) با ۴۰۹۶ تیم feasible تصادفی {y1['hits_b']}/{y1['starts']} و {y2['hits_b']}/{y2['starts']}؛ ولی جرم احتمال روی مجموعهٔ جواب‌های بهینه کم است: بیشینهٔ P_opt در یک شروع {100*ya['p_opt_start_max']:.2f}% و بیشینهٔ میانگین instance {100*ya['p_opt_inst_mean_max']:.2f}%.")
    if len(ql):
        A(f"- حساسیت λ (X mixer، λ=10K+1): میانگین احتمال feasible = {100*ql.p_feas_mean.mean():.0f}%، اختلاف نسبت تقریب با یکنواخت از {(ql.approx_ratio_mean-ql.approx_ratio_random_feasible).min():+.3f} تا {(ql.approx_ratio_mean-ql.approx_ratio_random_feasible).max():+.3f}.")
    A("")
    A("## ۷. جدول تصمیم نهایی")
    A("| پرسش | پاسخ |")
    A("|---|---|")
    A(f"| یافتهٔ شبکهٔ علمی | F* از {ks.F_opt.iloc[0]:.0f} تا {ks.F_opt.iloc[-1]:.0f}؛ D از {ks.D_opt.iloc[0]:.2f} به {ks.D_opt.iloc[-1]:.2f} کاهش؛ دو خوشه و پایداری کمتر |")
    A(f"| یافتهٔ شبکهٔ اجتماعی | امتیازهای بالاتر؛ تیم‌های عمدتاً تودرتو و پایدار (Jaccard ≥ {ko.perturb_mean_jaccard.min():.2f}) |")
    A("| ادغام موجه است؟ | نه به‌عنوان تحلیل اصلی؛ فقط تکمیلی با نرمال‌سازی min-max، α اعلام‌شده و مرز پارتو |")
    A("| بهترین روش از نظر کیفیت | حل دقیق؛ در میان heuristicها Tabu |")
    A("| QAOA به optimum رسید؟ | فقط از طریق نمونه‌گیری؛ با X mixer توزیع درون فضای feasible تقریباً یکنواخت بود و نرخ Hit هم‌اندازهٔ baseline تصادفی بود؛ XY بهتر ولی با احتمال کم روی مجموعهٔ جواب‌های بهینه (low optimal-solution probability) |")
    A("| اندازهٔ تیم | داده یک K واحد را تعیین نمی‌کند؛ پروفایل حساسیت K گزارش شود |")
    A("| محدودیت‌ها | یک دانشکده، ۲۰ پاسخ‌دهنده، خوداظهاری، نبود گزینهٔ «بدون رابطه»، هدف دوجانبه، شبیه‌سازی بدون نویز، عدم همگرایی بخشی از شروع‌ها در p=2 |")
    A("")
    A("## ۸. ادعاهایی که داده پشتیبانی نمی‌کند")
    A("- هیچ ادعای quantum advantage یا برتری سرعت: محاسبات شبیه‌سازی کلاسیک بدون نویز روی سرور ابری‌اند و حل دقیق مرجع optimum است.")
    A("- «بهترین اندازهٔ تیم» از داده به دست نمی‌آید.")
    A("- تیم‌های منتخب فقط برای معیار «مجموع روابط گزارش‌شده درون تیم» بهینه‌اند، نه از همهٔ جنبه‌های علمی یا انسانی.")
    A("- نتایج شبکهٔ ۲۷ نفره به جایگذاری دادهٔ پاسخ‌ندهندگان وابسته است و جایگزین تحلیل اصلی نیست.")
    if val is not None:
        A(f"- مدارها با Qiskit ساخته، رسم و صادر شدند و {int((val.status=='PASS').sum())} از {len(val)} مدار واقعی همهٔ آزمون‌های اعتبارسنجی (statevector، QASM round-trip، وزن هامینگ، Aer) را گذراندند.")
    A("- برتری XY نسبت به X فقط برای همین داده، همین K و همین تنظیمات بهینه‌ساز گزارش شده است.")
    out_path(cfg, "interpretation_report_fa.md").write_text("\n".join(L), encoding="utf-8")
    print("written", out_path(cfg, "interpretation_report_fa.md"))


if __name__ == "__main__":
    main()
