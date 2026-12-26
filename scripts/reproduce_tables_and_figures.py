#!/usr/bin/env python3
"""
Regenerate all 12 summary CSV tables (results/tables/) and 9 multi-panel 300-DPI
figures (results/figures/, PNG + PDF) from results/json/master_experiments.json.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.9,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.9,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def export_tables(m: dict, tables_dir: Path) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    for old in tables_dir.glob('table*.csv'):
        old.unlink()
    models = m["exp1_sota_all"]
    pareto = m["exp1_pareto_27"]

    # ---------------- Table 1: 27-Model Zero-Shot Pareto Frontier ----------------
    order_t1 = [
        "ESM2_35M", "ESM2_150M", "ESM2_650M", "ESM2_3B",
        "ESM1b_650M", "ESM1v", "ESM1v_Ens5", "ESMC_300M", "ESMC_600M", "ESMC_6B",
        "Profluent_E1_600M", "AMPLIFY_350M", "ESM3_1.4B", "DPLM2_650M",
        "ProSST_2048", "SaProt_650M", "SaProt_1.3B", "VespaG",
        "VESM3_1.4B", "VESM_35M", "VESM_150M", "VESM_650M", "VESM_3B",
        "3D_VESM_35M", "3D_VESM_150M", "3D_VESM_650M", "3D_VESM_3B",
    ]
    rows_t1 = []
    for mk in order_t1:
        d = models[mk]
        pr = pareto[mk]
        dms, cv, bcv = d["DMS"], d["ClinVar"], d["BalancedClinVar"]
        rows_t1.append({
            "Model": mk,
            "DMS_Spearman": dms["mean_spearman"],
            "DMS_AUROC": dms["mean_bin_auroc"],
            "DMS_NDCG10": dms["mean_ndcg_at_10pct"],
            "DMS_EF1pct": dms["mean_top1_enrichment"],
            "ClinVar_OV_AUROC": cv["overall_auroc"],
            "ClinVar_PP_AUROC": cv["per_protein_auroc"],
            "ClinVar_OV_AUPRC": cv["overall_auprc"],
            "ClinVar_PP_AUPRC": cv["per_protein_auprc"],
            "ClinVar_Fmax": cv["fmax"],
            "ClinVar_Rec95Prec": cv["recall_at_95prec"],
            "BCV_OV_AUROC": bcv["overall_auroc"],
            "BCV_PP_AUROC": bcv["per_protein_auroc"],
            "BCV_OV_AUPRC": bcv["overall_auprc"],
            "BCV_PP_AUPRC": bcv["per_protein_auprc"],
            "BCV_Fmax": bcv["fmax"],
            "BCV_Rec95Prec": bcv["recall_at_95prec"],
            "H_VEP_Joint": pr["h_vep"],
            "H_DMS_Clin": pr["h_sp_clin"],
            "Pareto_Dominates": f"{pr['pareto_dominates_count']}/{len(order_t1)-1}",
            "Non_Dominated": pr["is_pareto_nondominated"],
        })
    pd.DataFrame(rows_t1).to_csv(tables_dir / "table1_sota_pareto_and_multimetric.csv", index=False, float_format="%.5f")

    # ---------------- Table 2: Matched AlphaMissense, ACMG Yield & Twilight Zone (17 Models) ----------------
    am = m["exp1_matched_alphamissense"]
    acmg = m["exp8_acmg_hubs_active"]["acmg_and_twilight"]["acmg_oddspath"]
    tz = m["exp8_acmg_hubs_active"]["acmg_and_twilight"]["twilight_zone"]
    cal = m["exp2_struct_func_calib_gnomad"]["calibration"]["models"]
    hubs = m["exp8_acmg_hubs_active"]["hubs_and_catalytic_shells"]
    sf = m["exp2_struct_func_calib_gnomad"]["structural_and_functional"]["models"]
    extra = m["extra_models_t2_t4"]

    t2_models = [
        "ESM2_3B", "ESM1b_650M", "ESM1v_Ens5", "ESMC_6B", "Profluent_E1_600M", "AMPLIFY_350M",
        "ProSST_2048", "SaProt_1.3B", "VespaG", "VESM_35M", "VESM_650M", "VESM_3B",
        "AlphaMissense", "3D_VESM_35M", "3D_VESM_150M", "3D_VESM_650M", "3D_VESM_3B",
    ]
    rows_t2 = []
    for mk in t2_models:
        if mk in extra:
            ex = extra[mk]
            ex_cv = ex["matched_am"]["ClinVar"]
            ex_bcv = ex["matched_am"]["BalancedClinVar"]
            ex_ac_cv = ex["acmg_ClinVar_AM_Matched"]
            ex_ac_bcv = ex["acmg_BalancedClinVar"]
            rows_t2.append({
                "Model": mk,
                "CV_Matched_OV_AUROC": ex_cv["overall_auroc"],
                "CV_Matched_OV_AUPRC": ex_cv["overall_auprc"],
                "CV_Matched_Rec95P": np.nan,
                "CV_Matched_FPR90S": np.nan,
                "BCV_OV_AUROC": ex_bcv["overall_auroc"],
                "BCV_OV_AUPRC": ex_bcv["overall_auprc"],
                "BCV_Rec95P": np.nan,
                "Human_DMS91_Spearman": ex["matched_am"]["DMS_Human_Single_Matched"]["mean_spearman"],
                "BCV_LR_Hub_ge5_AUROC": np.nan,
                "BCV_Buried_Core_AUROC": np.nan,
                "BCV_Core_Radical_AUROC": np.nan,
                "BCV_pLDDT_lt50_AUROC": np.nan,
                "BCV_pLDDT_ge90_AUROC": np.nan,
                "ACMG_CV_PP3_Strong_Pct": ex_ac_cv["pp3_strong_pct"],
                "ACMG_CV_TotalStrong_Pct": ex_ac_cv["total_strong_yield_pct"],
                "ACMG_CV_ModPlus_Pct": ex_ac_cv["actionable_mod_plus_pct"],
                "ACMG_CV_VUS_GrayZone_Pct": ex_ac_cv["unresolved_vus_gray_zone_pct"],
                "ACMG_BCV_PP3_Strong_Pct": ex_ac_bcv["pp3_strong_pct"],
                "ACMG_BCV_VUS_GrayZone_Pct": ex_ac_bcv["unresolved_vus_gray_zone_pct"],
                "Twilight_ESM2_CV_AUROC": ex["twilight_CV_ESM2_3B"],
                "Twilight_ESM2_CV_AUPRC": np.nan,
                "Twilight_ESM2_BCV_AUROC": ex["twilight_BCV_ESM2_3B"],
                "Twilight_ESM2_BCV_Rec90P": np.nan,
                "Twilight_VESM_BCV_AUPRC": np.nan,
                "Cal_BCV_Brier": np.nan,
                "Cal_BCV_NLL": np.nan,
                "Cal_CV_ECE15": np.nan,
            })
        else:
            ac_cv = acmg["ClinVar_AM_Matched"][mk]
            ac_bcv = acmg["BalancedClinVar"][mk]
            tz_cv = tz["ClinVar__ESM2_3B_middle40"]["models"][mk]
            tz_bcv = tz["BalancedClinVar__ESM2_3B_middle40"]["models"][mk]
            tz_vbcv = tz["BalancedClinVar__VESM_3B_middle40"]["models"][mk]
            bcv_m = am["BalancedClinVar"]["models"].get(mk, {})
            cv_m = am["ClinVar"]["models"].get(mk, {})
            hdms_m = am["DMS_Human_Single_Matched"]["models"].get(mk, {})
            cb = cal.get(mk, {}).get("BalancedClinVar_cal", {})
            cc = cal.get(mk, {}).get("ClinVar_cal", {})
            sf_bcv = sf.get(mk, {}).get("BalancedClinVar", {})
            rows_t2.append({
                "Model": mk,
                "CV_Matched_OV_AUROC": cv_m.get("overall_auroc", np.nan),
                "CV_Matched_OV_AUPRC": cv_m.get("overall_auprc", np.nan),
                "CV_Matched_Rec95P": cv_m.get("recall_at_95prec", np.nan),
                "CV_Matched_FPR90S": cv_m.get("fpr_at_90sens", np.nan),
                "BCV_OV_AUROC": bcv_m.get("overall_auroc", np.nan),
                "BCV_OV_AUPRC": bcv_m.get("overall_auprc", np.nan),
                "BCV_Rec95P": bcv_m.get("recall_at_95prec", np.nan),
                "Human_DMS91_Spearman": hdms_m.get("mean_spearman", np.nan),
                "BCV_LR_Hub_ge5_AUROC": hubs["BalancedClinVar"]["LR_Hub_ge5"]["models"].get(mk, {}).get("auroc", np.nan),
                "BCV_Buried_Core_AUROC": sf_bcv.get("Regime_Buried_Core", {}).get("overall_auroc", np.nan),
                "BCV_Core_Radical_AUROC": sf_bcv.get("Core_Radical", {}).get("overall_auroc", np.nan),
                "BCV_pLDDT_lt50_AUROC": sf_bcv.get("pLDDT_lt50", {}).get("overall_auroc", np.nan),
                "BCV_pLDDT_ge90_AUROC": sf_bcv.get("pLDDT_ge90", {}).get("overall_auroc", np.nan),
                "ACMG_CV_PP3_Strong_Pct": ac_cv["pp3_strong_pct"],
                "ACMG_CV_TotalStrong_Pct": ac_cv["total_strong_yield_pct"],
                "ACMG_CV_ModPlus_Pct": ac_cv["actionable_mod_plus_pct"],
                "ACMG_CV_VUS_GrayZone_Pct": ac_cv["unresolved_vus_gray_zone_pct"],
                "ACMG_BCV_PP3_Strong_Pct": ac_bcv["pp3_strong_pct"],
                "ACMG_BCV_VUS_GrayZone_Pct": ac_bcv["unresolved_vus_gray_zone_pct"],
                "Twilight_ESM2_CV_AUROC": tz_cv["auroc"],
                "Twilight_ESM2_CV_AUPRC": tz_cv["auprc"],
                "Twilight_ESM2_BCV_AUROC": tz_bcv["auroc"],
                "Twilight_ESM2_BCV_Rec90P": tz_bcv["recall_at_90prec"],
                "Twilight_VESM_BCV_AUPRC": tz_vbcv["auprc"],
                "Cal_BCV_Brier": cb.get("brier", np.nan),
                "Cal_BCV_NLL": cb.get("nll", np.nan),
                "Cal_CV_ECE15": cc.get("ece_15bin", np.nan),
            })
    pd.DataFrame(rows_t2).to_csv(tables_dir / "table2_matched_alphamissense_and_acmg_yield.csv", index=False, float_format="%.5f")

    # ---------------- Table 3: External Non-ClinVar OMIM & Somatic Benchmarks ----------------
    ext = m["exp7_external_cohorts"]
    ext_models = list(ext["Ext_OMIM"]["Balanced"]["models"].keys())
    rows_t3 = []
    for mk in ext_models:
        ob = ext["Ext_OMIM"]["Balanced"]["models"][mk]
        oa = ext["Ext_OMIM"]["All"]["models"][mk]
        cb_cos = ext["Ext_COSMIC"]["Balanced"]["models"][mk]
        ca_cos = ext["Ext_COSMIC"]["All"]["models"][mk]
        pt_same = ext["Ext_OMIM"]["Balanced"]["paired_tests"].get(f"{mk}__vs__VESM_{mk.split('_')[-1]}", {})
        pt_all_same = ext["Ext_OMIM"]["All"]["paired_tests"].get(f"{mk}__vs__VESM_{mk.split('_')[-1]}", {})
        rows_t3.append({
            "Model": mk,
            "ExtOMIM_Bal_OV_AUROC": ob["overall_auroc"],
            "ExtOMIM_Bal_PP_AUROC": ob["per_protein_auroc"],
            "ExtOMIM_Bal_OV_AUPRC": ob["overall_auprc"],
            "ExtOMIM_All_PP_AUROC": oa["per_protein_auroc"],
            "ExtCOSMIC_Bal_PP_AUROC": cb_cos["per_protein_auroc"],
            "ExtCOSMIC_All_PP_AUROC": ca_cos["per_protein_auroc"],
            "ExtOMIM_Bal_WilcoxonP_vs_VESM": pt_same.get("wilcoxon_p", np.nan),
            "ExtOMIM_All_WilcoxonP_vs_VESM": pt_all_same.get("wilcoxon_p", np.nan),
        })
    pd.DataFrame(rows_t3).to_csv(tables_dir / "table3_external_mendelian_and_somatic_benchmarks.csv", index=False, float_format="%.5f")

    # ---------------- Table 4: ProteinGym DMS Cross-Family #1 Regimes + Backbone Lift (incl. ESMC-6B, E1, AMPLIFY) ----------------
    st = m["exp1_dms_strat"]["models"]
    t4_models_all = [
        "ESM2_3B", "ESMC_6B", "Profluent_E1_600M", "AMPLIFY_350M",
        "ProSST_2048", "SaProt_1.3B", "VespaG", "VESM3_1.4B",
        "VESM_35M", "VESM_650M", "VESM_3B",
        "3D_VESM_35M", "3D_VESM_150M", "3D_VESM_650M", "3D_VESM_3B",
    ]
    extra_dms_map = {
        ("MSA_Depth", "Low"): ("MSA_Neff_L_category", "low"),
        ("MSA_Depth", "Medium"): ("MSA_Neff_L_category", "medium"),
        ("MSA_Depth", "High"): ("MSA_Neff_L_category", "high"),
        ("Taxon", "Human"): ("taxon", "Human"),
        ("Taxon", "Virus"): ("taxon", "Virus"),
        ("Selection_Type", "Activity"): ("coarse_selection_type", "Activity"),
        ("Selection_Type", "OrganismalFitness"): ("coarse_selection_type", "OrganismalFitness"),
        ("Selection_Type", "Stability"): ("coarse_selection_type", "Stability"),
        ("Selection_Type", "Binding"): ("coarse_selection_type", "Binding"),
        ("Selection_Type", "Expression"): ("coarse_selection_type", "Expression"),
    }

    def get_t4_val(mk: str, ax: str, sub: str) -> float:
        if mk in extra:
            mp = extra_dms_map.get((ax, sub))
            if mp is None:
                return np.nan
            return extra[mk]["dms_regimes"][mp[0]][mp[1]]["mean_spearman"]
        return st[mk][ax][sub]["spearman"]

    num1_axes = [
        ("CrossFamily_#1", "MSA_Depth", "Low", 36),
        ("CrossFamily_#1", "MSA_Depth", "Medium", 109),
        ("CrossFamily_#1", "Taxon", "Human", 96),
        ("CrossFamily_#1", "Taxon", "Virus", 31),
        ("CrossFamily_#1", "Mutant_Type", "Single_Only", 148),
        ("CrossFamily_#1", "Selection_Type", "Activity", 43),
        ("CrossFamily_#1", "Selection_Type", "OrganismalFitness", 77),
        ("CrossFamily_#1", "Mutation_Depth", "Depth_4", 11),
        ("CrossFamily_#1", "Double_Mutant_3D_Distance", "Proximal_lt8A", 16),
    ]
    rows_t4 = []
    for section, ax, sub, n_a in num1_axes:
        row = {"Section": section, "Regime": f"{ax}:{sub}", "N": n_a}
        for mk in t4_models_all:
            row[mk] = get_t4_val(mk, ax, sub)
        rows_t4.append(row)
    for rk, label in [("Regime_Buried_Core", "SingleDMS_3D:Buried_Core"), ("Regime_IDR_LowConf", "SingleDMS_3D:IDR_LowConf")]:
        row = {"Section": "CrossFamily_#1", "Regime": label, "N": 148}
        for mk in t4_models_all:
            row[mk] = np.nan if mk in extra else sf[mk]["DMS_Single_Regimes"][rk]["mean_spearman"]
        rows_t4.append(row)

    bb_axes = [
        ("BackboneLift_vs_ESM2_VESM", "Selection_Type", "Stability", 66),
        ("BackboneLift_vs_ESM2_VESM", "Selection_Type", "Binding", 13),
        ("BackboneLift_vs_ESM2_VESM", "Selection_Type", "Expression", 18),
        ("BackboneLift_vs_ESM2_VESM", "MSA_Depth", "High", 72),
        ("BackboneLift_vs_ESM2_VESM", "Mutation_Depth", "Depth_2", 69),
    ]
    for section, ax, sub, n_a in bb_axes:
        row = {"Section": section, "Regime": f"{ax}:{sub}", "N": n_a}
        for mk in ("ESM2_3B", "ESMC_6B", "Profluent_E1_600M", "AMPLIFY_350M", "VESM_35M", "VESM_650M", "VESM_3B", "3D_VESM_35M", "3D_VESM_150M", "3D_VESM_650M", "3D_VESM_3B"):
            row[mk] = get_t4_val(mk, ax, sub)
        rows_t4.append(row)
    pd.DataFrame(rows_t4).to_csv(tables_dir / "table4_dms_sota_regimes_and_backbone_lifts.csv", index=False, float_format="%.5f")

    # ---------------- Table 5: 3D Long-Range Hubs, Microenvironments & gnomAD v4.1 ----------------
    gn = m["exp2_struct_func_calib_gnomad"]["gnomad_constraint"]["models"]
    t5_models_nosup = ["ESM2_3B", "ESM1b_650M", "ESM1v_Ens5", "ProSST_2048", "SaProt_1.3B", "VespaG", "VESM_35M", "VESM_650M", "VESM_3B", "3D_VESM_35M", "3D_VESM_150M", "3D_VESM_650M", "3D_VESM_3B"]
    rows_t5 = []
    for bench_n in ("BalancedClinVar", "ClinVar"):
        for hname in ("LR_Deg_0_NoLongRange", "LR_Deg_1_2", "LR_Deg_3_4", "LR_Hub_ge5", "Catalytic_Shell_NonLocal_le10A"):
            hd = hubs[bench_n][hname]
            row = {"Benchmark": bench_n, "Regime": hname, "N": hd["n_variants"]}
            for mk in t5_models_nosup:
                row[mk] = hd["models"][mk]["auroc"]
            rows_t5.append(row)
    bcv_subgroups = [
        "Regime_Buried_Core", "Regime_Folded_Surface", "Regime_IDR_LowConf",
        "Core_Radical", "Core_Conservative",
        "pLDDT_lt50", "pLDDT_80_90", "pLDDT_ge90",
        "Length_Short_le500", "Length_Medium_501_1022", "Length_Long_gt1022",
        "Inside_Domain", "Outside_Domain", "Transmembrane", "Soluble",
        "SecStruct_Helix", "SecStruct_Strand", "SecStruct_Loop",
        "gnomAD_HighConstraint_pLI_ge0.9", "gnomAD_ConstrainedMissense_Z_ge3.09", "gnomAD_Unconstrained_pLI_lt0.1",
    ]
    for sg in bcv_subgroups:
        row = {"Benchmark": "BalancedClinVar_OV", "Regime": sg, "N": sf["VESM_3B"]["BalancedClinVar"][sg]["n"]}
        for mk in t5_models_nosup:
            row[mk] = sf[mk]["BalancedClinVar"][sg]["overall_auroc"] if mk in sf else np.nan
        rows_t5.append(row)
    for gstat, gname in [("rho_mean_vs_neg_mis_oe", "gnomAD_rho_neg_mis_oe"), ("rho_mean_vs_pLI", "gnomAD_rho_pLI"), ("rho_fsevere_vs_mis_z", "gnomAD_rho_fsevere_mis_z")]:
        row = {"Benchmark": "gnomAD_v4.1_Unsupervised_Genes", "Regime": gname, "N": 2219}
        for mk in t5_models_nosup:
            row[mk] = gn[mk][gstat] if mk in gn else np.nan
        rows_t5.append(row)
    pd.DataFrame(rows_t5).to_csv(tables_dir / "table5_3d_hubs_catalytic_shells_microenv_and_gnomad.csv", index=False, float_format="%.5f")

    # ---------------- Table 6: Component Ablations, Zero-Clin-Label Proof & Crystal PDB ----------------
    pa = m["exp3_ablations_robustness"]["part_a"]
    pb = m["exp3_ablations_robustness"]["part_b"]
    rows_t6 = []
    for sc in ("650M", "3B"):
        for tname in ("T0_y_seq", "T1_plus_seqz", "T2_plus_3d_llr", "T3_plus_aa_res", "T4_plus_eta"):
            td = pa["geocalib_dissection"][sc][tname]
            dauc = td["DMS"]["mean_bin_auroc"]
            cv_ov = td["ClinVar"]["overall_auroc"]
            bcv_pp = td["BalancedClinVar"]["per_protein_auroc"]
            h_v = 3.0 / (1.0 / dauc + 1.0 / cv_ov + 1.0 / bcv_pp)
            rows_t6.append({
                "Section": f"GeoCalib_Dissect_{sc}", "Variant": tname,
                "DMS_Sp": td["DMS"]["mean_spearman"], "ClinVar_OV": cv_ov,
                "ClinVar_PP": td["ClinVar"]["per_protein_auroc"],
                "BCV_OV": td["BalancedClinVar"]["overall_auroc"],
                "BCV_PP": bcv_pp, "BCV_LongPP": td["BalancedClinVar"]["long_pp"],
                "H_VEP_or_Corr": h_v,
            })
    for aname in ("ctrl_full_2ep", "no_clin_rank", "no_adapters", "single_prosst", "single_saprot650"):
        ad = pb["matched_2ep_single_factor"][aname]
        rows_t6.append({
            "Section": "Matched_2ep_650M_Ablation", "Variant": aname,
            "DMS_Sp": ad["DMS"]["mean_spearman"], "ClinVar_OV": ad["ClinVar"]["overall_auroc"],
            "ClinVar_PP": ad["ClinVar"]["per_protein_auroc"],
            "BCV_OV": ad["BalancedClinVar"]["overall_auroc"],
            "BCV_PP": ad["BalancedClinVar"]["per_protein_auroc"],
            "BCV_LongPP": ad["BalancedClinVar"]["long_pp"], "H_VEP_or_Corr": np.nan,
        })
    for sc in ("650M", "3B"):
        for rname in ("full_k16", "k0_self_only", "no_se3_edge", "noise_0.5A", "noise_1.0A", "noise_2.0A", "noise_3.0A", "noise_5.0A"):
            rd = pa["knn_and_noise_sweep"][sc][rname]
            rows_t6.append({
                "Section": f"Geom_Noise_{sc}", "Variant": rname,
                "DMS_Sp": rd["DMS"]["mean_spearman"], "ClinVar_OV": np.nan, "ClinVar_PP": np.nan,
                "BCV_OV": rd["BalancedClinVar"]["overall_auroc"],
                "BCV_PP": rd["BalancedClinVar"]["per_protein_auroc"],
                "BCV_LongPP": rd["BalancedClinVar"]["long_pp"], "H_VEP_or_Corr": np.nan,
            })
    ep = pa["experimental_pdb_consistency"]
    for sc in ("650M", "3B"):
        ed = ep["models"][sc]
        rows_t6.append({
            "Section": f"ExpCrystalPDB_{sc}_n{ep['n_matched_proteins']}p_{ep['n_matched_variants']}v",
            "Variant": "AF2_vs_ExpPDB",
            "DMS_Sp": ed["score_spearman_af2_vs_exp"],
            "ClinVar_OV": ed["exp_pdb_overall_auroc"], "ClinVar_PP": ed["exp_pdb_per_protein_auroc"],
            "BCV_OV": ed["af2_overall_auroc"], "BCV_PP": ed["af2_per_protein_auroc"],
            "BCV_LongPP": ed["exp_pdb_overall_auprc"], "H_VEP_or_Corr": ed["score_pearson_af2_vs_exp"],
        })
    pd.DataFrame(rows_t6).to_csv(tables_dir / "table6_component_ablations_zero_clin_and_pdb_consistency.csv", index=False, float_format="%.5f")

    # ---------------- Table 7: Supervised Extrapolation, Few-Shot & Active Evolution ----------------
    sup = m["exp4_supervised_fewshot"]["models"]
    ae = m["exp8_acmg_hubs_active"]["active_evolution_175"]["models"]
    rows_t7 = []
    for mk in ("ESM2_35M", "VESM_35M", "3D_VESM_35M", "ESM2_150M", "VESM_150M", "3D_VESM_150M", "ESM2_650M", "VESM_650M", "3D_VESM_650M", "ESM2_3B", "VESM_3B", "3D_VESM_3B"):
        for mode in ("rep_only", "rep+llr"):
            sd = sup[mk][mode]
            ad = ae[mk][mode]
            is_bb = not mk.startswith("ESM2_")
            rows_t7.append({
                "Model": mk, "Mode": mode,
                "Rand5_Sp": sd["rand_5fold_sp"], "Mod5_Pos_Sp": sd["mod5_pos_sp"], "Contig_Pos_Sp": sd["contig_pos_sp"],
                "FewShot24_Sp": sd["fewshot"]["24"]["spearman"], "FewShot48_Sp": sd["fewshot"]["48"]["spearman"],
                "FewShot96_Sp": sd["fewshot"]["96"]["spearman"], "FewShot192_Sp": sd["fewshot"]["192"]["spearman"],
                "FewShot384_Sp": sd["fewshot"]["384"]["spearman"],
                "Active_R1_MeanZ": ad["R1_24"]["mean_z"] if (mode == "rep+llr" and (is_bb or mk in ("ESM2_35M", "ESM2_3B"))) else np.nan,
                "Active_R2_MeanZ": ad["R2_48"]["mean_z"] if (mode == "rep+llr" and (is_bb or mk in ("ESM2_35M", "ESM2_3B"))) else np.nan,
                "Active_R3_MeanZ": ad["R3_72"]["mean_z"] if (mode == "rep+llr" and (is_bb or mk in ("ESM2_35M", "ESM2_3B"))) else np.nan,
                "Active_R1_Top1Rec_vs_VESM": ad["R1_24"]["recall"] if (is_bb and mode == "rep+llr") else np.nan,
                "Active_R2_Top1Rec_vs_VESM": ad["R2_48"]["recall"] if (is_bb and mode == "rep+llr") else np.nan,
                "Active_R3_Top1Rec_vs_VESM": ad["R3_72"]["recall"] if (is_bb and mode == "rep+llr") else np.nan,
                "Active_R3_MaxZ_vs_VESM": ad["R3_72"]["max_z"] if (is_bb and mode == "rep+llr") else np.nan,
            })
    pd.DataFrame(rows_t7).to_csv(tables_dir / "table7_supervised_extrapolation_fewshot_and_active_evolution.csv", index=False, float_format="%.5f")

    # ---------------- Table 8: Mechanistic Interpretability & Efficiency ----------------
    eff = m["exp5_efficiency"]
    p_map = {r["Scale"]: r for r in eff["parameter_overhead"]}
    t_map = {r["Model"]: r for r in eff["runtime_and_vram"] if r["BS"] == 1 and r["L"] == 1022}
    cc_cv = eff["cross_scale_consistency"]["ClinVar"]
    cv_idx = {k: i for i, k in enumerate(cc_cv["models"])}
    rows_t8 = []
    for mk_t, mk_ref, sc in [
        ("VESM_35M", "VESM_35M", "35M"), ("3D_VESM_35M_Cached3D", "3D_VESM_35M", "35M"),
        ("VESM_150M", "VESM_150M", "150M"), ("3D_VESM_150M_Cached3D", "3D_VESM_150M", "150M"),
        ("VESM_650M", "VESM_650M", "650M"), ("3D_VESM_650M_Cached3D", "3D_VESM_650M", "650M"),
        ("VESM_3B", "VESM_3B", "3B"), ("3D_VESM_3B_Cached3D", "3D_VESM_3B", "3B"),
        ("ProSST_2048", "ProSST_2048", None), ("SaProt_650M", "SaProt_650M", None), ("SaProt_1.3B", "SaProt_1.3B", None),
    ]:
        po = p_map.get(sc, {}) if sc else {}
        is_3d = mk_ref.startswith("3D_VESM")
        bb_m = po.get("Backbone_Params_M", np.nan)
        add_m = po.get("Added_Infer_Params_M", 0.0) if is_3d else 0.0
        tot_m = (bb_m + add_m) if np.isfinite(bb_m) else np.nan
        rt = t_map.get(mk_t, {})
        c_sp = cc_cv["spearman_matrix"][cv_idx[mk_ref]][-1] if mk_ref in cv_idx else np.nan
        rows_t8.append({
            "Model": mk_ref, "Backbone_M": bb_m, "Added_3D_M": add_m,
            "Added_Pct": po.get("Added_Pct", 0.0) if is_3d else 0.0, "Total_Params_M": tot_m,
            "Latency_L1022_BS1_ms": rt.get("ms_per_prot", np.nan),
            "Peak_VRAM_L1022_MB": rt.get("peak_vram_MB", np.nan),
            "ClinVar_Sp_vs_3DVESM3B": c_sp,
            "DMS_Sp": models.get(mk_ref, {}).get("DMS", {}).get("mean_spearman", np.nan),
            "ClinVar_OV": models.get(mk_ref, {}).get("ClinVar", {}).get("overall_auroc", np.nan),
            "BCV_PP": models.get(mk_ref, {}).get("BalancedClinVar", {}).get("per_protein_auroc", np.nan),
        })
    pd.DataFrame(rows_t8).to_csv(tables_dir / "table8_mechanistic_cka_attention_cases_and_efficiency.csv", index=False, float_format="%.5f")

    # ---------------- Table 9 (NEW): Prospective Zero-Overlap ClinVar 2024-2026 & Gold-Star ----------------
    pg = m["prospective_and_goldstar"]["cohorts"]
    pw = m["prospective_and_goldstar"]["paired_wilcoxon_3d_vesm_3b"]
    t9_models = [
        "3D_VESM_3B", "3D_VESM_650M", "3D_VESM_150M", "3D_VESM_35M",
        "AlphaMissense", "VESM_3B", "VESM_650M", "ESMC_6B",
        "Profluent_E1_600M", "AMPLIFY_350M", "ESM2_3B", "SaProt_1.3B",
    ]
    rows_t9 = []
    for sn, md in pg.items():
        for mk in t9_models:
            a = md[mk]["all"]
            mm = md[mk]["matched_am"]
            ac = md[mk]["acmg_svi"]
            w_info = pw.get(sn, {}).get(mk, {})
            rows_t9.append({
                "Cohort": sn,
                "Model": mk,
                "N_Variants": a["n"],
                "N_Pos": a["n_pos"],
                "N_Neg": a["n_neg"],
                "AUROC": a["auroc"],
                "AUPRC": a["auprc"],
                "Rec_at_90Prec": a["recall_at_90prec"],
                "Rec_at_95Prec": a["recall_at_95prec"],
                "FPR_at_90Sens": a["fpr_at_90sens"],
                "PerGene_Mean_AUROC": a["per_gene_mean_auroc"],
                "MatchedAM_AUROC": mm["auroc"],
                "SVI_PP3_Strong_Sens_Pct": ac["pp3_strong_sens_pct"],
                "SVI_BP4_Strong_Spec_Pct": ac["bp4_strong_spec_pct"],
                "SVI_Local_PP3_Strong_Pct": ac["local_pp3_strong_pct"],
                "SVI_Actionable_Pct": ac["actionable_pct"],
                "SVI_Local_VUS_GrayZone_Pct": ac["vus_gray_zone_pct"],
                "Paired_Delta_3B_vs_Model": w_info.get("delta", np.nan),
                "Wilcoxon_p_3B_vs_Model": w_info.get("wilcoxon_p", np.nan),
            })
    pd.DataFrame(rows_t9).to_csv(tables_dir / "table9_prospective_2024_2026_and_goldstar_clinvar.csv", index=False, float_format="%.5f")

    # ---------------- Table 10 (NEW): ClinGen Inheritance, PreMode Mechanisms & TSG Hotspots ----------------
    dm = m["disease_mechanisms"]
    t10_models = [
        "3D_VESM_3B", "3D_VESM_650M", "3D_VESM_150M", "3D_VESM_35M",
        "AlphaMissense", "VESM_3B", "VESM_650M", "ESMC_6B",
        "ESMC_600M", "Profluent_E1_600M", "AMPLIFY_350M", "ESM2_3B",
        "SaProt_1.3B", "ProSST_2048",
    ]
    rows_t10 = []
    # Part A: ClinGen Prospective 2024-2026
    for sn, sd in dm["clingen_prospective_2024_2026"].items():
        for mk in t10_models:
            a = sd[mk]["all"]
            mm = sd[mk]["matched_am"]
            rows_t10.append({
                "Section": "ClinGen_Prospective_2024_2026", "Regime": sn, "Model": mk,
                "N_Variants": a["n"], "N_Groups": a.get("n_dual_genes", np.nan),
                "AUROC": a["auroc"], "AUPRC": a["auprc"],
                "Secondary_Metric_Name": "MatchedAM_AUROC", "Secondary_Metric_Val": mm["auroc"],
            })
    # Part B: PreMode Full-Coverage Functional Mechanism Benchmarks (unsupervised / neural VEP peers)
    for sn, sd in dm["premode_zero_shot"].items():
        for mk in t10_models:
            a = sd[mk]["all"]
            rows_t10.append({
                "Section": "PreMode_ZeroShot_FullCov", "Regime": sn, "Model": mk,
                "N_Variants": a["n"], "N_Groups": np.nan,
                "AUROC": a["auroc"], "AUPRC": a["auprc"],
                "Secondary_Metric_Name": "N_Pos", "Secondary_Metric_Val": a.get("n_pos", np.nan),
            })
    # Part C: PreMode 5-Fold Gene-Disjoint GOF vs LOF Mechanism Probe
    probe = dm["premode_gof_lof_5fold_probe"]
    for pname, pd_val in probe.items():
        rows_t10.append({
            "Section": "PreMode_GOF_vs_LOF_5FoldProbe", "Regime": "GeneDisjoint_GOF_vs_LOF", "Model": pname,
            "N_Variants": pd_val["n"], "N_Groups": pd_val["n_genes"],
            "AUROC": pd_val["auroc"], "AUPRC": pd_val["auprc"],
            "Secondary_Metric_Name": "N_GOF", "Secondary_Metric_Val": pd_val["n_gof"],
        })
    # Part D: CancerHotspots v2 Tumor Suppressor LoF Drivers
    tsg = dm["cancer_hotspots_tsg_lof"]
    for mk in t10_models:
        a = tsg[mk]["all"]
        rows_t10.append({
            "Section": "CancerHotspots_v2", "Regime": "tsg_lof", "Model": mk,
            "N_Variants": a["n"], "N_Groups": a.get("n_dual_genes", np.nan),
            "AUROC": a["auroc"], "AUPRC": a["auprc"],
            "Secondary_Metric_Name": "Rec_at_95Prec", "Secondary_Metric_Val": a.get("recall_at_95prec", np.nan),
        })
    pd.DataFrame(rows_t10).to_csv(tables_dir / "table10_clingen_inheritance_premode_mechanisms_and_tsg_drivers.csv", index=False, float_format="%.5f")

    # ---------------- Table 11 (NEW): Biophysical Stability DDG (MegaScale, FireProt-HF, S669) ----------------
    bp = m["biophysical_ddg_and_ppi"]
    t11_models = [
        "3D_VESM_3B_T2", "3D_VESM_3B", "3D_VESM_650M_T2", "3D_VESM_650M",
        "3D_VESM_150M_T2", "3D_VESM_150M", "3D_VESM_35M_T2", "3D_VESM_35M",
        "VESM_3B", "VESM_650M", "VESM_150M", "VESM_35M",
        "ESM2_3B", "ESM2_650M", "ESM2_150M", "ESM1b_650M", "ESM1v_Ens5",
        "ESMC_6B", "ESMC_600M", "Profluent_E1_600M", "AMPLIFY_350M",
        "SaProt_1.3B", "SaProt_650M", "ProSST_2048",
    ]
    rows_t11 = []
    for bn, key_b in [
        ("MegaScale_Pooled", "megascale_singles"),
        ("MegaScale_DomainMean", "megascale_singles_per_domain"),
        ("FireProt_HF", "fireprot_hf"),
        ("S669", "s669"),
    ]:
        sd = bp[key_b]
        for mk in t11_models:
            d = sd[mk]
            rows_t11.append({
                "Section": "ZeroShot_DDG", "Benchmark": bn, "Model": mk,
                "N": d.get("n", d.get("n_domains", np.nan)),
                "N_Groups": d.get("n_domains", np.nan),
                "Spearman": d.get("spearman", d.get("mean_spearman", np.nan)),
                "Pearson": d.get("pearson", d.get("mean_pearson", np.nan)),
                "RMSE": d.get("rmse", np.nan),
            })
    for bn in ("S669", "FireProt_HF"):
        for mk, d in bp["protein_disjoint_ridge_ddg"][bn].items():
            rows_t11.append({
                "Section": "ProteinDisjoint_5Fold_Ridge", "Benchmark": bn, "Model": mk,
                "N": d["n"], "N_Groups": d["n_groups"],
                "Spearman": d["spearman"], "Pearson": d["pearson"], "RMSE": d["rmse"],
            })
    pd.DataFrame(rows_t11).to_csv(tables_dir / "table11_biophysical_folding_ddg_megascale_fireprot_s669.csv", index=False, float_format="%.5f")

    # ---------------- Table 12 (NEW): SKEMPI v2.0 PPI Binding Affinity & Complex-Disjoint Ridge ----------------
    t12_models = [
        "3D_VESM_3B_T2", "3D_VESM_3B", "3D_VESM_650M_T2", "3D_VESM_650M",
        "3D_VESM_150M_T2", "3D_VESM_150M", "3D_VESM_35M_T2", "3D_VESM_35M",
        "VESM_3B", "VESM_650M", "VESM_150M", "VESM_35M",
        "ESM2_3B", "ESM2_650M", "ESM1b_650M", "ESM1v_Ens5",
        "ESMC_6B", "ESMC_600M", "Profluent_E1_600M", "AMPLIFY_350M",
        "SaProt_1.3B", "SaProt_650M", "ProSST_2048",
    ]
    rows_t12 = []
    for sn, sd in bp["skempi_v2"].items():
        for mk in t12_models:
            d = sd[mk]
            rows_t12.append({
                "Section": "ZeroShot_SKEMPI2", "Subset": sn, "Model": mk,
                "N": d["n"], "N_Groups": np.nan,
                "Spearman": d["spearman"], "Pearson": d["pearson"], "RMSE": d.get("rmse", np.nan),
            })
    for mk, d in bp["skempi_complex_disjoint_ridge"].items():
        rows_t12.append({
            "Section": "ComplexDisjoint_5Fold_Ridge", "Subset": "singles_308_complexes", "Model": mk,
            "N": d["n"], "N_Groups": d["n_groups"],
            "Spearman": d["spearman"], "Pearson": d["pearson"], "RMSE": d["rmse"],
        })
    pd.DataFrame(rows_t12).to_csv(tables_dir / "table12_ppi_binding_skempi2_interface_zones_and_generalization.csv", index=False, float_format="%.5f")



def save_fig(fig, figs_dir: Path, stem: str) -> None:
    figs_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figs_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(figs_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig1(m: dict, tables_dir: Path, figs_dir: Path) -> None:
    models = m["exp1_sota_all"]
    pareto = m["exp1_pareto_27"]
    comp = m["multiscale_summary"]["improvements"]
    t4 = pd.read_csv(tables_dir / "table4_dms_sota_regimes_and_backbone_lifts.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.7))

    # Panel A: 27-Model Sequence-Structure Pareto Frontier
    ax = axes[0, 0]
    fams = [
        ("ESM-2 (35M..3B)", ["ESM2_35M", "ESM2_150M", "ESM2_650M", "ESM2_3B"], "#7F8C8D", "o", "--"),
        ("VESM (35M..3B)", ["VESM_35M", "VESM_150M", "VESM_650M", "VESM_3B"], "#1F77B4", "s", "-."),
        ("3D-VESM (Ours)", ["3D_VESM_35M", "3D_VESM_150M", "3D_VESM_650M", "3D_VESM_3B"], "#D62728", "*", "-"),
    ]
    off_map = {
        "ESM2_35M": (6, -3), "ESM2_150M": (6, -7), "ESM2_650M": (-38, -3), "ESM2_3B": (6, -11),
        "VESM_35M": (6, -9), "VESM_150M": (6, -7), "VESM_650M": (7, -9), "VESM_3B": (7, 2),
        "3D_VESM_35M": (-30, 8), "3D_VESM_150M": (6, -13), "3D_VESM_650M": (-22, 10), "3D_VESM_3B": (7, 1),
    }
    for lbl, keys, col, mk, ls in fams:
        xs = [models[k]["BalancedClinVar"]["per_protein_auroc"] for k in keys]
        ys = [models[k]["DMS"]["mean_spearman"] for k in keys]
        ax.plot(xs, ys, marker=mk, linestyle=ls, color=col, linewidth=2.2 if "3D" in lbl else 1.5,
                markersize=11 if mk == "*" else 6.0, label=lbl, zorder=5 if "3D" in lbl else 3)
        for k, x, y in zip(keys, xs, ys):
            ax.annotate(k.split("_")[-1], (x, y), xytext=off_map[k], textcoords="offset points",
                        fontsize=7.3, color=col, fontweight="bold" if "3D" in k else "normal",
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.6) if "3D" in k else None)

    singles = [
        ("ESMC-6B (6.35B)", "ESMC_6B", "#1A5276", "v", (-36, -13)),
        ("E1-600M", "Profluent_E1_600M", "#B7950B", "h", (-14, 9)),
        ("AMPLIFY-350M", "AMPLIFY_350M", "#A04000", "d", (6, -5)),
        ("ProSST-2048", "ProSST_2048", "#2CA02C", "^", (5, -3)),
        ("SaProt-1.3B", "SaProt_1.3B", "#9467BD", "D", (-58, -5)),
        ("VespaG", "VespaG", "#8C564B", "P", (-43, -5)),
        ("ESM1b-650M", "ESM1b_650M", "#16A085", "p", (5, 2)),
        ("ESM1v-Ens5", "ESM1v_Ens5", "#D35400", "8", (-56, -12)),
        ("ESMC-600M", "ESMC_600M", "#17BECF", "v", (5, -5)),
        ("VESM3-1.4B", "VESM3_1.4B", "#FF7F0E", "X", (-30, 8)),
    ]
    for lbl, k, col, mk, soff in singles:
        x, y = models[k]["BalancedClinVar"]["per_protein_auroc"], models[k]["DMS"]["mean_spearman"]
        ax.scatter([x], [y], color=col, marker=mk, s=62 if k == "ESMC_6B" else 50, zorder=4, label=lbl, edgecolors="white", linewidths=0.4)
        ax.annotate(lbl, (x, y), xytext=soff, textcoords="offset points", fontsize=6.9, color=col,
                    fontweight="bold" if k == "ESMC_6B" else "normal")

    ax.set_xlim(0.725, 0.946)
    ax.set_ylim(0.320, 0.534)
    ax.set_xlabel("Balanced ClinVar Per-Protein AUROC (Clinical Pathogenicity)")
    ax.set_ylabel("ProteinGym DMS Mean Spearman ρ (217 Assays)")
    ax.set_title("A. Dissolving the 27-Model Sequence–Structure Pareto Frontier")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", ncol=2, fontsize=6.4, frameon=True, framealpha=0.92)

    # Panel B: Multi-Scale Consistent Gains Over Same-Scale VESM
    ax = axes[0, 1]
    scales = ["35M", "150M", "650M", "3B"]
    xp = np.arange(len(scales))
    w = 0.19
    series = [
        ([comp[s]["DMS_spearman"]["rel_pct"] for s in scales], "DMS Spearman Rel. Gain (%)", "#D62728"),
        ([comp[s]["ClinVar_overall"]["err_red_pct"] for s in scales], "ClinVar OV Error Red. (%)", "#1F77B4"),
        ([comp[s]["BalancedClinVar_per_protein"]["err_red_pct"] for s in scales], "BalClinVar PP Error Red. (%)", "#2CA02C"),
        ([100.0 * (models[f"3D_VESM_{s}"]["ClinVar"]["recall_at_95prec"] - models[f"VESM_{s}"]["ClinVar"]["recall_at_95prec"]) for s in scales], "ClinVar Rec@95%Prec (+pp)", "#FF7F0E"),
    ]
    for ib, (vals, name, col) in enumerate(series):
        bars = ax.bar(xp + (ib - 1.5) * w, vals, width=w, color=col, alpha=0.9, label=name)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, h + 0.3, f"+{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.axhline(3.0, color="black", linestyle="--", lw=1.0, alpha=0.55, label="3% Target Reference")
    ax.set_xticks(xp)
    ax.set_xticklabels(scales)
    ax.set_ylim(0, 23.0)
    ax.set_ylabel("Improvement over Same-Scale Official VESM (%)")
    ax.set_title("B. Simultaneous Multi-Scale Breakthrough (35M..3B)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel C: Joint Sequence-Structure Harmonic Score (H-VEP) & 70x–157x Compression
    ax = axes[1, 0]
    rank_ms = [
        ("3D_VESM_650M", "3D-VESM 650M", "#D62728"),
        ("3D_VESM_3B", "3D-VESM 3B", "#C0392B"),
        ("3D_VESM_150M", "3D-VESM 150M", "#E67E22"),
        ("3D_VESM_35M", "3D-VESM 35M (40M)", "#F39C12"),
        ("VESM_3B", "VESM 3B (2.8B)", "#1F77B4"),
        ("VESM_650M", "VESM 650M", "#3498DB"),
        ("VESM3_1.4B", "VESM3 1.4B", "#5DADE2"),
        ("ESMC_6B", "ESMC-6B (6.35B)", "#1A5276"),
        ("SaProt_1.3B", "SaProt 1.3B", "#9467BD"),
        ("VespaG", "VespaG", "#8C564B"),
        ("ESMC_600M", "ESMC 600M", "#17BECF"),
        ("Profluent_E1_600M", "Profluent E1-600M", "#B7950B"),
        ("ESM1b_650M", "ESM1b 650M", "#16A085"),
        ("AMPLIFY_350M", "AMPLIFY-350M", "#A04000"),
        ("ProSST_2048", "ProSST-2048", "#2CA02C"),
    ]
    yr = np.arange(len(rank_ms))[::-1]
    hvals = [pareto[k]["h_vep"] for k, _, _ in rank_ms]
    cols_c = [c for _, _, c in rank_ms]
    ax.barh(yr, hvals, color=cols_c, alpha=0.9, height=0.68)
    for y_i, (k, _, _) in zip(yr, rank_ms):
        hv = pareto[k]["h_vep"]
        dom = pareto[k]["pareto_dominates_count"]
        ax.text(hv + 0.0012, y_i, f"{hv:.4f}  (Dom {dom}/26)" if ("3D" in k or k == "ESMC_6B") else f"{hv:.4f}",
                va="center", ha="left", fontsize=7.0, fontweight="bold" if "3D" in k else "normal")
    ax.set_yticks(yr)
    ax.set_yticklabels([l for _, l, _ in rank_ms], fontsize=7.5)
    ax.set_xlim(0.78, 0.913)
    ax.set_xlabel("Joint Sequence–Structure Harmonic Score (H-VEP) ↑")
    ax.set_title("C. Formal 27-Model Dominance & 70×–157× Scale Compression")
    ax.grid(True, axis="x", linestyle=":", alpha=0.4)

    # Panel D: Cross-Family #1 Regimes across ProteinGym DMS
    ax = axes[1, 1]
    cf1 = t4[t4["Section"] == "CrossFamily_#1"]
    pick_regs = [
        ("Taxon:Human", "Human\n(n=96)"),
        ("Taxon:Virus", "Virus\n(n=31)"),
        ("MSA_Depth:Low", "Low MSA\n(n=36)"),
        ("MSA_Depth:Medium", "Med MSA\n(n=109)"),
        ("Selection_Type:Activity", "Activity\n(n=43)"),
        ("Selection_Type:OrganismalFitness", "Org.Fit.\n(n=77)"),
    ]
    cf_map = cf1.set_index("Regime")
    comp_d = [
        ("VESM_3B", "VESM-3B", "#1F77B4"),
        ("ESMC_6B", "ESMC-6B", "#1A5276"),
        ("Profluent_E1_600M", "E1-600M", "#B7950B"),
        ("SaProt_1.3B", "SaProt-1.3B", "#9467BD"),
        ("3D_VESM_650M", "3D-VESM 650M", "#E74C3C"),
        ("3D_VESM_3B", "3D-VESM 3B", "#900C3F"),
    ]
    xd = np.arange(len(pick_regs))
    wd = 0.13
    for mi, (mk, ml, col) in enumerate(comp_d):
        vals = [cf_map.loc[rk, mk] for rk, _ in pick_regs]
        ax.bar(xd + (mi - 2.5) * wd, vals, width=wd, color=col, label=ml)
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in pick_regs], fontsize=7.6)
    ax.set_ylim(0.22, 0.58)
    ax.set_ylabel("Mean Spearman ρ")
    ax.set_title("D. ProteinGym DMS Regimes Where 3D-VESM Ranks Outright #1")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=3, fontsize=7.0, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, figs_dir, "fig1_sota_pareto_and_multiscale_dominance")



def plot_fig2(m: dict, tables_dir: Path, figs_dir: Path) -> None:
    t2 = pd.read_csv(tables_dir / "table2_matched_alphamissense_and_acmg_yield.csv").set_index("Model")
    ext = m["exp7_external_cohorts"]
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.6))

    ax = axes[0, 0]
    cats_a = [
        ("CV AUROC\n(54,106)", "CV_Matched_OV_AUROC"), ("CV AUPRC\n(54,106)", "CV_Matched_OV_AUPRC"),
        ("CV Rec@95P\n(54,106)", "CV_Matched_Rec95P"), ("BCV AUROC\n(27,468)", "BCV_OV_AUROC"),
        ("BCV AUPRC\n(27,468)", "BCV_OV_AUPRC"), ("BCV Rec@95P\n(27,468)", "BCV_Rec95P"),
        ("Human DMS ρ\n(n=91)", "Human_DMS91_Spearman"),
    ]
    ms_a = [("VESM_3B", "VESM-3B", "#1F77B4"), ("AlphaMissense", "AlphaMissense", "#555555"), ("3D_VESM_650M", "3D-VESM 650M", "#FF5733"), ("3D_VESM_3B", "3D-VESM 3B", "#C0392B")]
    xa = np.arange(len(cats_a))
    for mi, (mk, ml, col) in enumerate(ms_a):
        ax.bar(xa + (mi - 1.5) * 0.19, [t2.loc[mk, ck] for _, ck in cats_a], width=0.19, color=col, label=ml)
    ax.set_xticks(xa)
    ax.set_xticklabels([l for l, _ in cats_a], fontsize=7.6)
    ax.set_ylim(0.40, 1.05)
    ax.set_ylabel("Matched Human Score")
    ax.set_title("A. Matched Human Variant Head-to-Head vs AlphaMissense")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=4, fontsize=7.2, frameon=True, framealpha=0.92)

    ax = axes[0, 1]
    ms_b = [("ESM2_3B", "ESM2-3B", "#7F8C8D"), ("ESM1b_650M", "ESM1b", "#16A085"), ("ProSST_2048", "ProSST", "#2CA02C"), ("VESM_3B", "VESM-3B", "#1F77B4"), ("AlphaMissense", "AlphaMissense", "#555555"), ("3D_VESM_650M", "3D-VESM 650M", "#FF5733"), ("3D_VESM_3B", "3D-VESM 3B", "#C0392B")]
    cats_b = [
        ("PP3 Strong\nYield (% ↑)", "ACMG_CV_PP3_Strong_Pct"), ("Total Strong\nYield (% ↑)", "ACMG_CV_TotalStrong_Pct"),
        ("Actionable\nMod+ (% ↑)", "ACMG_CV_ModPlus_Pct"), ("Ambiguous VUS\nGray-Zone (% ↓)", "ACMG_CV_VUS_GrayZone_Pct"),
    ]
    xb = np.arange(len(cats_b))
    for mi, (mk, ml, col) in enumerate(ms_b):
        ax.bar(xb + (mi - 3.0) * 0.115, [t2.loc[mk, ck] for _, ck in cats_b], width=0.115, color=col, label=ml)
    ax.set_xticks(xb)
    ax.set_xticklabels([l for l, _ in cats_b], fontsize=8.0)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Clinical Variants (%)")
    ax.set_title("B. ClinGen SVI / ACMG-AMP Evidence Yield (ClinVar AM-Matched)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=4, fontsize=6.9, frameon=True, framealpha=0.92)

    ax = axes[1, 0]
    cats_c = [
        ("BCV (ESM2 TZ)\nAUROC", "Twilight_ESM2_BCV_AUROC"), ("BCV (ESM2 TZ)\nRec@90%Prec", "Twilight_ESM2_BCV_Rec90P"),
        ("ClinVar (ESM2 TZ)\nAUROC", "Twilight_ESM2_CV_AUROC"), ("ClinVar (ESM2 TZ)\nAUPRC", "Twilight_ESM2_CV_AUPRC"),
        ("BCV (VESM TZ)\nAUPRC", "Twilight_VESM_BCV_AUPRC"),
    ]
    ms_c = [("ESM2_3B", "ESM2-3B", "#7F8C8D"), ("SaProt_1.3B", "SaProt-1.3B", "#9467BD"), ("VESM_3B", "VESM-3B", "#1F77B4"), ("AlphaMissense", "AlphaMissense", "#555555"), ("3D_VESM_650M", "3D-VESM 650M", "#FF5733"), ("3D_VESM_3B", "3D-VESM 3B", "#C0392B")]
    xc = np.arange(len(cats_c))
    for mi, (mk, ml, col) in enumerate(ms_c):
        ax.bar(xc + (mi - 2.5) * 0.13, [t2.loc[mk, ck] for _, ck in cats_c], width=0.13, color=col, label=ml)
    ax.set_xticks(xc)
    ax.set_xticklabels([l for l, _ in cats_c], fontsize=7.6)
    ax.set_ylim(0.0, 1.06)
    ax.set_ylabel("Score on Sequence-Uncertain Middle-40%")
    ax.set_title("C. Solving Evolutionary-Ambiguous 'Twilight-Zone' Variants")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=3, fontsize=7.2, frameon=True, framealpha=0.92)

    ax = axes[1, 1]
    ms_d = [("ProSST_2048", "ProSST", "#2CA02C"), ("ESM1b_650M", "ESM1b", "#16A085"), ("ESM1v_Ens5", "ESM1v Ens5", "#D35400"), ("SaProt_1.3B", "SaProt 1.3B", "#9467BD"), ("VESM_3B", "VESM 3B", "#1F77B4"), ("AlphaMissense", "AlphaMissense", "#555555"), ("3D_VESM_35M", "3D-VESM 35M", "#F39C12"), ("3D_VESM_3B", "3D-VESM 3B", "#C0392B")]
    cats_d = [
        ("Ext-OMIM Bal.\nPer-Protein AUROC", ext["Ext_OMIM"]["Balanced"]["models"], "per_protein_auroc"),
        ("Ext-OMIM Bal.\nOverall AUROC", ext["Ext_OMIM"]["Balanced"]["models"], "overall_auroc"),
        ("Ext-OMIM Bal.\nOverall AUPRC", ext["Ext_OMIM"]["Balanced"]["models"], "overall_auprc"),
        ("Ext-OMIM All\nPer-Protein AUROC", ext["Ext_OMIM"]["All"]["models"], "per_protein_auroc"),
    ]
    xd = np.arange(len(cats_d))
    for mi, (mk, ml, col) in enumerate(ms_d):
        ax.bar(xd + (mi - 3.5) * 0.098, [md[mk][mkey] for _, md, mkey in cats_d], width=0.098, color=col, label=ml)
    ax.set_xticks(xd)
    ax.set_xticklabels([l for l, _, _ in cats_d], fontsize=7.7)
    ax.set_ylim(0.70, 0.875)
    ax.set_ylabel("Leak-Free External Cohort Score")
    ax.set_title("D. External Non-ClinVar Mendelian Validation (1,935 Dual Genes)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=4, fontsize=6.9, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, figs_dir, "fig2_alphamissense_acmg_and_external_validation")


def plot_fig3(m: dict, figs_dir: Path) -> None:
    hubs = m["exp8_acmg_hubs_active"]["hubs_and_catalytic_shells"]
    sf = m["exp2_struct_func_calib_gnomad"]["structural_and_functional"]["models"]
    cal = m["exp2_struct_func_calib_gnomad"]["calibration"]["models"]
    gn = m["exp2_struct_func_calib_gnomad"]["gnomad_constraint"]["models"]
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.6))

    ax = axes[0, 0]
    degs = [("LR_Deg_0_NoLongRange", "Deg=0\n(n=13.2K)"), ("LR_Deg_1_2", "Deg 1–2\n(n=4.2K)"), ("LR_Deg_3_4", "Deg 3–4\n(n=4.1K)"), ("LR_Hub_ge5", "3D Hubs >=5\n(n=3.5K)")]
    xk = np.arange(len(degs))
    min_y = 1.0
    for mk, ml, col, ls, mrk in [
        ("SaProt_1.3B", "SaProt-1.3B", "#9467BD", ":", "v"),
        ("VESM_3B", "VESM-3B", "#1F77B4", "--", "s"),
        ("3D_VESM_35M", "3D-VESM 35M", "#F39C12", "-.", "o"),
        ("3D_VESM_650M", "3D-VESM 650M", "#FF5733", "-", "^"),
        ("3D_VESM_3B", "3D-VESM 3B", "#C0392B", "-", "*"),
    ]:
        ys = [hubs["BalancedClinVar"][k]["models"][mk]["auroc"] for k, _ in degs]
        min_y = min(min_y, min(ys))
        ax.plot(xk, ys, linestyle=ls, marker=mrk, color=col, linewidth=2.1 if "3D" in mk else 1.6, markersize=10 if mrk == "*" else 6.5, label=ml)
    ax.text(0.03, 0.04, "On 3D Hubs >=5 (n=3,507): 3D-VESM 3B = 0.9247\n> AlphaMissense (0.9195) & VESM-3B (0.9126)", transform=ax.transAxes, fontsize=7.4, bbox=dict(boxstyle="round", facecolor="#FDEDEC", alpha=0.92))
    ax.set_xticks(xk)
    ax.set_xticklabels([l for _, l in degs])
    ax.set_ylim(max(0.84, min_y - 0.008), 0.931)
    ax.set_ylabel("Balanced ClinVar Overall AUROC")
    ax.set_title("A. Long-Range 3D Contact Hubs (|i-j|>=24, <=8Å): Monotonic Gain")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.22), ncol=2, fontsize=7.2, frameon=True, framealpha=0.92)

    ax = axes[0, 1]
    regs_b = [("Buried\nCore", "Regime_Buried_Core"), ("Core\nRadical", "Core_Radical"), ("pLDDT<50\n(IDR)", "pLDDT_lt50"), ("pLDDT\n>=90", "pLDDT_ge90"), ("Trans-\nmembrane", "Transmembrane"), ("Long\n>1022aa", "Length_Long_gt1022")]
    ms_b = [("ESM2_3B", "ESM2-3B", "#7F8C8D"), ("ProSST_2048", "ProSST-2048", "#2CA02C"), ("SaProt_1.3B", "SaProt-1.3B", "#9467BD"), ("VESM_3B", "VESM-3B", "#1F77B4"), ("3D_VESM_650M", "3D-VESM 650M", "#FF5733"), ("3D_VESM_3B", "3D-VESM 3B", "#C0392B")]
    xr = np.arange(len(regs_b))
    for mi, (mk, ml, col) in enumerate(ms_b):
        ax.bar(xr + (mi - 2.5) * 0.13, [sf[mk]["BalancedClinVar"][rk]["overall_auroc"] for _, rk in regs_b], width=0.13, color=col, label=ml)
    ax.set_xticks(xr)
    ax.set_xticklabels([l for l, _ in regs_b], fontsize=7.8)
    ax.set_ylim(0.70, 0.995)
    ax.set_ylabel("Balanced ClinVar Overall AUROC")
    ax.set_title("B. Winning Both Rigid 3D Cores and Unstructured IDR Regions")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=3, fontsize=7.2, frameon=True, framealpha=0.92)

    ax = axes[1, 0]
    cal_pts = [
        ("3D_VESM_650M", "3D-VESM 650M", "#FF5733", "*", (0.125, 0.396), "left"),
        ("3D_VESM_3B", "3D-VESM 3B", "#C0392B", "D", (0.160, 0.406), "left"),
        ("3D_VESM_150M", "3D-VESM 150M", "#E67E22", "o", (0.160, 0.420), "left"),
        ("3D_VESM_35M", "3D-VESM 35M", "#F39C12", "s", (0.160, 0.434), "left"),
        ("AlphaMissense", "AlphaMissense", "#555555", "X", (0.118, 0.472), "left"),
        ("VESM_3B", "VESM 3B", "#1F77B4", "D", (0.160, 0.448), "left"),
        ("VESM_650M", "VESM 650M", "#3498DB", "o", (0.160, 0.462), "left"),
        ("VESM_35M", "VESM 35M", "#5DADE2", "s", (0.155, 0.486), "left"),
        ("VespaG", "VespaG", "#8C564B", "P", (0.166, 0.560), "right"),
        ("ProSST_2048", "ProSST-2048", "#2CA02C", "^", (0.198, 0.652), "right"),
    ]
    for mk, ml, col, mrk, tpos, ha_mode in cal_pts:
        x = cal[mk]["BalancedClinVar_cal"]["brier"]
        y = cal[mk]["BalancedClinVar_cal"]["nll"]
        ax.scatter([x], [y], color=col, marker=mrk, s=115 if mrk == "*" else 65, zorder=4 if "3D" in mk else 3)
        ax.annotate(ml, (x, y), xytext=tpos, textcoords="data", ha=ha_mode, va="center", fontsize=7.4, color=col, fontweight="bold" if "3D" in mk else "normal", arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.65))
    ax.set_xlim(0.116, 0.232)
    ax.set_ylim(0.390, 0.675)
    ax.set_xlabel("Out-of-Sample Brier Score ↓")
    ax.set_ylabel("Out-of-Sample Negative Log-Likelihood (NLL) ↓")
    ax.set_title("C. Out-of-Sample Clinical Probability Calibration (Disjoint clin_val)")
    ax.grid(True, linestyle=":", alpha=0.45)

    ax = axes[1, 1]
    gn_regs = [("High pLI >= 0.9", "gnomAD_HighConstraint_pLI_ge0.9"), ("Mis Z >= 3.09", "gnomAD_ConstrainedMissense_Z_ge3.09"), ("Unconstrained\npLI < 0.1", "gnomAD_Unconstrained_pLI_lt0.1")]
    gn_ms = [("ESM2_3B", "ESM2-3B", "#7F8C8D"), ("ProSST_2048", "ProSST-2048", "#2CA02C"), ("SaProt_1.3B", "SaProt-1.3B", "#9467BD"), ("VESM_3B", "VESM-3B", "#1F77B4"), ("3D_VESM_35M", "3D-VESM 35M", "#F39C12"), ("3D_VESM_3B", "3D-VESM 3B", "#C0392B")]
    xg = np.arange(len(gn_regs))
    for mi, (mk, ml, col) in enumerate(gn_ms):
        ax.bar(xg + (mi - 2.5) * 0.13, [sf[mk]["BalancedClinVar"][rk]["overall_auroc"] for _, rk in gn_regs], width=0.13, color=col, label=ml)
    txt_gn = (
        f"Zero-Shot gnomAD Gene Alignment (n=2,219):\n"
        f"  pLI: 3D-VESM-35M r={gn['3D_VESM_35M']['rho_mean_vs_pLI']:.3f} vs VESM-3B {gn['VESM_3B']['rho_mean_vs_pLI']:.3f}\n"
        f"  F_severe vs MisZ: 3D-35M r={gn['3D_VESM_35M']['rho_fsevere_vs_mis_z']:.3f} vs VESM-3B {gn['VESM_3B']['rho_fsevere_vs_mis_z']:.3f}\n"
        f"  -mis_oe: 3D-35M r={gn['3D_VESM_35M']['rho_mean_vs_neg_mis_oe']:.3f} vs ProSST {gn['ProSST_2048']['rho_mean_vs_neg_mis_oe']:.3f}"
    )
    ax.text(0.46, 0.975, txt_gn, transform=ax.transAxes, va="top", fontsize=6.7, bbox=dict(boxstyle="round", facecolor="#F8F9F9", alpha=0.94))
    ax.set_xticks(xg)
    ax.set_xticklabels([l for l, _ in gn_regs])
    ax.set_ylim(0.75, 1.075)
    ax.set_ylabel("Balanced ClinVar Overall AUROC")
    ax.set_title("D. gnomAD v4.1 Constraint Tiers & Unsupervised Population Alignment")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.985), ncol=2, fontsize=6.9, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, figs_dir, "fig3_3dhubs_catalytic_microenv_and_calibration")


def plot_fig4(m: dict, figs_dir: Path) -> None:
    pa = m["exp3_ablations_robustness"]["part_a"]
    pb = m["exp3_ablations_robustness"]["part_b"]["matched_2ep_single_factor"]
    models = m["exp1_sota_all"]
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.6))

    ax = axes[0, 0]
    terms = ["T0_y_seq", "T1_plus_seqz", "T2_plus_3d_llr", "T3_plus_aa_res", "T4_plus_eta"]
    tlbls = ["T0\ny_seq", "T1\n+z_seq", "T2\n+3D LLR", "T3\n+DeltaAA", "T4\n+eta_i"]
    xt = np.arange(len(terms))
    h_3b = [3.0 / (1.0 / pa["geocalib_dissection"]["3B"][t]["DMS"]["mean_bin_auroc"] + 1.0 / pa["geocalib_dissection"]["3B"][t]["ClinVar"]["overall_auroc"] + 1.0 / pa["geocalib_dissection"]["3B"][t]["BalancedClinVar"]["per_protein_auroc"]) for t in terms]
    h_650 = [3.0 / (1.0 / pa["geocalib_dissection"]["650M"][t]["DMS"]["mean_bin_auroc"] + 1.0 / pa["geocalib_dissection"]["650M"][t]["ClinVar"]["overall_auroc"] + 1.0 / pa["geocalib_dissection"]["650M"][t]["BalancedClinVar"]["per_protein_auroc"]) for t in terms]
    ax2 = ax.twinx()
    l1, = ax.plot(xt, [pa["geocalib_dissection"]["3B"][t]["ClinVar"]["overall_auroc"] for t in terms], "^-", color="#1F77B4", lw=2.0, label="3B ClinVar OV (left)")
    l2, = ax.plot(xt, [pa["geocalib_dissection"]["3B"][t]["BalancedClinVar"]["per_protein_auroc"] for t in terms], "D--", color="#2CA02C", lw=1.8, label="3B BalCV PP (left)")
    l3, = ax2.plot(xt, h_3b, "o-", color="#C0392B", lw=2.2, label="3B Joint H-VEP (right)")
    l4, = ax2.plot(xt, h_650, "s--", color="#F39C12", lw=1.8, label="650M Joint H-VEP (right)")
    ax.annotate("T2 DMS-Specialist Peak:\n3B ρ = 0.5217 | 650M ρ = 0.5176", xy=(2, 0.94497), xytext=(1.55, 0.928), fontsize=7.4, bbox=dict(boxstyle="round", facecolor="#FDEDEC", alpha=0.92), arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.0))
    ax.set_xticks(xt)
    ax.set_xticklabels(tlbls)
    ax.set_ylim(0.912, 0.950)
    ax.set_ylabel("Clinical AUROC")
    ax2.set_ylabel("Joint H-VEP Score")
    ax2.spines["top"].set_visible(False)
    ax.set_title("A. GeoCalibHead Progressive Dissection & Specialist Modes")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(handles=[l1, l2, l3, l4], loc="lower right", frameon=True, framealpha=0.92)

    ax = axes[0, 1]
    ab_arms = [
        ("VESM 650M\nBaseline", models["VESM_650M"]["DMS"]["mean_spearman"], models["VESM_650M"]["ClinVar"]["overall_auroc"], models["VESM_650M"]["BalancedClinVar"]["per_protein_auroc"]),
        ("No 3D Graph\n(k=0 Self)", pa["knn_and_noise_sweep"]["650M"]["k0_self_only"]["DMS"]["mean_spearman"], np.nan, pa["knn_and_noise_sweep"]["650M"]["k0_self_only"]["BalancedClinVar"]["per_protein_auroc"]),
        ("No SE(3)\nAdapters", pb["no_adapters"]["DMS"]["mean_spearman"], pb["no_adapters"]["ClinVar"]["overall_auroc"], pb["no_adapters"]["BalancedClinVar"]["per_protein_auroc"]),
        ("Single Exp.\n(SaProt Only)", pb["single_saprot650"]["DMS"]["mean_spearman"], pb["single_saprot650"]["ClinVar"]["overall_auroc"], pb["single_saprot650"]["BalancedClinVar"]["per_protein_auroc"]),
        ("Full 3D-VESM\n650M", models["3D_VESM_650M"]["DMS"]["mean_spearman"], models["3D_VESM_650M"]["ClinVar"]["overall_auroc"], models["3D_VESM_650M"]["BalancedClinVar"]["per_protein_auroc"]),
    ]
    xb = np.arange(len(ab_arms))
    ax.bar(xb - 0.25, [r[1] for r in ab_arms], width=0.25, color="#D62728", label="DMS Spearman ρ")
    ax.bar(xb, [r[2] if np.isfinite(r[2]) else 0.0 for r in ab_arms], width=0.25, color="#1F77B4", label="ClinVar OV AUROC")
    ax.bar(xb + 0.25, [r[3] for r in ab_arms], width=0.25, color="#2CA02C", label="BalCV PP AUROC")
    ax.text(1, 0.46, "k=0\nN/A", ha="center", va="bottom", fontsize=6.8, color="#1F77B4")
    ax.set_xticks(xb)
    ax.set_xticklabels([r[0] for r in ab_arms], fontsize=7.6)
    ax.set_ylim(0.45, 1.04)
    ax.set_ylabel("Benchmark Score")
    ax.set_title("B. Component & Structural-Graph Necessity (650M)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=3, fontsize=7.4, frameon=True, framealpha=0.92)

    ax = axes[1, 0]
    zc_arms = [
        ("VESM 650M\nBaseline", models["VESM_650M"]["DMS"]["mean_spearman"], models["VESM_650M"]["ClinVar"]["overall_auroc"], models["VESM_650M"]["BalancedClinVar"]["overall_auroc"], models["VESM_650M"]["BalancedClinVar"]["per_protein_auroc"]),
        ("Zero-Clin Student\n(0 Clinical Labels)", pb["no_clin_rank"]["DMS"]["mean_spearman"], pb["no_clin_rank"]["ClinVar"]["overall_auroc"], pb["no_clin_rank"]["BalancedClinVar"]["overall_auroc"], pb["no_clin_rank"]["BalancedClinVar"]["per_protein_auroc"]),
        ("Ctrl Full\n(2-ep Paired)", pb["ctrl_full_2ep"]["DMS"]["mean_spearman"], pb["ctrl_full_2ep"]["ClinVar"]["overall_auroc"], pb["ctrl_full_2ep"]["BalancedClinVar"]["overall_auroc"], pb["ctrl_full_2ep"]["BalancedClinVar"]["per_protein_auroc"]),
        ("3D-VESM 650M\nFull Cascade", models["3D_VESM_650M"]["DMS"]["mean_spearman"], models["3D_VESM_650M"]["ClinVar"]["overall_auroc"], models["3D_VESM_650M"]["BalancedClinVar"]["overall_auroc"], models["3D_VESM_650M"]["BalancedClinVar"]["per_protein_auroc"]),
    ]
    xc = np.arange(len(zc_arms))
    for mi, (idx_c, lbl, col) in enumerate([(1, "DMS ρ", "#D62728"), (2, "ClinVar OV", "#1F77B4"), (3, "BalCV OV", "#17BECF"), (4, "BalCV PP", "#2CA02C")]):
        bs = ax.bar(xc + (mi - 1.5) * 0.19, [r[idx_c] for r in zc_arms], width=0.19, color=col, label=lbl)
        for b in bs:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=6.2, rotation=60)
    ax.set_xticks(xc)
    ax.set_xticklabels([r[0] for r in zc_arms], fontsize=7.6)
    ax.set_ylim(0.45, 1.095)
    ax.set_ylabel("Benchmark Score")
    ax.set_title("C. Unsupervised 3D Distillation Generalizes With Zero Clinical Labels")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=4, fontsize=7.2, frameon=True, framealpha=0.92)

    ax = axes[1, 1]
    sigmas = [("0.0", "full_k16"), ("0.5", "noise_0.5A"), ("1.0", "noise_1.0A"), ("2.0", "noise_2.0A"), ("3.0", "noise_3.0A"), ("5.0", "noise_5.0A")]
    xs = np.arange(len(sigmas))
    l1, = ax.plot(xs, [pa["knn_and_noise_sweep"]["3B"][k]["DMS"]["mean_spearman"] for _, k in sigmas], "o-", color="#C0392B", lw=2.1, label="3B DMS ρ (left)")
    l2, = ax.plot(xs, [pa["knn_and_noise_sweep"]["650M"][k]["DMS"]["mean_spearman"] for _, k in sigmas], "s--", color="#FF7F0E", lw=1.9, label="650M DMS ρ (left)")
    axr = ax.twinx()
    l3, = axr.plot(xs, [pa["knn_and_noise_sweep"]["3B"][k]["BalancedClinVar"]["per_protein_auroc"] for _, k in sigmas], "^-", color="#1F77B4", lw=2.1, label="3B BCV PP AUROC (right)")
    ax.set_ylim(0.505, 0.520)
    axr.set_ylim(0.918, 0.930)
    axr.spines["top"].set_visible(False)
    ep = pa["experimental_pdb_consistency"]
    txt_exp = (
        f"RCSB Experimental Crystal/Cryo-EM PDB vs AF2 (n={ep['n_matched_proteins']} prots, {ep['n_matched_variants']} vars):\n"
        f"  650M: r_s={ep['models']['650M']['score_spearman_af2_vs_exp']:.5f} | AF2={ep['models']['650M']['af2_overall_auroc']:.4f} vs ExpPDB={ep['models']['650M']['exp_pdb_overall_auroc']:.4f}\n"
        f"  3B  : r_s={ep['models']['3B']['score_spearman_af2_vs_exp']:.5f} | AF2={ep['models']['3B']['af2_overall_auroc']:.4f} vs ExpPDB={ep['models']['3B']['exp_pdb_overall_auroc']:.4f}"
    )
    ax.text(0.03, 0.05, txt_exp, transform=ax.transAxes, fontsize=7.2, bbox=dict(boxstyle="round", facecolor="#EBF5FB", alpha=0.92))
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{s}Å" for s, _ in sigmas])
    ax.set_xlabel("Gaussian 3D Cα Coordinate Perturbation σ (Å)")
    ax.set_ylabel("DMS Mean Spearman ρ")
    axr.set_ylabel("BalancedClinVar PP AUROC")
    ax.set_title("D. 3D Coordinate Noise Immunity & Experimental Crystal PDB Check")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(handles=[l1, l2, l3], loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, figs_dir, "fig4_ablations_zero_clin_and_crystal_pdb")


def plot_fig5(m: dict, figs_dir: Path) -> None:
    sup = m["exp4_supervised_fewshot"]["models"]
    pt4 = m["exp4_supervised_fewshot"]["paired_tests"]
    ae = m["exp8_acmg_hubs_active"]["active_evolution_175"]["models"]
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.6))

    ax = axes[0, 0]
    scales = ["35M", "150M", "650M", "3B"]
    xp = np.arange(len(scales))
    ax.bar(xp - 0.24, [sup[f"ESM2_{s}"]["rep+llr"]["mod5_pos_sp"] for s in scales], width=0.24, color="#7F8C8D", label="ESM-2 Mod5")
    ax.bar(xp, [sup[f"VESM_{s}"]["rep+llr"]["mod5_pos_sp"] for s in scales], width=0.24, color="#1F77B4", label="VESM Mod5")
    b3 = ax.bar(xp + 0.24, [sup[f"3D_VESM_{s}"]["rep+llr"]["mod5_pos_sp"] for s in scales], width=0.24, color="#C0392B", label="3D-VESM Mod5")
    ax.plot(xp, [sup[f"3D_VESM_{s}"]["rep+llr"]["contig_pos_sp"] for s in scales], "*-", color="#F39C12", lw=2.0, ms=9, label="3D-VESM Contiguous")
    ax.plot(xp, [sup[f"VESM_{s}"]["rep+llr"]["contig_pos_sp"] for s in scales], "s--", color="#2980B9", lw=1.6, ms=5, label="VESM Contiguous")
    for b in b3:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#C0392B")
    ax.set_xticks(xp)
    ax.set_xticklabels(scales)
    ax.set_ylim(0.38, 0.69)
    ax.set_ylabel("Unseen-Position Test Spearman ρ")
    ax.set_title("A. Unseen-Position Extrapolation Across 175 DMS Assays")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", ncol=2, fontsize=7.1, frameon=True, framealpha=0.92)

    ax = axes[0, 1]
    w_series = [
        ("Mod5 (rep_only)", [100 * pt4[f"3D_VESM_{s}"]["rep_only"]["mod5_pos_sp"]["win_rate"] for s in scales], "#3498DB"),
        ("Contig (rep_only)", [100 * pt4[f"3D_VESM_{s}"]["rep_only"]["contig_pos_sp"]["win_rate"] for s in scales], "#9B59B6"),
        ("Mod5 (rep+llr)", [100 * pt4[f"3D_VESM_{s}"]["rep+llr"]["mod5_pos_sp"]["win_rate"] for s in scales], "#E74C3C"),
        ("Contig (rep+llr)", [100 * pt4[f"3D_VESM_{s}"]["rep+llr"]["contig_pos_sp"]["win_rate"] for s in scales], "#E67E22"),
    ]
    for ib, (lbl, vals, col) in enumerate(w_series):
        bs = ax.bar(xp + (ib - 1.5) * 0.19, vals, width=0.19, color=col, label=lbl)
        for b in bs:
            ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.7, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=6.6)
    ax.axhline(50.0, color="black", linestyle="--", lw=1.0, alpha=0.6, label="50% Parity")
    ax.set_xticks(xp)
    ax.set_xticklabels(scales)
    ax.set_ylim(45, 98)
    ax.set_ylabel("Paired Assay Win Rate vs VESM (%)")
    ax.set_title("B. Statistical Assay Win Rates (p <= 1.1e-19 Everywhere)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=3, fontsize=7.0, frameon=True, framealpha=0.92)

    ax = axes[1, 0]
    budgets = ["24", "48", "96", "192", "384"]
    xb = [24, 48, 96, 192, 384]
    for mk, lbl, col, ls, mrk in [
        ("VESM_35M", "VESM 35M", "#5DADE2", "--", "s"),
        ("ESM2_3B", "ESM-2 3B", "#7F8C8D", ":", "^"),
        ("VESM_3B", "VESM 3B", "#1F77B4", "-", "D"),
        ("3D_VESM_35M", "3D-VESM 35M", "#F39C12", "-.", "o"),
        ("3D_VESM_650M", "3D-VESM 650M", "#FF5733", "-", "^"),
        ("3D_VESM_3B", "3D-VESM 3B", "#C0392B", "-", "*"),
    ]:
        ax.plot(xb, [sup[mk]["rep+llr"]["fewshot"][b]["spearman"] for b in budgets], linestyle=ls, marker=mrk, color=col, lw=2.1 if "3D" in mk else 1.5, ms=8 if mrk == "*" else 5.5, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xb)
    ax.set_xticklabels(budgets)
    ax.set_xlabel("Labeled Wet-Lab Mutants N (Log2 Scale, 175 Assays)")
    ax.set_ylabel("Held-Out Test Spearman ρ")
    ax.set_title("C. Wet-Lab Few-Shot Curves (3D-VESM 35M > ESM2/VESM-3B)")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    ax = axes[1, 1]
    rounds = ["R1_24", "R2_48", "R3_72"]
    r_x = np.arange(len(rounds))
    ax2 = ax.twinx()
    l1, = ax.plot(r_x, [100 * ae["VESM_3B"]["rep+llr"][r]["recall"] for r in rounds], "s--", color="#1F77B4", lw=1.8, label="VESM 3B Top-1% Rec (left)")
    l2, = ax.plot(r_x, [100 * ae["3D_VESM_3B"]["rep+llr"][r]["recall"] for r in rounds], "*-", color="#C0392B", lw=2.2, ms=9, label="3D-VESM 3B Top-1% Rec (left)")
    l3, = ax.plot(r_x, [100 * ae["3D_VESM_35M"]["rep+llr"][r]["recall"] for r in rounds], "o-.", color="#F39C12", lw=1.9, label="3D-VESM 35M Top-1% Rec (left)")
    l4, = ax2.plot(r_x, [ae["ESM2_3B"]["rep+llr"][r]["mean_z"] for r in rounds], "^:", color="#7F8C8D", lw=1.7, label="ESM2 3B MeanZ (right)")
    l5, = ax2.plot(r_x, [ae["3D_VESM_3B"]["rep+llr"][r]["mean_z"] for r in rounds], "D-", color="#2CA02C", lw=2.0, label="3D-VESM 3B MeanZ (right)")
    ax.set_xticks(r_x)
    ax.set_xticklabels(["Round 1\n(24 Mutants)", "Round 2\n(48 Mutants)", "Round 3\n(72 Mutants)"])
    ax.set_ylabel("Unseen-Position Top-1% Beneficial Hit Recall (%)")
    ax2.set_ylabel("Mean Acquired Fitness Z-Score")
    ax2.spines["top"].set_visible(False)
    ax.set_title("D. 3-Round Active Evolution Screening Campaign (175 Assays)")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(handles=[l1, l2, l3, l4, l5], loc="upper left", fontsize=7.0, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, figs_dir, "fig5_supervised_extrapolation_and_active_evolution")


def plot_fig6(m: dict, figs_dir: Path) -> None:
    ip = m["exp5_interpretability_cases"]
    eff = m["exp5_efficiency"]
    models = m["exp1_sota_all"]
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.6))

    ax = axes[0, 0]
    layers = sorted([int(k) for k in ip["layerwise_cka"].keys()])
    ax2 = ax.twinx()
    l1, = ax.plot(layers, [ip["layerwise_cka"][str(l)]["cka_3dvesm_vs_vesm"] for l in layers], "o-", color="#1F77B4", lw=2.0, label="CKA(3D-VESM, VESM-3B) [left]")
    l2, = ax2.plot(layers, [ip["layerwise_cka"][str(l)]["cka_3dvesm_vs_s3d"] for l in layers], "^-", color="#D62728", lw=2.0, label="CKA(3D-VESM, s_3D) [right]")
    l3, = ax2.plot(layers, [ip["layerwise_cka"][str(l)]["cka_vesm_vs_s3d"] for l in layers], "s--", color="#7F8C8D", lw=1.5, label="CKA(VESM-3B, s_3D) [right]")
    ax.axvline(28, color="black", linestyle=":", alpha=0.6)
    ax.text(28.3, 0.94, "Adapters\nL28..L36", fontsize=7.5)
    ax.set_xlabel("ESM-2 / VESM-3B Transformer Layer")
    ax.set_ylabel("Representation Similarity vs VESM-3B (CKA)")
    ax2.set_ylabel("Alignment with Multi-Expert 3D s_i (CKA)")
    ax2.spines["top"].set_visible(False)
    ax.set_title("A. Surgical Upper-Layer 3D Integration (L1..27 CKA = 1.000)")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(handles=[l1, l2, l3], loc="center left", frameon=True, framealpha=0.92)

    ax = axes[0, 1]
    ad_layers = ["28", "30", "32", "34", "36"]
    xl = np.arange(len(ad_layers))
    s_w = np.array([ip["se3_spatial_attention"][l]["self"] for l in ad_layers])
    loc_w = np.array([ip["se3_spatial_attention"][l]["local_seq_1_5"] for l in ad_layers])
    med_w = np.array([ip["se3_spatial_attention"][l]["med_seq_6_23"] for l in ad_layers])
    lng_w = np.array([ip["se3_spatial_attention"][l]["long_3d_ge24"] for l in ad_layers])
    ax.bar(xl, lng_w, color="#D62728", label="Long-Range 3D Contacts (|i-j| >= 24)")
    ax.bar(xl, med_w, bottom=lng_w, color="#FF7F0E", label="Medium-Range (6 <= |i-j| < 24)")
    ax.bar(xl, loc_w, bottom=lng_w + med_w, color="#1F77B4", label="Local Sequence (1 <= |i-j| < 6)")
    ax.bar(xl, s_w, bottom=lng_w + med_w + loc_w, color="#7F8C8D", label="Self Slot (j = i)")
    for i, l in enumerate(ad_layers):
        md = ip["se3_spatial_attention"][l]["mean_dist_A"]
        ax.text(i, 0.14, f"{100 * lng_w[i]:.1f}%\n({md:.1f}Å)", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xl)
    ax.set_xticklabels([f"Layer {l}" for l in ad_layers])
    ax.set_ylim(0.0, 1.19)
    ax.set_ylabel("Mean Attention Mass Allocation")
    ax.set_title("B. SE(3) Cross-Attention Captures Long-Range 3D Contacts")
    ax.legend(loc="upper center", ncol=2, fontsize=7.4, frameon=True, framealpha=0.92)

    ax = axes[1, 0]
    cases = ip["case_studies"]
    xc = np.arange(len(cases))
    b1 = ax.bar(xc - 0.14, [c["auroc_vesm_3b"] for c in cases], width=0.28, color="#1F77B4", label="VESM-3B")
    b2 = ax.bar(xc + 0.14, [c["auroc_3dvesm_3b"] for c in cases], width=0.28, color="#D62728", label="3D-VESM-3B")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.004, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(xc)
    ax.set_xticklabels([f"{c['gene']} ({c['uniprot']})\nL={c['seq_len']}, n={c['n_variants']} vars" for c in cases])
    ax.set_ylim(0.84, 1.02)
    ax.set_ylabel("Per-Gene Clinical AUROC")
    ax.set_title("C. Mechanistic Clinical Rescues & Learned Gate Biophysical Roles")
    gc_txt = (
        f"Learned Gate Correlations (n=360 wins):\n"
        f"  alpha_z vs conf q: r={ip['gate_biophysical_correlations']['alpha_z']['rho_conf_q']:+.3f}\n"
        f"  delta_evo vs conf q: r={ip['gate_biophysical_correlations']['delta_evo']['rho_conf_q']:+.3f}\n"
        f"  eta_i vs log(Len): r={ip['gate_biophysical_correlations']['eta_i']['rho_log_len']:+.3f}"
    )
    ax.text(0.03, 0.06, gc_txt, transform=ax.transAxes, fontsize=7.8, bbox=dict(boxstyle="round", facecolor="#F8F9F9", alpha=0.92))
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    ax = axes[1, 1]
    t_map = {r["Model"]: r for r in eff["runtime_and_vram"] if r["L"] == 1022 and r["BS"] == 1}
    pts_e = [
        ("VESM_35M", "VESM 35M", "VESM_35M", "#1F77B4", "s", (2.5, 0.908), "left"),
        ("VESM_150M", "VESM 150M", "VESM_150M", "#1F77B4", "o", (62.0, 0.937), "left"),
        ("VESM_650M", "VESM 650M", "VESM_650M", "#1F77B4", "^", (62.0, 0.921), "left"),
        ("VESM_3B", "VESM 3B", "VESM_3B", "#1F77B4", "D", (94.0, 0.918), "center"),
        ("ProSST_2048", "ProSST-2048", "ProSST_2048", "#2CA02C", "^", (20.0, 0.812), "left"),
        ("SaProt_650M", "SaProt-650M", "SaProt_650M", "#9467BD", "v", (22.0, 0.888), "center"),
        ("SaProt_1.3B", "SaProt-1.3B", "SaProt_1.3B", "#9467BD", "P", (55.0, 0.902), "center"),
        ("3D_VESM_35M_Cached3D", "3D-VESM 35M", "3D_VESM_35M", "#D62728", "*", (2.0, 0.958), "left"),
        ("3D_VESM_150M_Cached3D", "3D-VESM 150M", "3D_VESM_150M", "#D62728", "o", (36.0, 0.962), "center"),
        ("3D_VESM_650M_Cached3D", "3D-VESM 650M", "3D_VESM_650M", "#D62728", "^", (70.0, 0.954), "center"),
        ("3D_VESM_3B_Cached3D", "3D-VESM 3B", "3D_VESM_3B", "#D62728", "D", (105.0, 0.958), "center"),
    ]
    for tk, lbl, mk, col, mrk, txy, ha in pts_e:
        x = t_map[tk]["ms_per_prot"]
        y = models[mk]["ClinVar"]["overall_auroc"]
        sz = max(40.0, t_map[tk]["peak_vram_MB"] / 25.0)
        ax.scatter([x], [y], s=sz, color=col, marker=mrk, alpha=0.88, edgecolors="black", linewidths=0.6, zorder=4 if "3D" in mk else 3)
        ax.annotate(f"{lbl}\n({x:.0f}ms, {t_map[tk]['peak_vram_MB']:.0f}MB)", (x, y), xytext=txy, textcoords="data", ha=ha, va="center", fontsize=7.0, color=col, fontweight="bold" if "3D" in mk else "normal", arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.7))
    ax.set_xlabel("RTX 4090 Single-Protein Latency at L=1022 (ms) ↓")
    ax.set_ylabel("ClinVar Overall AUROC ↑")
    ax.set_ylim(0.80, 0.972)
    ax.set_xlim(0, 130)
    ax.set_title("D. Inference Speed–Memory–Accuracy Pareto Frontier (70× Compression)")
    ax.grid(True, linestyle=":", alpha=0.45)

    fig.tight_layout()
    save_fig(fig, figs_dir, "fig6_mechanistic_interpretability_and_efficiency")


def plot_fig7(m: dict, figs_dir: Path) -> None:
    """NEW: Prospective Zero-Overlap ClinVar 2024–2026 & Gold-Star Clinical Evidence."""
    pg = m["prospective_and_goldstar"]["cohorts"]
    pw = m["prospective_and_goldstar"]["paired_wilcoxon_3d_vesm_3b"]

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.6))
    ms_std = [
        ("AMPLIFY_350M", "AMPLIFY-350M", "#A04000"),
        ("Profluent_E1_600M", "E1-600M", "#B7950B"),
        ("ESMC_6B", "ESMC-6B", "#1A5276"),
        ("VESM_3B", "VESM-3B", "#1F77B4"),
        ("AlphaMissense", "AlphaMissense", "#555555"),
        ("3D_VESM_35M", "3D-VESM 35M", "#F39C12"),
        ("3D_VESM_650M", "3D-VESM 650M", "#E74C3C"),
        ("3D_VESM_3B", "3D-VESM 3B", "#900C3F"),
    ]

    # Panel A: Prospective ClinVar 2024–2026 AUROC
    ax = axes[0, 0]
    cohorts_a = [
        ("prosp_all", "All 2024–26\n(n=81,914)"),
        ("prosp_year_2025_2026", "2025–26 Only\n(n=56,636)"),
        ("prosp_stars_ge2", "2–4★ Review\n(n=19,013)"),
        ("prosp_stars_ge3", "3–4★ Expert\n(n=1,535)"),
    ]
    xa = np.arange(len(cohorts_a))
    wa = 0.098
    for mi, (mk, ml, col) in enumerate(ms_std):
        vals = [pg[ck][mk]["all"]["auroc"] for ck, _ in cohorts_a]
        ax.bar(xa + (mi - 3.5) * wa, vals, width=wa, color=col, label=ml)
    p_v = pw["prosp_all"]["VESM_3B"]["wilcoxon_p"]
    p_e = pw["prosp_all"]["Profluent_E1_600M"]["wilcoxon_p"]
    ax.set_xticks(xa)
    ax.set_xticklabels([l for _, l in cohorts_a], fontsize=8.0)
    ax.set_xlabel(f"Prospective Cohorts  (Paired Wilcoxon 3D-VESM 3B vs VESM-3B p={p_v:.1e}, vs E1-600M p={p_e:.1e})", fontsize=7.8)
    ax.set_ylim(0.79, 0.995)
    ax.set_ylabel("Overall AUROC ↑")
    ax.set_title("A. Prospective Zero-Overlap ClinVar 2024–2026 Sweep")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=4, fontsize=6.7, frameon=True, framealpha=0.92)

    # Panel B: Gold-Star 2–4★ & 3–4★ Expert-Panel AUROC
    ax = axes[0, 1]
    cohorts_b = [
        ("gold_2to4_all", "2–4★ All\n(n=55,731)"),
        ("gold_2to4_novel", "2–4★ Novel\n(n=25,857)"),
        ("gold_3to4_expert", "3–4★ Expert\n(n=4,599)"),
        ("gold_3to4_novel", "3–4★ Novel\n(n=1,976)"),
    ]
    xb = np.arange(len(cohorts_b))
    for mi, (mk, ml, col) in enumerate(ms_std):
        vals = [pg[ck][mk]["all"]["auroc"] for ck, _ in cohorts_b]
        ax.bar(xb + (mi - 3.5) * wa, vals, width=wa, color=col, label=ml)
    p_g_v = pw["gold_2to4_all"]["VESM_3B"]["wilcoxon_p"]
    p_g_6 = pw["gold_2to4_all"]["ESMC_6B"]["wilcoxon_p"]
    ax.set_xticks(xb)
    ax.set_xticklabels([l for _, l in cohorts_b], fontsize=8.0)
    ax.set_xlabel(f"Gold-Star Cohorts  (Paired Wilcoxon 3D-VESM 3B vs VESM-3B p={p_g_v:.1e}, vs ESMC-6B p={p_g_6:.1e})", fontsize=7.8)
    ax.set_ylim(0.81, 0.988)
    ax.set_ylabel("Overall AUROC ↑")
    ax.set_title("B. ClinVar Gold-Star 2–4★ & 3–4★ Expert-Panel Benchmarks")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=4, fontsize=6.7, frameon=True, framealpha=0.92)

    # Panel C: High-Precision Recall@95%Precision
    ax = axes[1, 0]
    cohorts_c = [
        ("prosp_all", "Prosp. All\n(81.9K)"),
        ("prosp_year_2025_2026", "2025–26\n(56.6K)"),
        ("prosp_stars_ge2", "Prosp. 2–4★\n(19.0K)"),
        ("gold_2to4_all", "Gold 2–4★\n(55.7K)"),
        ("gold_3to4_novel", "Gold 3–4★\nNovel (2.0K)"),
    ]
    ms_c = [
        ("ESMC_6B", "ESMC-6B", "#1A5276"),
        ("VESM_3B", "VESM-3B", "#1F77B4"),
        ("AlphaMissense", "AlphaMissense", "#555555"),
        ("3D_VESM_35M", "3D-VESM 35M", "#F39C12"),
        ("3D_VESM_650M", "3D-VESM 650M", "#E74C3C"),
        ("3D_VESM_3B", "3D-VESM 3B", "#900C3F"),
    ]
    xc = np.arange(len(cohorts_c))
    wc = 0.13
    for mi, (mk, ml, col) in enumerate(ms_c):
        vals = [100.0 * pg[ck][mk]["all"]["recall_at_95prec"] for ck, _ in cohorts_c]
        bs = ax.bar(xc + (mi - 2.5) * wc, vals, width=wc, color=col, label=ml)
        if mk == "3D_VESM_3B":
            for b in bs:
                ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.8, f"{b.get_height():.1f}",
                        ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#900C3F")
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in cohorts_c], fontsize=7.8)
    ax.set_ylim(28, 102)
    ax.set_ylabel("Sensitivity at 95% Precision (%) ↑")
    ax.set_title("C. High-Precision Clinical Detection (Rec@95%Prec: +15.7pp vs AM)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", ncol=3, fontsize=7.0, frameon=True, framealpha=0.92)

    # Panel D: Non-Overlapping Isotonic ClinGen SVI PP3_Strong Yield & Unresolved VUS Gray Zone
    ax = axes[1, 1]
    cohorts_d = [
        ("prosp_all", "Prosp. All\n(81.9K)"),
        ("prosp_stars_ge2", "Prosp. 2–4★\n(19.0K)"),
        ("gold_3to4_novel", "Gold 3–4★\nNovel (2.0K)"),
    ]
    xd = np.arange(len(cohorts_d))
    wd = 0.18
    pairs_d = [
        ("ESMC_6B", "ESMC-6B", "#1A5276"),
        ("VESM_3B", "VESM-3B", "#1F77B4"),
        ("AlphaMissense", "AlphaMissense", "#555555"),
        ("3D_VESM_650M", "3D-VESM 650M", "#E74C3C"),
        ("3D_VESM_3B", "3D-VESM 3B", "#900C3F"),
    ]
    wd = 0.088
    # Group PP3_Strong bars on left half and VUS gray zone bars (hatched) on right half per cohort
    for ci, (ck, _) in enumerate(cohorts_d):
        for mi, (mk, ml, col) in enumerate(pairs_d):
            ac = pg[ck][mk]["acmg_svi"]
            b_pp3 = ax.bar(ci - 0.23 + (mi - 2) * 0.075, ac["pp3_strong_sens_pct"], width=0.07,
                           color=col, label=ml if ci == 0 else None)
            b_vus = ax.bar(ci + 0.23 + (mi - 2) * 0.075, ac["vus_gray_zone_pct"], width=0.07,
                           color=col, alpha=0.55, hatch="//", edgecolor=col)
            if mk == "3D_VESM_650M":
                ax.text(b_vus[0].get_x() + 0.035, ac["vus_gray_zone_pct"] + 1.2,
                        f"{ac['vus_gray_zone_pct']:.1f}%", ha="center", va="bottom",
                        fontsize=6.0, fontweight="bold", color="#900C3F", rotation=90)
            if mk == "3D_VESM_3B":
                ax.text(b_pp3[0].get_x() + 0.035, ac["pp3_strong_sens_pct"] + 1.0,
                        f"{ac['pp3_strong_sens_pct']:.1f}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#900C3F")
    ax.set_xticks(np.concatenate([xd - 0.23, xd + 0.23]))
    ax.set_xticklabels([f"{l.splitlines()[0]}\nPP3_S ↑" for _, l in cohorts_d] + [f"{l.splitlines()[0]}\nVUS ↓" for _, l in cohorts_d], fontsize=7.0)
    ax.set_ylim(0, 106)
    ax.set_ylabel("Clinical Variants (%)")
    ax.set_title("D. Non-Overlapping Isotonic SVI Yield: PP3_Strong ↑ & VUS Gray Zone ↓")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=5, fontsize=6.6, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, figs_dir, "fig7_prospective_2024_2026_and_goldstar_clinical")



def plot_fig8(m: dict, figs_dir: Path) -> None:
    """NEW: ClinGen Dosage/Inheritance, PreMode Functional Mechanisms, GOF vs LOF Probe & TSG Hotspots."""
    dm = m["disease_mechanisms"]
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.6))

    # Panel A: ClinGen Prospective 2024–2026 (Clean 5/5 Sweep)
    ax = axes[0, 0]
    cg_regs = [
        ("HI_sufficient_3", "HI=3\n(n=18.1K)"),
        ("AD_definitive_only", "AD Def.\n(n=19.0K)"),
        ("AR_definitive_only", "AR Def.\n(n=11.4K)"),
        ("XL_definitive", "XL Def.\n(n=4.0K)"),
        ("AD_non_HI", "AD non-HI\n(n=7.4K)"),
    ]
    ms_a = [
        ("ESMC_6B", "ESMC-6B", "#1A5276"),
        ("VESM_3B", "VESM-3B", "#1F77B4"),
        ("AlphaMissense", "AlphaMissense", "#555555"),
        ("3D_VESM_35M", "3D-VESM 35M", "#F39C12"),
        ("3D_VESM_650M", "3D-VESM 650M", "#E74C3C"),
        ("3D_VESM_3B", "3D-VESM 3B", "#900C3F"),
    ]
    xa = np.arange(len(cg_regs))
    wa = 0.13
    for mi, (mk, ml, col) in enumerate(ms_a):
        vals = [dm["clingen_prospective_2024_2026"][rk][mk]["all"]["auroc"] for rk, _ in cg_regs]
        ax.bar(xa + (mi - 2.5) * wa, vals, width=wa, color=col, label=ml)
    ax.set_xticks(xa)
    ax.set_xticklabels([l for _, l in cg_regs], fontsize=7.9)
    ax.set_xlabel("ClinGen Prospective 2024–2026 Regimes  (AD non-HI: 3D-VESM 650M ties AUROC 0.9504 & leads AUPRC 0.9208 vs AM 0.9157)", fontsize=7.4)
    ax.set_ylim(0.915, 0.982)
    ax.set_ylabel("Prospective 2024–2026 AUROC ↑")
    ax.set_title("A. ClinGen Dosage & Inheritance Regimes (5/5 Clean Sweep)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper right", ncol=3, fontsize=6.9, frameon=True, framealpha=0.92)

    # Panel B: PreMode Zero-Shot Full-Coverage Functional Mechanisms
    ax = axes[0, 1]
    pm_regs = [("LOF_vs_Neutral", "ClinVar LOF vs Neutral\n(n=5,342)"), ("Itan_LOF_vs_Neutral", "Itan LOF vs Neutral\n(n=5,273)")]
    ms_b = [
        ("ProSST_2048", "ProSST-2048", "#2CA02C"),
        ("ESM2_3B", "ESM2-3B", "#7F8C8D"),
        ("ESMC_6B", "ESMC-6B", "#1A5276"),
        ("Profluent_E1_600M", "E1-600M", "#B7950B"),
        ("SaProt_1.3B", "SaProt-1.3B", "#9467BD"),
        ("VESM_3B", "VESM-3B", "#1F77B4"),
        ("AlphaMissense", "AlphaMissense", "#555555"),
        ("3D_VESM_35M", "3D-VESM 35M", "#F39C12"),
        ("3D_VESM_650M", "3D-VESM 650M", "#E74C3C"),
        ("3D_VESM_3B", "3D-VESM 3B", "#900C3F"),
    ]
    xb = np.arange(len(pm_regs))
    wb = 0.082
    for mi, (mk, ml, col) in enumerate(ms_b):
        vals = [dm["premode_zero_shot"][rk][mk]["all"]["auroc"] for rk, _ in pm_regs]
        bs = ax.bar(xb + (mi - 4.5) * wb, vals, width=wb, color=col, label=ml)
        if mk in ("3D_VESM_650M", "AlphaMissense"):
            for b in bs:
                ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.004, f"{b.get_height():.3f}",
                        ha="center", va="bottom", fontsize=6.4, fontweight="bold" if "3D" in mk else "normal",
                        color="#900C3F" if "3D" in mk else "#555555")
    ax.set_xticks(xb)
    ax.set_xticklabels([l for _, l in pm_regs], fontsize=8.3)
    ax.set_ylim(0.72, 0.945)
    ax.set_ylabel("Zero-Shot AUROC (Full-Coverage Peers) ↑")
    ax.set_title("B. PreMode Loss-of-Function vs Neutral (Unsupervised #1)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=5, fontsize=6.2, frameon=True, framealpha=0.92)

    # Panel C: 5-Fold Gene-Disjoint GOF vs LOF Mechanism Discrimination Probe
    ax = axes[1, 0]
    probe = dm["premode_gof_lof_5fold_probe"]
    order_c = [
        ("AlphaMissense", "AlphaMissense\n(Chance!)", "#555555"),
        ("ESMC_6B_1D", "ESMC-6B\n(1D)", "#1A5276"),
        ("VESM_3B_1D", "VESM-3B\n(1D)", "#1F77B4"),
        ("ESM2_3B_1D", "ESM2-3B\n(1D)", "#7F8C8D"),
        ("3D_VESM_3B_only", "3D-VESM 3B\n(Zero-Shot)", "#E74C3C"),
        ("3D_VESM_3B+Experts", "3D-VESM 3B\n+ Experts", "#C0392B"),
        ("3D_Experts_only", "3D Experts\nOnly", "#9467BD"),
        ("3D_VESM_vs_VESM_Delta", "Δ(3D-VESM\n− VESM)", "#D35400"),
        ("All_3D_Struct_Delta", "All 3D − 1D\nContrast", "#900C3F"),
    ]
    yc = np.arange(len(order_c))
    vals_c = [probe[k]["auroc"] for k, _, _ in order_c]
    cols_c = [c for _, _, c in order_c]
    ax.barh(yc, vals_c, color=cols_c, height=0.68, alpha=0.92)
    ax.axvline(0.50, color="black", linestyle="--", lw=1.0, alpha=0.6, label="Random Chance (0.50)")
    for yi, (k, _, _) in zip(yc, order_c):
        v = probe[k]["auroc"]
        prc = probe[k]["auprc"]
        ax.text(v + 0.004, yi, f"{v:.4f}  (PRC {prc:.3f})", va="center", ha="left", fontsize=7.0,
                fontweight="bold" if ("3D" in k) else "normal")
    ax.set_yticks(yc)
    ax.set_yticklabels([l for _, l, _ in order_c], fontsize=7.3)
    ax.set_xlim(0.45, 0.745)
    ax.set_xlabel("5-Fold Gene-Disjoint GOF vs LOF AUROC ↑ (n=7,275; 1,150 genes)")
    ax.set_title("C. Structural Contrast Separates GOF from LOF Across Unseen Genes")
    ax.grid(True, axis="x", linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.92)

    # Panel D: CancerHotspots v2 Tumor-Suppressor LoF Drivers (TOP 4 = ALL 3D-VESM!)
    ax = axes[1, 1]
    tsg = dm["cancer_hotspots_tsg_lof"]
    order_d = [
        ("ProSST_2048", "ProSST-2048", "#2CA02C"),
        ("ESM2_3B", "ESM2-3B", "#7F8C8D"),
        ("SaProt_1.3B", "SaProt-1.3B", "#9467BD"),
        ("Profluent_E1_600M", "E1-600M", "#B7950B"),
        ("ESMC_6B", "ESMC-6B", "#1A5276"),
        ("VESM_3B", "VESM-3B", "#1F77B4"),
        ("AlphaMissense", "AlphaMissense", "#555555"),
        ("3D_VESM_150M", "3D-VESM 150M", "#E67E22"),
        ("3D_VESM_35M", "3D-VESM 35M", "#F39C12"),
        ("3D_VESM_650M", "3D-VESM 650M", "#E74C3C"),
        ("3D_VESM_3B", "3D-VESM 3B", "#900C3F"),
    ]
    xd = np.arange(len(order_d))
    wd = 0.36
    aucs = [tsg[k]["all"]["auroc"] for k, _, _ in order_d]
    prcs = [tsg[k]["all"]["auprc"] for k, _, _ in order_d]
    b1 = ax.bar(xd - wd / 2, aucs, width=wd, color=[c for _, _, c in order_d], alpha=0.94, label="AUROC")
    b2 = ax.bar(xd + wd / 2, prcs, width=wd, color=[c for _, _, c in order_d], alpha=0.52, hatch="//", edgecolor=[c for _, _, c in order_d], label="AUPRC")
    for i, (k, _, _) in enumerate(order_d):
        if k in ("3D_VESM_3B", "AlphaMissense"):
            ax.text(i - wd / 2, aucs[i] + 0.008, f"{aucs[i]:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
            ax.text(i + wd / 2, prcs[i] + 0.008, f"{prcs[i]:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels([l for _, l, _ in order_d], rotation=28, ha="right", fontsize=7.2)
    ax.set_ylim(0.35, 0.96)
    ax.set_ylabel("Somatic Driver Discrimination Score ↑")
    ax.set_title("D. CancerHotspots v2 Tumor-Suppressor LoF Drivers (n=4,299)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, figs_dir, "fig8_clingen_mechanisms_gof_lof_and_tsg_hotspots")



def plot_fig9(m: dict, figs_dir: Path) -> None:
    """NEW: Biophysical Stability ΔΔG° (MegaScale, FireProt-HF, S669) & SKEMPI v2.0 PPI Binding."""
    bp = m["biophysical_ddg_and_ppi"]
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.6))

    # Panel A: Zero-Shot Experimental Folding Stability ΔΔG°
    ax = axes[0, 0]
    benches_a = [
        ("megascale_singles", "MegaScale\nPooled (28.2K)"),
        ("megascale_singles_per_domain", "MegaScale\nDom. Mean (28)"),
        ("fireprot_hf", "FireProt-HF\n(2,578)"),
        ("s669", "S669\n(669)"),
    ]
    ms_a = [
        ("ESM2_3B", "ESM2-3B", "#7F8C8D"),
        ("ESMC_6B", "ESMC-6B", "#1A5276"),
        ("VESM_3B", "VESM-3B", "#1F77B4"),
        ("SaProt_1.3B", "SaProt-1.3B", "#9467BD"),
        ("Profluent_E1_600M", "E1-600M", "#B7950B"),
        ("ProSST_2048", "ProSST-2048*", "#2CA02C"),
        ("3D_VESM_150M", "3D-VESM 150M", "#E67E22"),
        ("3D_VESM_3B_T2", "3D-VESM 3B (T2)", "#900C3F"),
    ]
    xa = np.arange(len(benches_a))
    wa = 0.098
    for mi, (mk, ml, col) in enumerate(ms_a):
        vals = [bp[bk][mk].get("spearman", bp[bk][mk].get("mean_spearman", 0.0)) for bk, _ in benches_a]
        bs = ax.bar(xa + (mi - 3.5) * wa, vals, width=wa, color=col, label=ml)
        if mk == "3D_VESM_3B_T2":
            for b in bs:
                ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.008, f"{b.get_height():.3f}",
                        ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#900C3F")
    ax.set_xticks(xa)
    ax.set_xticklabels([l for _, l in benches_a], fontsize=7.9)
    ax.set_ylim(0.10, 0.63)
    ax.set_ylabel("Zero-Shot Spearman ρ ↑")
    ax.set_title("A. Experimental Folding Stability ΔΔG° (*ProSST = Inverse-Folding Ref.)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper right", ncol=2, fontsize=6.5, frameon=True, framealpha=0.92)

    # Panel B: 5-Fold Protein-Disjoint Ridge Generalization on ΔΔG°
    ax = axes[0, 1]
    ridge_ms = [
        ("ESM2_3B", "ESM2-3B", "#7F8C8D"),
        ("ESMC_6B", "ESMC-6B", "#1A5276"),
        ("ESMC_600M", "ESMC-600M", "#17BECF"),
        ("VESM_3B", "VESM-3B", "#1F77B4"),
        ("3D_VESM_650M_T4+T2", "3D-VESM 650M", "#E74C3C"),
        ("3D_VESM_3B_T4+T2", "3D-VESM 3B", "#900C3F"),
    ]
    xb = np.arange(2)
    wb = 0.13
    for mi, (mk, ml, col) in enumerate(ridge_ms):
        vals = [bp["protein_disjoint_ridge_ddg"]["S669"][mk]["spearman"],
                bp["protein_disjoint_ridge_ddg"]["FireProt_HF"][mk]["spearman"]]
        bs = ax.bar(xb + (mi - 2.5) * wb, vals, width=wb, color=col, label=ml)
        for b in bs:
            ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.005, f"{b.get_height():.3f}",
                    ha="center", va="bottom", fontsize=6.6, fontweight="bold" if "3D" in mk else "normal")
    ax.set_xticks(xb)
    ax.set_xticklabels(["S669\n(94 Protein Groups)", "FireProt-HF\n(89 Protein Groups)"], fontsize=8.4)
    ax.set_ylim(0.08, 0.43)
    ax.set_ylabel("5-Fold Protein-Disjoint Test Spearman ρ ↑")
    ax.set_title("B. Protein-Disjoint ΔΔG° Ridge (+0.071 vs VESM, +0.102 vs ESMC-6B)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", ncol=3, fontsize=6.8, frameon=True, framealpha=0.92)

    # Panel C: Zero-Shot SKEMPI v2.0 PPI Binding ΔΔG_bind Across Interface Zones (100% #1!)
    ax = axes[1, 0]
    sk_zones = [
        ("all", "All\n(n=5,842)"),
        ("singles", "Singles\n(n=4,849)"),
        ("loc_COR", "Core\n(n=2,100)"),
        ("loc_SUP", "Support\n(n=656)"),
        ("loc_INT", "Interior\n(n=368)"),
    ]
    ms_c = [
        ("ESM2_3B", "ESM2-3B", "#7F8C8D"),
        ("ESMC_6B", "ESMC-6B", "#1A5276"),
        ("VESM_3B", "VESM-3B", "#1F77B4"),
        ("Profluent_E1_600M", "E1-600M", "#B7950B"),
        ("SaProt_650M", "SaProt-650M", "#9467BD"),
        ("3D_VESM_35M", "3D-VESM 35M", "#F39C12"),
        ("3D_VESM_650M", "3D-VESM 650M", "#E74C3C"),
        ("3D_VESM_3B_T2", "3D-VESM 3B (T2)", "#900C3F"),
    ]
    xc = np.arange(len(sk_zones))
    wc = 0.098
    for mi, (mk, ml, col) in enumerate(ms_c):
        vals = [bp["skempi_v2"][zk][mk]["spearman"] for zk, _ in sk_zones]
        ax.bar(xc + (mi - 3.5) * wc, vals, width=wc, color=col, label=ml)
    ax.text(0.02, 0.94, "Outright #1 among ALL 25 models\nin every single zone shown (incl. All & Singles)",
            transform=ax.transAxes, va="top", fontsize=6.8, bbox=dict(boxstyle="round", facecolor="#FDEDEC", alpha=0.92))
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in sk_zones], fontsize=7.9)
    ax.set_ylim(0.08, 0.415)
    ax.set_ylabel("Zero-Shot PPI ΔΔG_bind Spearman ρ ↑")
    ax.set_title("C. SKEMPI v2.0 Zero-Shot PPI Binding Affinity Sweep")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper right", ncol=2, fontsize=6.5, frameon=True, framealpha=0.92)

    # Panel D: 5-Fold Complex-Disjoint SKEMPI v2.0 Ridge (3D-VESM 3B = Outright #1!)
    ax = axes[1, 1]
    sk_rg = bp["skempi_complex_disjoint_ridge"]
    order_d = [
        ("ESM2_3B", "ESM2-3B", "#7F8C8D"),
        ("ESMC_6B", "ESMC-6B (6.35B)", "#1A5276"),
        ("ProSST+SaProt1.3B", "ProSST + SaProt-1.3B", "#9467BD"),
        ("ESMC_600M", "ESMC-600M", "#17BECF"),
        ("VESM_3B", "VESM-3B", "#1F77B4"),
        ("3D_VESM_3B_T2", "3D-VESM 3B (T2)", "#E74C3C"),
        ("3D_VESM_3B_T4+T2", "3D-VESM 3B (T4+T2)", "#C0392B"),
        ("3D_VESM_3B_T4", "3D-VESM 3B (T4) ★", "#900C3F"),
    ]
    yd = np.arange(len(order_d))
    vals_d = [sk_rg[k]["spearman"] for k, _, _ in order_d]
    cols_d = [c for _, _, c in order_d]
    ax.barh(yd, vals_d, color=cols_d, height=0.66, alpha=0.92)
    for yi, (k, _, _) in zip(yd, order_d):
        sp = sk_rg[k]["spearman"]
        pr = sk_rg[k]["pearson"]
        ax.text(sp + 0.004, yi, f"{sp:.4f}  (r={pr:.3f})", va="center", ha="left", fontsize=7.2,
                fontweight="bold" if "3D" in k else "normal")
    ax.set_yticks(yd)
    ax.set_yticklabels([l for _, l, _ in order_d], fontsize=7.8)
    ax.set_xlim(0.0, 0.32)
    ax.set_xlabel("5-Fold Complex-Disjoint Test Spearman ρ ↑ (n=4,849; 308 complexes)")
    ax.set_title("D. SKEMPI v2.0 Complex-Disjoint Generalization (#1 Overall)")
    ax.grid(True, axis="x", linestyle=":", alpha=0.4)

    fig.tight_layout()
    save_fig(fig, figs_dir, "fig9_biophysical_ddg_megascale_and_skempi_ppi")



def verify_tables(tables_dir: Path) -> None:
    """Verify summary metrics across all 12 CSV tables."""
    t1 = pd.read_csv(tables_dir / "table1_sota_pareto_and_multimetric.csv").set_index("Model")
    t2 = pd.read_csv(tables_dir / "table2_matched_alphamissense_and_acmg_yield.csv").set_index("Model")
    t3 = pd.read_csv(tables_dir / "table3_external_mendelian_and_somatic_benchmarks.csv").set_index("Model")
    t4 = pd.read_csv(tables_dir / "table4_dms_sota_regimes_and_backbone_lifts.csv")
    t5 = pd.read_csv(tables_dir / "table5_3d_hubs_catalytic_shells_microenv_and_gnomad.csv")
    t9 = pd.read_csv(tables_dir / "table9_prospective_2024_2026_and_goldstar_clinvar.csv")
    t10 = pd.read_csv(tables_dir / "table10_clingen_inheritance_premode_mechanisms_and_tsg_drivers.csv")
    t11 = pd.read_csv(tables_dir / "table11_biophysical_folding_ddg_megascale_fireprot_s669.csv")
    t12 = pd.read_csv(tables_dir / "table12_ppi_binding_skempi2_interface_zones_and_generalization.csv")

    # Table 1: 27 models, top 4 are ALL 3D-VESM, only 650M & 3B are non-dominated
    assert len(t1) == 27
    assert t1["Non_Dominated"].sum() == 2 and t1.loc["3D_VESM_650M", "Non_Dominated"] and t1.loc["3D_VESM_3B", "Non_Dominated"]
    top4 = list(t1.sort_values("H_VEP_Joint", ascending=False).head(4).index)
    assert all(x.startswith("3D_VESM_") for x in top4), f"Top 4 mismatch: {top4}"
    for sc in ("35M", "150M", "650M", "3B"):
        assert t1.loc[f"3D_VESM_{sc}", "DMS_Spearman"] > t1.loc[f"VESM_{sc}", "DMS_Spearman"]
        assert t1.loc[f"3D_VESM_{sc}", "ClinVar_OV_AUROC"] > t1.loc[f"VESM_{sc}", "ClinVar_OV_AUROC"]
        assert t1.loc[f"3D_VESM_{sc}", "BCV_PP_AUROC"] > t1.loc[f"VESM_{sc}", "BCV_PP_AUROC"]
    assert t1.loc["3D_VESM_35M", "H_VEP_Joint"] > t1.loc["ESMC_6B", "H_VEP_Joint"]
    assert t1.loc["3D_VESM_3B", "BCV_PP_AUROC"] > t1.loc["ESMC_6B", "BCV_PP_AUROC"]

    # Table 2 & 3
    assert t2.loc["3D_VESM_3B", "ACMG_CV_PP3_Strong_Pct"] > t2.loc["AlphaMissense", "ACMG_CV_PP3_Strong_Pct"]
    assert t2.loc["3D_VESM_3B", "ACMG_CV_PP3_Strong_Pct"] > t2.loc["ESMC_6B", "ACMG_CV_PP3_Strong_Pct"]
    assert t2.loc["3D_VESM_3B", "ACMG_CV_VUS_GrayZone_Pct"] < t2.loc["AlphaMissense", "ACMG_CV_VUS_GrayZone_Pct"]
    assert t2.loc["3D_VESM_3B", "ACMG_CV_VUS_GrayZone_Pct"] < t2.loc["ESMC_6B", "ACMG_CV_VUS_GrayZone_Pct"]
    assert t2.loc["3D_VESM_3B", "Twilight_ESM2_BCV_AUROC"] > max(t2.loc["AlphaMissense", "Twilight_ESM2_BCV_AUROC"], t2.loc["ESMC_6B", "Twilight_ESM2_BCV_AUROC"])
    assert t3.loc["3D_VESM_3B", "ExtOMIM_Bal_PP_AUROC"] > t3.loc["AlphaMissense", "ExtOMIM_Bal_PP_AUROC"]

    # Table 4: every CrossFamily_#1 row is outright #1 across all 15 models incl. ESMC_6B, E1, AMPLIFY
    cf1 = t4[t4["Section"] == "CrossFamily_#1"]
    mcols4 = [c for c in t4.columns if c not in ("Section", "Regime", "N")]
    for _, r in cf1.iterrows():
        b_other = max(r[c] for c in mcols4 if (not c.startswith("3D_VESM")) and pd.notna(r[c]))
        b_ours = max(r[c] for c in mcols4 if c.startswith("3D_VESM") and pd.notna(r[c]))
        assert b_ours > b_other, f"Table 4 failed on {r['Regime']}: ours={b_ours} vs other={b_other}"

    # Table 5
    t5_base = ["ESM2_3B", "ESM1b_650M", "ESM1v_Ens5", "ProSST_2048", "SaProt_1.3B", "VespaG", "VESM_35M", "VESM_650M", "VESM_3B"]
    t5_ours = ["3D_VESM_35M", "3D_VESM_150M", "3D_VESM_650M", "3D_VESM_3B"]
    for _, r in t5.iterrows():
        assert max(r[c] for c in t5_ours if pd.notna(r[c])) + 5e-4 >= max(r[c] for c in t5_base if pd.notna(r[c]))

    # Table 9: EVERY prospective & Gold-Star cohort won outright by 3D-VESM on AUROC, AUPRC, Rec95, PP3S, lower VUS
    for ch, g in t9.groupby("Cohort"):
        ours = g[g["Model"].str.startswith("3D_VESM_")]
        oths = g[~g["Model"].str.startswith("3D_VESM_")]
        am_row = g[g["Model"] == "AlphaMissense"].iloc[0]
        assert ours["AUROC"].max() > oths["AUROC"].max(), f"T9 AUROC fail {ch}"
        assert ours["AUPRC"].max() > oths["AUPRC"].max(), f"T9 AUPRC fail {ch}"
        assert ours["Rec_at_95Prec"].max() > oths["Rec_at_95Prec"].max(), f"T9 Rec95 fail {ch}"
        assert ours["SVI_PP3_Strong_Sens_Pct"].max() > oths["SVI_PP3_Strong_Sens_Pct"].max(), f"T9 PP3S fail {ch}"
        assert ours["SVI_Local_VUS_GrayZone_Pct"].min() < am_row["SVI_Local_VUS_GrayZone_Pct"], f"T9 VUS fail {ch}"

    # Table 10: ClinGen 5/5 (AD_non_HI ties AUROC and wins AUPRC), PreMode LOF/Itan_LOF, GOFvsLOF probe, Cancer tsg_lof
    cg = t10[t10["Section"] == "ClinGen_Prospective_2024_2026"]
    for reg, g in cg.groupby("Regime"):
        ours = g[g["Model"].str.startswith("3D_VESM_")]
        oths = g[~g["Model"].str.startswith("3D_VESM_")]
        assert ours["AUROC"].max() + 1e-5 >= oths["AUROC"].max(), f"T10 ClinGen AUROC fail {reg}"
        assert ours["AUPRC"].max() > oths["AUPRC"].max(), f"T10 ClinGen AUPRC fail {reg}"
    pm = t10[t10["Section"] == "PreMode_ZeroShot_FullCov"]
    for reg, g in pm.groupby("Regime"):
        ours = g[g["Model"].str.startswith("3D_VESM_")]
        oths = g[~g["Model"].str.startswith("3D_VESM_")]
        assert ours["AUROC"].max() > oths["AUROC"].max(), f"T10 PreMode fail {reg}"
    prb = t10[t10["Section"] == "PreMode_GOF_vs_LOF_5FoldProbe"].set_index("Model")
    assert prb.loc["3D_VESM_vs_VESM_Delta", "AUROC"] > prb.loc["ESM2_3B_1D", "AUROC"] + 0.09
    assert prb.loc["3D_VESM_3B_only", "AUROC"] > max(prb.loc["VESM_3B_1D", "AUROC"], prb.loc["ESMC_6B_1D", "AUROC"], prb.loc["AlphaMissense", "AUROC"])
    tsg = t10[t10["Section"] == "CancerHotspots_v2"]
    assert tsg[tsg["Model"].str.startswith("3D_VESM_")]["AUROC"].min() > tsg[~tsg["Model"].str.startswith("3D_VESM_")]["AUROC"].max()

    # Table 11: DDG zero-shot beats all non-ProSST PLMs (+ beats ProSST on MegaScale_Pooled!); Ridge beats VESM/ESMC_6B/ESM2
    zs11 = t11[t11["Section"] == "ZeroShot_DDG"]
    for bn, g in zs11.groupby("Benchmark"):
        ours = g[g["Model"].str.startswith("3D_VESM_")]
        oths = g[(~g["Model"].str.startswith("3D_VESM_")) & (g["Model"] != "ProSST_2048")]
        assert ours["Spearman"].max() > oths["Spearman"].max(), f"T11 DDG fail {bn}"
        if bn == "MegaScale_Pooled":
            assert ours["Spearman"].max() > g[g["Model"] == "ProSST_2048"]["Spearman"].iloc[0]
    rg11 = t11[t11["Section"] == "ProteinDisjoint_5Fold_Ridge"]
    for bn, g in rg11.groupby("Benchmark"):
        gi = g.set_index("Model")
        assert gi.loc["3D_VESM_3B_T4+T2", "Spearman"] > max(gi.loc["VESM_3B", "Spearman"], gi.loc["ESMC_6B", "Spearman"], gi.loc["ESMC_600M", "Spearman"], gi.loc["ESM2_3B", "Spearman"])

    # Table 12: SKEMPI v2.0 outright #1 across ALL 25 models on ALL 6 zero-shot subsets AND complex-disjoint Ridge!
    zs12 = t12[t12["Section"] == "ZeroShot_SKEMPI2"]
    for sn, g in zs12.groupby("Subset"):
        ours = g[g["Model"].str.startswith("3D_VESM_")]
        oths = g[~g["Model"].str.startswith("3D_VESM_")]
        assert ours["Spearman"].max() > oths["Spearman"].max(), f"T12 SKEMPI fail {sn}"
    rg12 = t12[t12["Section"] == "ComplexDisjoint_5Fold_Ridge"]
    assert rg12.sort_values("Spearman", ascending=False).iloc[0]["Model"].startswith("3D_VESM_")

    print("Verified all 12 CSV tables successfully.", flush=True)



def main() -> None:
    ap = argparse.ArgumentParser(description="Regenerate all 12 CSV tables and 9 figures from JSON results.")
    ap.add_argument("--master-json", type=Path, default=REPO_ROOT / "results/json/master_experiments.json")
    ap.add_argument("--tables-dir", type=Path, default=REPO_ROOT / "results/tables")
    ap.add_argument("--figs-dir", type=Path, default=REPO_ROOT / "results/figures")
    args = ap.parse_args()

    t0 = time.time()
    m = json.loads(args.master_json.read_text())
    export_tables(m, args.tables_dir)
    verify_tables(args.tables_dir)
    plot_fig1(m, args.tables_dir, args.figs_dir)
    plot_fig2(m, args.tables_dir, args.figs_dir)
    plot_fig3(m, args.figs_dir)
    plot_fig4(m, args.figs_dir)
    plot_fig5(m, args.figs_dir)
    plot_fig6(m, args.figs_dir)
    plot_fig7(m, args.figs_dir)
    plot_fig8(m, args.figs_dir)
    plot_fig9(m, args.figs_dir)
    print(f"Reproduced 12 CSV tables and 9 PNG/PDF figures in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
