"""Unit tests for zero-pixel columnar prompt sweep, MiniLM-L6-v2 geometry, and dual-axis token load balancer."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts" / "core_v2_factory"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import columnar_prompt_load_balancer as cplb


def _make_synthetic_corpus(n_dense: int = 80, n_rare: int = 20):
    rows = []
    # Dense repetitive gravity well (real outdoor giraffe photos)
    for i in range(n_dense):
        rows.append({
            "repo": "AbstractPhil/lucia-diffusion-train-set",
            "split_name": "megalith_cc0_v3",
            "domain_group": "real_cc0_photo",
            "sample_id": f"dense_{i:04d}",
            "source": "megalith_cc0_whole",
            "license_tier": "cc0_cdla",
            "aspect_bucket": "4:3",
            "width": 1152,
            "height": 896,
            "prompt": "A tall spotted giraffe eating green leaves under bright sunny daylight outdoors in a park",
            "caption": "A tall spotted giraffe eating green leaves under bright sunny daylight outdoors in a park",
            "scenedoc": (
                "see: A tall spotted giraffe eats green leaves near a wooden fence.\n"
                "hold: spotted hide, leafy tree canopy, wooden rails\n"
                "place: center foreground giraffe, leafy trees behind\n"
                "light: bright sunny natural daylight\n"
                "feel: peaceful wildlife park afternoon\n"
                "check: clean natural wildlife photograph"
            ),
            "wd_tags": "giraffe, outdoors, tree, daylight, wildlife",
        })
    # Rare high-value multilingual signage + claymation + anime scenes
    rare_specs = [
        ("wave_d_z_text_scenes", "typography_synthetic", "A crisp vintage neon sign reading 'CAFE LUNA' glowing on a rainy midnight cobblestone alley", "visible_text_ocr, sign, night, rain"),
        ("megalith_cc0_v3", "real_cc0_photo", "A bustling Tokyo street food stall with red lanterns and signboard reading 東京ラーメン at twilight", "visible_text_ocr, has_non_latin_text, script:chinese_cjk, lantern, night"),
        ("infinigen_3d_v2_clean", "procedural_3d", "A procedural 3D render of a mossy canyon cliffside with moving-camera perspective and contact shadows", "3d, landscape, canyon"),
        ("wave_c_z_anime_clear", "z_image_anime_cartoon", "A cel-shaded anime craftsperson holding a brass astrolabe with detailed hands in a warm moonlit workshop", "anime, hands, lantern, workshop"),
        ("simple_prompt_t2i_v1", "simple_prompt_t2i", "A stop-motion claymation badger baking sourdough bread on a miniature wooden kitchen counter", "claymation, miniature, bread, kitchen"),
    ]
    for i in range(n_rare):
        sp, dg, pr, wd = rare_specs[i % len(rare_specs)]
        rows.append({
            "repo": "AbstractPhil/synth-image" if sp != "megalith_cc0_v3" and sp != "infinigen_3d_v2_clean" else "AbstractPhil/lucia-diffusion-train-set",
            "split_name": sp,
            "domain_group": dg,
            "sample_id": f"rare_{i:04d}",
            "source": sp,
            "license_tier": "apache_2_0",
            "aspect_bucket": "16:9",
            "width": 1280,
            "height": 768,
            "prompt": pr,
            "caption": pr,
            "scenedoc": f"see: {pr}\nlight: dramatic twilight glow\nfeel: vivid craft scene\ncheck: OCR verified",
            "wd_tags": wd,
        })
    return rows


def test_lexical_associations_geometry_and_balancer_compresses_skew(tmp_path):
    rows = _make_synthetic_corpus(n_dense=80, n_rare=20)
    lex, meta, cwords = cplb.analyze_lexical_associations_and_systems(rows)
    assert lex["total_rows"] == 100
    top10 = {d["word"]: d["doc_freq"] for d in lex["top_words"][:10]}
    assert "giraffe" in top10 and top10["giraffe"] == 80
    assert lex["systems"]["scenedoc_facets"]["see"]["count"] == 100
    text_sys_map = {d["system"]: d["count"] for d in lex["systems"]["text_ocr_script"]}
    assert text_sys_map["ocr_cjk_multilingual"] == 4
    assert text_sys_map["typography_rendered_wave_d"] == 4

    # Synthetic 384-d embeddings: tight cluster for dense 80 rows, spread orthogonal directions for rare 20 rows
    rng = np.random.default_rng(42)
    base_dir = rng.normal(size=(384,)).astype(np.float32)
    base_dir /= np.linalg.norm(base_dir)
    emb = np.zeros((100, 384), dtype=np.float32)
    for i in range(80):
        v = base_dir + 0.012 * rng.normal(size=(384,)).astype(np.float32)
        emb[i] = v / np.linalg.norm(v)
    for i in range(80, 100):
        v = rng.normal(size=(384,)).astype(np.float32)
        emb[i] = v / np.linalg.norm(v)

    geom, cids, cos_c, ldens = cplb.analyze_minilm_geometry(
        emb, rows, meta, cwords, n_clusters=6, knn_query_sample=100, seed=7
    )
    assert geom["global_isotropy"]["mean_pairwise_cos"] > 0.5
    assert geom["global_knn_redundancy"]["pct_ge_095_near_dup"] >= 70.0
    assert len(geom["top_25_densest_attractors"]) >= 2

    bal, arrs = cplb.build_token_and_geometric_load_balancer(
        rows, meta, cwords, cids, ldens, alpha_geo=0.5, beta_tok=0.35, target_real_photo_share=0.56
    )
    w = arrs["weight_balanced"]
    assert abs(float(w.mean()) - 1.0) < 1e-4
    # Rare high-value items MUST receive substantially higher weight than the dense repetitive giraffe cluster!
    assert float(w[80:].mean()) > 2.0 * float(w[:80].mean())
    # Cluster Gini MUST drop cleanly after balancing!
    assert bal["before_vs_after"]["cluster_gini"]["after"] < bal["before_vs_after"]["cluster_gini"]["before"]
    assert bal["effective_sample_size"]["effective_n"] > 30.0


def test_primary_prompt_handles_both_repo_schemas():
    r_ts = {"prompt": "real photo prompt", "caption": "real cap", "scenedoc": "see: fallback", "wd_tags": "a, b"}
    p, c, sd, wd = cplb._primary_prompt_from_row(r_ts, "AbstractPhil/lucia-diffusion-train-set")
    assert p == "real photo prompt" and c == "real cap" and wd == "a, b"

    r_si = {"simple_prompt": "", "generation_prompt": "synth gen prompt", "scenedoc": "see: synth see", "wd_tags": "x"}
    p2, c2, _, _ = cplb._primary_prompt_from_row(r_si, "AbstractPhil/synth-image")
    assert p2 == "synth gen prompt" and c2 == "synth gen prompt"

    r_si_empty = {"simple_prompt": "", "generation_prompt": "", "scenedoc": "see: fallback scene line\nlight: bright", "wd_tags": ""}
    p3, _, _, _ = cplb._primary_prompt_from_row(r_si_empty, "AbstractPhil/synth-image")
    assert p3 == "fallback scene line"


def test_run_pipeline_writes_parquet_and_json_reports(tmp_path):
    import pyarrow as pa

    rows = _make_synthetic_corpus(n_dense=40, n_rare=10)
    out_dir = tmp_path / "bal"
    out_dir.mkdir(parents=True)
    # Pre-seed cached columnar parquet and MiniLM embeddings so run_pipeline exercises full export path
    pq.write_table(pa.Table.from_pylist(rows), out_dir / "corpus_text_columns.parquet")
    rng = np.random.default_rng(123)
    emb = rng.normal(size=(50, 384)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    np.save(out_dir / "minilm_l6_embeddings_fp16.npy", emb.astype(np.float16))

    rep = cplb.run_pipeline(
        repos=["AbstractPhil/lucia-diffusion-train-set"],
        out_dir=out_dir,
        n_clusters=4,
        knn_query_sample=50,
    )
    assert rep["total_rows"] == 50
    wt = pq.read_table(out_dir / "sample_weights.parquet")
    assert wt.num_rows == 50
    assert (out_dir / "load_balancer_report.json").is_file()
    assert (out_dir / "load_balancer_config.json").is_file()

