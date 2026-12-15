"""Group prototype - Automated Abdominal CT Organ & Lesion Diagnostics.

ONE interface for the whole group (lectures 26 Nov and 3 Dec):
  * pick a member BY NAME (sidebar) -> pick one of their test images -> see the output
  * minimum output: segmentation mask + transparent outline over the original image
  * accuracy shown visually (green = ground truth, red = prediction as in brief 7.2, yellow = overlap)
    and as numbers (Dice, IoU)
  * each phase has its own page; several members' results can be overlaid to compare
Members are registered in group/members.yaml (see group/README.md). No HU anywhere:
every image is an 8-bit grey picture.

Run from the Implementation folder:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from group.registry import (get_result, ground_truth, list_images, load_members,  # noqa: E402
                            load_original, load_plugin)
from src.metrics import dice, iou, pixel_precision_recall  # noqa: E402
from src.viz import BLUE, GREEN, MEMBER_COLOURS, RED, YELLOW, agreement_overlay as _agreement, mask_image, \
    overlay_multi  # noqa: E402


def cli_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None, help="override member 1's image folder")
    args, _ = ap.parse_known_args(sys.argv[1:])
    return args


st.set_page_config(page_title="IPPR group prototype - abdominal CT", layout="wide")
st.markdown("""<style>
  div.block-container {padding-top: 2.2rem;}
  div[data-testid="stMetricValue"] {font-size: 1.6rem;}
  .legend span {display:inline-block; width:12px; height:12px; margin:0 4px 0 10px; border-radius:2px;}
  .verdict {padding: .6rem 1rem; border-radius: .5rem; font-weight: 600; margin-bottom: .6rem;}
  .good {background:#e3f5e8; color:#11622b;} .acceptable {background:#fff5d6; color:#7a5a00;}
  .poor {background:#fde4e4; color:#8a1c1c;}
</style>""", unsafe_allow_html=True)

ARGS = cli_args()
if ARGS.data_dir:                                   # member 1's plugin reads its own images from here
    os.environ["MEMBER1_DATA_DIR"] = ARGS.data_dir
MEMBERS = load_members(data_dir=ARGS.data_dir)
BY_ID = {m["id"]: m for m in MEMBERS}
ENABLED = [m for m in MEMBERS if m["enabled"]]
COLOUR = {m["id"]: MEMBER_COLOURS[i % len(MEMBER_COLOURS)] for i, m in enumerate(MEMBERS)}


def hexcol(c) -> str:
    return "#%02x%02x%02x" % tuple(c)


def member_name(mid: str) -> str:
    m = BY_ID[mid]
    return f"{m.get('name') or m['label']}  ·  {', '.join(m['organs'])}"


def short_name(mid: str) -> str:
    return BY_ID[mid].get("name") or BY_ID[mid]["label"]


# ---------------------------------------------------------------------------
# Cached data access
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def images_of(mid: str) -> pd.DataFrame:
    df = list_images(BY_ID[mid]).copy()
    if df.empty:
        return df
    df["is_test"] = df.split.eq("test")
    df["with_organ"] = df["has_liver"].astype(int) if "has_liver" in df else 1
    names = {}
    rd = BY_ID[mid]["results"]
    feats = rd / "features.csv" if rd else None
    if feats is not None and feats.exists():
        f = pd.read_csv(feats)
        if {"image_id", "Image"} <= set(f.columns):
            names = dict(zip(f.image_id, f.Image))
    df["name"] = [names.get(i, i) for i in df.image_id]
    return df.sort_values(["is_test", "with_organ", "image_id"], ascending=[False, False, True]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def original_of(mid: str, image_id: str) -> dict:
    return load_original(BY_ID[mid], image_id)


@st.cache_data(show_spinner="Running the pipeline...")
def result_of(mid: str, key: str, image_id, image: np.ndarray, spacing: float) -> dict:
    return get_result(BY_ID[mid], image_id, image, spacing)


@st.cache_data(show_spinner="Reviewing...")
def review_of(mid: str, image_id: str) -> dict:
    return load_plugin(BY_ID[mid]).review(image_id)


@st.cache_data(show_spinner="Running Phase 1...")
def phase1_of(mid: str, key: str, image: np.ndarray, gt) -> list:
    return load_plugin(BY_ID[mid]).phase1(image, gt)


@st.cache_data(show_spinner="Running Phase 2...")
def phase2_of(mid: str, key: str, image: np.ndarray, gt) -> list:
    return load_plugin(BY_ID[mid]).phase2(image, gt)


def img_key(image: np.ndarray) -> str:
    return hashlib.md5(image.tobytes()).hexdigest()


def run_member(mid: str, image_id, orig: dict) -> dict:
    return result_of(mid, f"{mid}:{image_id}:{img_key(orig['image'])}", image_id, orig["image"], orig["spacing"])


def read_csv(mid: str, name: str):
    rd = BY_ID[mid]["results"]
    f = rd / name if rd else None
    return pd.read_csv(f) if f is not None and f.exists() else None


def read_json(mid: str, name: str):
    rd = BY_ID[mid]["results"]
    f = rd / name if rd else None
    return json.loads(f.read_text()) if f is not None and f.exists() else None


def plugin_has(mid: str, fn: str) -> bool:
    p = load_plugin(BY_ID[mid])
    return p is not None and hasattr(p, fn)


def first(d: dict):
    return next(iter(d.values())) if d else None


# ---------------------------------------------------------------------------
# Sidebar: member by name + display settings + legend
# ---------------------------------------------------------------------------
if not ENABLED:
    st.error("No member is enabled in group/members.yaml.")
    st.stop()
if st.session_state.get("member") not in [m["id"] for m in ENABLED]:
    st.session_state["member"] = ENABLED[0]["id"]
with st.sidebar:
    st.selectbox("Member", [m["id"] for m in ENABLED], format_func=member_name, key="member",
                 help="Whose results to show. Every page follows this choice.")
MID = st.session_state["member"]
M = BY_ID[MID]
with st.sidebar.expander("Display settings"):
    PRED_NAME = st.radio("Prediction colour", ["Red", "Blue"], horizontal=True,
                         help="Red follows the brief (section 7.2); blue matches the lecturer's 3 Dec example.")
    ALPHA = st.slider("Outline opacity", 0.1, 1.0, 0.6, 0.05)
    THICK = st.slider("Outline width (px)", 1, 5, 2)
    SHOW_GT = st.checkbox("Show ground truth", value=True)
COL = RED if PRED_NAME == "Red" else BLUE          # single-member views: prediction colour
OVERLAP = YELLOW if PRED_NAME == "Red" else (0, 220, 220)
st.sidebar.markdown(
    f"<div class='legend'><b>Colours</b><br><span style='background:{hexcol(GREEN)}'></span>ground truth"
    f"<br><span style='background:{hexcol(COL)}'></span>prediction ({short_name(MID)})"
    f"<br><span style='background:{hexcol(OVERLAP)}'></span>overlap (correct)</div>", unsafe_allow_html=True)


def agreement_overlay(img, pred, gt, alpha: float = 0.45):
    """Accuracy map in the colours chosen in the sidebar."""
    out = _agreement(img, pred, gt, alpha, pred_colour=COL)
    if OVERLAP != YELLOW:                          # blue mode: overlap drawn cyan instead of yellow
        both = (np.asarray(pred, bool) & np.asarray(gt, bool)) if pred is not None and gt is not None else None
        if both is not None and both.any():
            base = _agreement(img, None, None, alpha).astype(np.float32)
            out[both] = np.clip((1 - alpha) * base[both] + alpha * np.array(OVERLAP, np.float32), 0, 255)
    return out


def legend_line():
    p = PRED_NAME.lower()
    o = "yellow" if OVERLAP == YELLOW else "cyan"
    st.caption(f"Green = ground truth · {p} = prediction · accuracy map: {o} = correct overlap, green = missed, "
               f"{p} = extra")


# ---------------------------------------------------------------------------
# Image selection shared by the pages
# ---------------------------------------------------------------------------
def current_image(key: str, allow_upload: bool = True):
    """Image picker with previous / next buttons. Returns (image_id or None, orig, gt)."""
    df = images_of(MID)
    up_key = f"upload_{MID}"
    if allow_upload:
        with st.expander("Or upload your own image (8-bit .png / .jpg)"):
            f = st.file_uploader("CT image", type=["png", "jpg", "jpeg", "bmp"], key=f"{key}_uploader",
                                 label_visibility="collapsed")
            if f is not None:
                st.session_state[up_key] = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
            if st.session_state.get(up_key) is not None and st.button("Use the member's images again",
                                                                       key=f"{key}_clear"):
                st.session_state[up_key] = None
                st.rerun()
        if st.session_state.get(up_key) is not None:
            st.info("Showing your uploaded image (no ground truth, so no Dice).")
            return None, {"image": st.session_state[up_key], "spacing": 1.0}, {}
    if df.empty:
        st.warning(f"No images found for {M['label']} in {M['images']}.")
        st.stop()
    sel_key = f"img_{MID}"
    ids = list(df.image_id)
    if st.session_state.get(sel_key) not in ids:
        st.session_state[sel_key] = ids[0]
    organ = M["organs"][0] if M["organs"] else "organ"
    labels = {r.image_id: f"{r.name}  ·  {'TEST' if r.is_test else 'train'}  ·  "
                          f"{'with ' + organ if r.with_organ else 'no ' + organ}  ·  {r.image_id}"
              for r in df.itertuples()}
    i = ids.index(st.session_state[sel_key])
    c0, c1, c2 = st.columns([1.4, 10, 1.4], vertical_alignment="bottom")
    if c0.button("Previous", key=f"{key}_prev", help="previous image", disabled=i == 0):
        st.session_state[sel_key] = ids[i - 1]
        st.rerun()
    if c2.button("Next", key=f"{key}_next", help="next image", disabled=i == len(ids) - 1):
        st.session_state[sel_key] = ids[i + 1]
        st.rerun()
    c1.selectbox(f"Image ({i + 1} of {len(ids)}) - test images first", ids, format_func=labels.get, key=sel_key)
    image_id = st.session_state[sel_key]
    return image_id, original_of(MID, image_id), ground_truth(M, image_id)


def open_image(image_id: str):
    st.session_state[f"img_{MID}"] = image_id
    st.session_state[f"upload_{MID}"] = None
    st.switch_page(PAGES["result"])


def outline(img, masks: dict, gt: dict, organs=None):
    """Ground truth (green) and prediction (red) outlines for the given organs (default: all).
    The first organ (the main organ) is drawn with the full line width, the others thinner."""
    organs = list(masks) if organs is None else organs
    main = next(iter(masks), None)
    rgb = img
    for o in organs:
        w = THICK if o == main else max(1, THICK - 1)
        layers = [(gt[o], GREEN)] if SHOW_GT and gt.get(o) is not None and gt[o].any() else []
        layers += [(masks[o], COL)] if o in masks else []
        rgb = overlay_multi(rgb, layers, ALPHA, w)
    return rgb


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def choose_member(mid: str):
    """Button callback: runs before the rerun, so it may change the sidebar widget's value."""
    st.session_state["member"] = mid
    st.session_state["goto"] = "tests"


def final_scores(mid: str) -> dict:
    """Headline numbers of one member from their results folder (empty if not run yet)."""
    out = {}
    s2, rec, m3 = read_csv(mid, "phase2_summary.csv"), read_json(mid, "phase2_recommended.json"), \
        read_json(mid, "phase3_metrics.json")
    if s2 is not None and "split" in s2:
        final = (rec or {}).get("final", {}).get("strategy", s2.strategy.iloc[0])
        t = s2[(s2.strategy == final) & s2.morphology.astype(bool) & (s2.split == "test")]
        if len(t):
            out.update(dice=float(t.dice_mean.iloc[0]), iou=float(t.iou_mean.iloc[0]), n=int(t.n_images.iloc[0]))
    if m3:
        lab = next(iter(m3))
        out.update(cls_label=lab, cls_acc=float(m3[lab][m3[lab]["chosen"]]["test"]["accuracy"]))
    return out


def page_home():
    st.title("Abdominal CT organ and lesion diagnostics")
    st.markdown("Group prototype for CT036-3-3-IPPR. **Choose a member** to see their segmentation results.")
    cols = st.columns(len(MEMBERS))
    for c, m in zip(cols, MEMBERS):
        with c.container(border=True):
            st.markdown(f"<span style='color:{hexcol(COLOUR[m['id']])};font-size:1.6rem'>●</span> "
                        f"<b style='font-size:1.2rem'>{m.get('name') or m['label']}</b>", unsafe_allow_html=True)
            st.caption(f"Organ: {', '.join(m['organs']) or '-'}")
            if m["enabled"]:
                sc = final_scores(m["id"])
                st.metric("Test Dice", f"{sc['dice']:.3f}" if "dice" in sc else "-",
                          help="Average Dice on the member's test images (overlap of prediction and ground truth)")
                st.button("Open results", key=f"pick_{m['id']}", type="primary" if m["id"] == MID else "secondary",
                          on_click=choose_member, args=(m["id"],), width="stretch")
            else:
                st.metric("Test Dice", "-")
                st.button("Not added yet", key=f"pick_{m['id']}", disabled=True, width="stretch")
    if st.session_state.pop("goto", None) == "tests":
        st.switch_page(PAGES["tests"])

    st.subheader("How to use")
    h = st.columns(3)
    h[0].info("**1 · Choose a member**  \nwith a card above or the *Member* box in the sidebar.")
    h[1].info("**2 · Open a test image**  \non *Test images*: each card shows the outline and its Dice.")
    h[2].info("**3 · Read the result**  \nmask, outline over the original, accuracy and why it is good or bad.")
    st.caption("The *How it works* pages in the sidebar show each phase in detail (tables, figures, all algorithms "
               "on one image). *Compare members* overlays several members' results on one image.")

    sc = final_scores(MID)
    st.subheader(f"{short_name(MID)} at a glance")
    c = st.columns(4)
    if "dice" in sc:
        c[0].metric("Test Dice (segmentation)", f"{sc['dice']:.3f}", "meets 75 %" if sc["dice"] >= 0.75 else
                    "below 75 %", delta_color="normal" if sc["dice"] >= 0.75 else "inverse")
        c[1].metric("Test IoU", f"{sc['iou']:.3f}")
        c[2].metric("Test images with organ", sc["n"])
    if "cls_acc" in sc:
        c[3].metric(f"{sc['cls_label'].capitalize()} detection accuracy", f"{sc['cls_acc']:.0%}")
    if plugin_has(MID, "summary"):
        st.dataframe(pd.DataFrame(list(load_plugin(M).summary().items()), columns=["step", "choice"]),
                     hide_index=True, width="stretch")


VERDICT_LABEL = {"good": "Good", "acceptable": "Acceptable", "poor": "Poor"}


def page_tests():
    st.title(f"{short_name(MID)} · test images")
    st.caption("Click **Open** under an image to see its full result. The verdict and the reason are the material "
               "for the video.")
    df = images_of(MID)
    test = df[df.is_test] if df.is_test.any() else df
    organ = M["organs"][0] if M["organs"] else "organ"
    has_rv = plugin_has(MID, "review")
    rows = []
    with st.spinner("Reviewing the test images..."):
        for r in test.itertuples():
            row = {"image": r.name, "image_id": r.image_id, "with_organ": int(r.with_organ)}
            o = original_of(MID, r.image_id)
            res, g = run_member(MID, r.image_id, o), ground_truth(M, r.image_id)
            pm_, gm = first(res["masks"]), first(g)
            if gm is not None and gm.any() and pm_ is not None:
                row.update({"Dice": dice(pm_, gm), "IoU": iou(pm_, gm)})
            if has_rv:
                v = review_of(MID, r.image_id)
                row.update({"verdict": v.get("verdict"), "pred_organ": v.get("pred_liver"), "organ true/pred": f"{v.get('has_liver')} / {v.get('pred_liver')}",
                            "tumour true/pred": f"{v.get('has_tumour')} / {v.get('pred_tumour')}",
                            "reason": v.get("reasons")})
            rows.append(row)
    t = pd.DataFrame(rows)
    if t.empty:
        st.info("No test images found.")
        return
    c = st.columns(3)
    if "Dice" in t and t.Dice.notna().any():
        c[0].metric("Mean Dice", f"{t.Dice.mean():.3f}", help="average over the test images that contain the organ")
        c[1].metric("Mean IoU", f"{t.IoU.mean():.3f}")
    if "verdict" in t:
        c[2].metric("Good / acceptable / poor", " / ".join(str(int((t.verdict == v).sum()))
                                                            for v in ("good", "acceptable", "poor")))
    legend_line()
    tabs = st.tabs([f"With {organ} ({int(t.with_organ.sum())})", f"Without {organ} ({int((t.with_organ == 0).sum())})",
                    "Table"])
    for tab, sub in zip(tabs[:2], (t[t.with_organ == 1], t[t.with_organ == 0])):
        with tab:
            ncol = 5
            for start in range(0, len(sub), ncol):
                cols = st.columns(ncol)
                for col, r in zip(cols, sub.iloc[start:start + ncol].itertuples()):
                    o = original_of(MID, r.image_id)
                    res = run_member(MID, r.image_id, o)
                    gm, pm_ = first(ground_truth(M, r.image_id)), first(res["masks"])
                    with col.container(border=True):
                        if gm is not None and gm.any():
                            st.image(agreement_overlay(o["image"], pm_, gm), width="stretch")
                        else:
                            st.image(outline(o["image"], res["masks"], {}), width="stretch")
                        v = getattr(r, "verdict", None)
                        if "Dice" in t and pd.notna(r.Dice):
                            score = f"Dice {r.Dice:.2f}"
                        elif "pred_organ" in t and pd.notna(r.pred_organ):
                            score = f"classifier: {'organ found' if int(r.pred_organ) else 'no organ'}"
                        else:
                            score = "organ found" if pm_ is not None and pm_.any() else "nothing found"
                        st.markdown(f"**{r.image}** · {score}" + (f" · {VERDICT_LABEL[v]}" if v in VERDICT_LABEL else ""))
                        if st.button("Open", key=f"open_{r.image_id}", width="stretch"):
                            open_image(r.image_id)
    with tabs[2]:
        st.dataframe(t.drop(columns=["with_organ", "pred_organ"], errors="ignore").round(3), hide_index=True,
                     column_config={"reason": st.column_config.TextColumn(width="large"), "image_id": None})


def page_help():
    st.title("How to use")
    st.markdown("""
**Navigation (left sidebar)**

| Section | Page | What you see |
|---|---|---|
| Start | **Home** | member cards (choose by name), headline numbers |
| Results | **Test images** | every test image with its outline, Dice and verdict - click *Open* |
| Results | **Image viewer** | one image: original → mask → outline → accuracy map, Dice / IoU, the reason, features. Previous / Next step through images; you can also upload an image |
| Results | **Compare members** | several members' results overlaid on the same original image |
| How it works | **Phase 1 · Enhancement** | the six algorithms, average PSNR / CNR table, all six on one image |
| How it works | **Phase 2 · Segmentation** | the two algorithms, average Dice / IoU table (target ≥ 75 %), both on one image |
| How it works | **Phase 3 · Features** | feature importance, the Excel feature table, classification, the group table |

**Colours**: green = ground truth, red = prediction (brief section 7.2; switch to blue under *Display
settings*). In the accuracy map yellow = correct overlap, green = missed organ, red = extra area. On
*Compare members* each member has their own colour. **Dice** = 2·|overlap| / (|prediction| + |ground truth|):
1.0 means the two outlines match exactly.

**Display settings** (sidebar): outline opacity and width, ground truth on/off.

Images are ordinary 8-bit greyscale pictures - the program never uses Hounsfield units.
""")


def page_result():
    t1, t2 = st.columns([5, 1], vertical_alignment="bottom")
    t1.title(f"{short_name(MID)} · image viewer")
    if t2.button("Back to test images", width="stretch"):
        st.switch_page(PAGES["tests"])
    image_id, orig, gt = current_image("res")
    res = run_member(MID, image_id, orig)
    img = orig["image"]
    if not res["masks"]:
        st.warning(f"{M['label']} has no plugin and no pre-computed mask for this image.")
        st.stop()
    organs = list(res["masks"])
    view = organs[0]
    if len(organs) > 1:                       # brief 7.2: each organ separately, and all organs together
        view = st.segmented_control("Organ", organs + ["all organs"], default=organs[0], key="organ_view") \
            or organs[0]
    shown = organs if view == "all organs" else [view]
    metric_organ = organs[0] if view == "all organs" else view
    pm_, gm = res["masks"][metric_organ], gt.get(metric_organ)

    rv = review_of(MID, image_id) if image_id is not None and plugin_has(MID, "review") else None
    if rv and rv.get("verdict") in ("good", "acceptable", "poor"):
        reasons = "".join(f"<li>{x}</li>" for x in str(rv.get("reasons", "")).split("; ") if x)
        st.markdown(f"<div class='verdict {rv['verdict']}'>{rv['verdict'].capitalize()} result"
                    f"<ul style='font-weight:400;margin:.3rem 0 0 0'>{reasons}</ul></div>", unsafe_allow_html=True)

    c = st.columns(5)
    tag = f" ({metric_organ})" if len(organs) > 1 else ""
    if gm is not None and gm.any():
        p, r = pixel_precision_recall(pm_, gm)
        c[0].metric("Dice" + tag, f"{dice(pm_, gm):.3f}", help="overlap of the green and red outlines: 2|A∩B| / (|A|+|B|)")
        c[1].metric("IoU" + tag, f"{iou(pm_, gm):.3f}", help="|A∩B| / |A∪B|")
        c[2].metric("Precision", f"{p:.2f}", help="share of the predicted area that is really organ")
        c[3].metric("Recall", f"{r:.2f}", help="share of the real organ that was found")
    elif gm is not None:
        c[0].metric("Dice" + tag, "n/a", help=f"this image has no {metric_organ}, so Dice is undefined")
    if res["info"].get("Note"):
        st.warning(f"Phase 3: {res['info']['Note']}.")
    if "Diagnosis" in res["info"]:
        c[4].markdown(f"<div style='font-size:.875rem'>Diagnosis</div><div style='font-size:1.15rem;"
                      f"font-weight:600;line-height:1.3'>{res['info']['Diagnosis']}</div>", unsafe_allow_html=True)

    cols = st.columns(4)
    cols[0].image(img, caption="1 · original image", width="stretch")
    union = np.any([res["masks"][o] for o in shown], axis=0)
    cols[1].image(mask_image(union), caption=f"2 · segmentation mask ({', '.join(shown)})", width="stretch")
    cols[2].image(outline(img, res["masks"], gt, shown), caption="3 · outline over the original", width="stretch")
    if gm is not None:
        cols[3].image(agreement_overlay(img, pm_, gm, ALPHA * 0.75), caption=f"4 · accuracy map ({metric_organ})",
                      width="stretch")
    legend_line()

    tabs = st.tabs(["Processing steps", "Features and classification"])
    with tabs[0]:
        steps = res.get("steps", {})
        sc = st.columns(len(steps) + 1)
        for col, (t, im) in zip(sc, steps.items()):
            col.image(mask_image(im) if im.dtype == bool else im, caption=t, width="stretch")
        sc[-1].image(mask_image(res["masks"][organs[0]]), caption="Phase 2: final mask (after morphology)",
                     width="stretch")
    with tabs[1]:
        st.dataframe(pd.DataFrame({"item": list(res["info"]), "value": [str(v) for v in res["info"].values()]}),
                     hide_index=True)
        if res.get("features"):
            f = res["features"]
            st.dataframe(pd.DataFrame({"column": [f"F{i + 1}" for i in range(len(f))], "feature": list(f),
                                       "value": [round(float(v), 4) for v in f.values()]}),
                         hide_index=True, height=300)


def page_phase1():
    st.title("Phase 1 · Enhancement")
    st.caption("Six algorithms (2 histogram, 2 spatial, 2 frequency), each applied to the original image. "
               "Average PSNR (closeness to the original) and CNR (liver vs surroundings); the best goes to Phase 2.")
    s = read_csv(MID, "phase1_summary.csv")
    if s is not None:
        split = st.segmented_control("Images", ["train", "test"], default="train", key="p1split") or "train"
        t = s[s.split == split]
        cols = ["category", "algorithm", "n_images", "psnr_mean", "cnr_mean", "cnr_gain_pct", "edge_kept_pct",
                "selected_by_rule"]
        st.dataframe(t[[c for c in cols if c in t]].round(3), hide_index=True,
                     column_config={"selected_by_rule": st.column_config.CheckboxColumn("selected")})
        fig = M["results"] / "fig" / "phase1_summary.png"
        if fig.exists():
            st.image(str(fig), width="stretch")
    if plugin_has(MID, "phase1"):
        st.subheader("All six on one image")
        image_id, orig, gt = current_image("p1")
        rows = phase1_of(MID, img_key(orig["image"]), orig["image"], first(gt))
        cols = st.columns(4)
        cols[0].image(orig["image"], caption="original", width="stretch")
        for k, r in enumerate(rows, start=1):
            cap = f"{r['label']}{' (selected)' if r['selected'] else ''} ({r['category']}) · PSNR {r['psnr']:.1f} dB" + \
                  (f" · CNR {r['cnr']:.2f}" if "cnr" in r else "")
            cols[k % 4].image(r["image"], caption=cap, width="stretch")
        st.caption("(selected) = the algorithm taken into Phase 2")


def page_phase2():
    st.title("Phase 2 · Segmentation")
    st.caption("Two algorithms from two categories on the Phase 1 output, validated with average Dice and IoU "
               "(target ≥ 75 %). The most important part of the assignment.")
    s = read_csv(MID, "phase2_summary.csv")
    if s is not None:
        show = s[["split", "strategy", "morphology", "n_images", "dice_mean", "dice_sd", "iou_mean", "meets_75pct"]]
        st.dataframe(show.round(3), hide_index=True)
        c = st.columns(2)
        for col, fn in zip(c, ("phase2_boxplot.png", "phase2_se_sweep.png")):
            f = M["results"] / "fig" / fn
            if f.exists():
                col.image(str(f), width="stretch")
        ab = read_csv(MID, "phase2_input_ablation.csv")
        if ab is not None:
            with st.expander("Which Phase 1 output is the best segmentation input? (mean Dice)"):
                st.dataframe(ab.groupby(["input", "strategy", "split"]).dice.mean().unstack(["strategy", "split"])
                             .round(3))
    if plugin_has(MID, "phase2"):
        st.subheader("Both algorithms on one image")
        image_id, orig, gt = current_image("p2")
        g = first(gt)
        rows = phase2_of(MID, img_key(orig["image"]), orig["image"], g)
        cols = st.columns(len(rows))
        for col, r in zip(cols, rows):
            d = f" · Dice {r['dice']:.3f} · IoU {r['iou']:.3f}" if "dice" in r else ""
            col.image(outline(orig["image"], {"m": r["mask"]}, gt), width="stretch",
                      caption=f"{'Final - ' if r['final'] else ''}{r['name']}: {r['label']} ({r['category']}){d}")
            if g is not None and g.any():
                col.image(agreement_overlay(orig["image"], r["mask"], g), width="stretch", caption="accuracy map")
        legend_line()
    figs = sorted((M["results"] / "fig").glob("phase2_morphology_*.png")) if M["results"] else []
    if figs:
        with st.expander("Morphology steps (custom structuring elements)"):
            st.image(str(figs[0]), width="stretch")


def page_phase3():
    st.title("Phase 3 · Features and classification")
    st.caption("At least 10 features per image → Excel table (rows = images, columns F1…Fn, then organ columns "
               "1/0) → classification. The lecturer: feature extraction matters more than the classifier.")
    rd = M["results"]
    xl = sorted(rd.glob(f"{MID}_features.xlsx")) if rd else []
    sheets = pd.read_excel(xl[0], sheet_name=None) if xl else {}
    tabs = st.tabs(["Feature importance", "Feature table (Excel)", "Classification", "Group table"])
    with tabs[0]:
        f = rd / "fig" / "phase3_feature_importance.png" if rd else None
        if f is not None and f.exists():
            st.image(str(f), width="stretch")
        imp = read_csv(MID, "feature_importance.csv")
        if imp is not None:
            st.dataframe(imp.round(3), hide_index=True)
    with tabs[1]:
        if "features" in sheets:
            st.dataframe(sheets["features"], hide_index=True, height=360)
            with st.expander("Feature key (F1 … Fn)"):
                st.dataframe(sheets.get("feature_key"), hide_index=True)
            st.download_button("Download the Excel table", xl[0].read_bytes(), file_name=xl[0].name)
        else:
            st.info("Run experiments/run_phase3.py to create the Excel table.")
    with tabs[2]:
        if "metrics" in sheets:
            st.dataframe(sheets["metrics"].drop(columns=["best_params"], errors="ignore").round(3), hide_index=True)
        cm = sorted((rd / "fig").glob("phase3_confusion_*.png")) if rd else []
        if cm:
            cols = st.columns(len(cm))
            for col, f in zip(cols, cm):
                col.image(str(f), width="stretch")
        if "test_predictions" in sheets:
            st.dataframe(sheets["test_predictions"], hide_index=True)
    with tabs[3]:
        st.markdown("The whole group agrees on the same feature columns; each member adds **40 training records** "
                    "(≥ 160 rows). Proposed features: `group/FEATURES.md`.")
        rows = []
        for m in MEMBERS:
            f = (m["results"] / f"{m['id']}_group_rows.csv") if m["results"] else None
            rows.append({"member": m.get("name") or m["label"],
                         "records": len(pd.read_csv(f)) if f is not None and f.exists() else 0})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        if st.button("Build the group table now"):
            import subprocess
            out = subprocess.run([sys.executable, str(ROOT / "group" / "build_group_table.py")],
                                 capture_output=True, text=True, cwd=ROOT)
            st.code(out.stdout + out.stderr)
        gt_f = ROOT / "group" / "group_features.xlsx"
        if gt_f.exists():
            st.dataframe(pd.read_excel(gt_f), hide_index=True, height=300)
            st.download_button("Download the group table", gt_f.read_bytes(), file_name=gt_f.name)


def page_compare():
    st.title("Compare members")
    st.caption("One original image, several members' results on top of it - each member in their own colour.")
    image_id, orig, gt = current_image("cmp")
    chosen = st.multiselect("Members to overlay", [m["id"] for m in ENABLED], default=[m["id"] for m in ENABLED],
                            format_func=member_name)
    layers, rows, results = [], [], {}
    for mid in chosen:
        own = mid == MID
        if own or plugin_has(mid, "segment"):
            r = run_member(mid, image_id if own else None, orig)
        else:
            r = {"masks": {}, "source": "none"}
        results[mid] = r
        if not r["masks"]:
            rows.append({"member": short_name(mid), "organ": "-", "note": "no plugin: cannot run on this image"})
            continue
        for organ, mk in r["masks"].items():
            layers.append((mk, COLOUR[mid]))
            row = {"member": short_name(mid), "organ": organ, "area (px)": int(mk.sum())}
            if organ in gt and gt[organ].any():
                row["Dice vs ground truth"] = round(dice(mk, gt[organ]), 3)
            rows.append(row)
    if SHOW_GT:
        layers = [(g, GREEN) for g in gt.values() if g.any()] + layers
    c1, c2 = st.columns([3, 2])
    c1.image(overlay_multi(orig["image"], layers, ALPHA, THICK), width="stretch")
    with c2:
        st.markdown("<div class='legend'>" + "".join(
            f"<span style='background:{hexcol(COLOUR[mid])}'></span>{short_name(mid)}" for mid in chosen)
            + f"<span style='background:{hexcol(GREEN)}'></span>ground truth</div>", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        ids = [i for i in chosen if results[i].get("masks")]
        pairs = [{"pair": f"{short_name(a)} vs {short_name(b)}", "organ": o,
                  "agreement (Dice)": round(dice(results[a]["masks"][o], results[b]["masks"][o]), 3)}
                 for k, a in enumerate(ids) for b in ids[k + 1:]
                 for o in set(results[a]["masks"]) & set(results[b]["masks"])]
        if pairs:
            st.markdown("**Agreement between members**")
            st.dataframe(pd.DataFrame(pairs), hide_index=True)
        if len(ENABLED) == 1:
            st.info("Only one member is added so far - teammates join via group/README.md.")


_START = os.environ.get("IPPR_APP_PAGE", "home")         # only used by the automated app tests
_DEFS = {
    "Start": [("home", page_home, "Home", None, "home"), ("help", page_help, "How to use", None, "help")],
    "Results": [("tests", page_tests, "Test images", None, "tests"),
                ("result", page_result, "Image viewer", None, "viewer"),
                ("cmp", page_compare, "Compare members", None, "compare")],
    "How it works": [("p1", page_phase1, "Phase 1 · Enhancement", None, "phase1"),
                     ("p2", page_phase2, "Phase 2 · Segmentation", None, "phase2"),
                     ("p3", page_phase3, "Phase 3 · Features", None, "phase3")],
}
PAGES = {k: st.Page(fn, title=t, url_path=u, default=(k == _START))
         for sec in _DEFS.values() for k, fn, t, i, u in sec}
st.navigation({sec: [PAGES[k] for k, *_ in items] for sec, items in _DEFS.items()}, position="sidebar").run()
