"""
Figure Intelligence Service (Phase 6).

Provides:
- Enhanced raster + conservative vector-region extraction via PyMuPDF
- Visual quality filtering (tiny icons, blank images, repeated logos/headers,
  exact SHA-256 content hashes, filter-reason tracking)
- Spatial figure-caption association (above/below, multi-line, multi-column,
  subfigures like Figure 5(a)) without inventing captions or figure numbers
- Conservative caption-keyword visual type classification (`classification_method="caption_heuristic"`)
- Figure-to-chunk association (explicit Figure N cross-page mentions + same-page/section proximity)

Never modifies original uploaded PDFs.
"""

import hashlib
import io
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pymupdf
from PIL import Image

from app.core.config import IMAGES_DIR, STORAGE_DIR

logger = logging.getLogger(__name__)

VISUAL_PROCESSING_VERSION = "phase6-v1"

MIN_IMAGE_WIDTH = 70
MIN_IMAGE_HEIGHT = 70
MIN_FILE_SIZE_BYTES = 800
MIN_VECTOR_REGION_W = 90
MIN_VECTOR_REGION_H = 70
MAX_VECTOR_PAGE_COVERAGE = 0.85

# Caption pattern matching: Figure 1, Fig. 2.3, FIGURE 4-1, Figure 5(a), Diagram 2, Graph 3, Illustration 4, Chart 1
CAPTION_RE = re.compile(
    r"^\s*(?:FIGURE|Figure|Fig\.?|Diagram|Graph|Illustration|Chart)\s*"
    r"(\d+(?:[\.\-]\d+)*(?:\s*\([a-zA-Z0-9]+\))?)\s*[:\.\-–—]?\s*(.*)$",
    re.IGNORECASE,
)

# Inline mention pattern for figure-to-chunk cross-page association
INLINE_FIG_MENTION_RE = re.compile(
    r"\b(?:Figure|Fig\.?|Diagram|Graph|Illustration|Chart)\s*"
    r"(\d+(?:[\.\-]\d+)*(?:\s*\([a-zA-Z0-9]+\))?)",
    re.IGNORECASE,
)

# Conservative caption-keyword visual classification (NOT pixel-level CV!)
_TYPE_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("flowchart", ("flowchart", "flow chart", "decision flow", "workflow")),
    ("network_topology", ("topology", "handshake", "packet", "router", "subnet", "osi", "tcp", "udp", "client-server")),
    ("architecture", ("architecture", "pipeline", "block diagram", "layer", "stack", "kernel", "mmu", "tlb")),
    ("graph", ("graph", "curve", "plot", "sawtooth", "roc", "precision-recall", "loss vs", "scatter")),
    ("chart", ("chart", "histogram", "bar chart", "pie chart", "distribution")),
    ("mathematical_illustration", ("triangle", "vector", "matrix", "geometry", "projection", "hyperplane", "contour", "gradient")),
    ("screenshot", ("screenshot", "terminal", "console", "ui", "interface")),
    ("table_image", ("table",)),
    ("photograph", ("photo", "photograph", "microscope", "portrait")),
    ("diagram", ("diagram", "illustration", "schematic", "structure", "overview", "figure", "fig")),
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_blank_image(pil_img: Image.Image) -> bool:
    """Detect nearly single-color / blank images cheaply via grayscale std-dev."""
    try:
        gray = pil_img.convert("L").resize((64, 64))
        arr = np.asarray(gray, dtype=np.float32)
        return float(arr.std()) < 3.5
    except Exception:
        return False


def classify_visual_type(caption: Optional[str], surrounding_text: str = "") -> Tuple[str, str]:
    """
    Conservatively classify visual type from caption keywords ONLY (no fake CV claims).
    Returns (visual_type, classification_method).
    """
    source = (caption or "").strip()
    if not source:
        return "unknown", "none"
    low = source.lower()
    for vtype, cues in _TYPE_RULES:
        if any(re.search(rf"\b{re.escape(cue)}\b", low) for cue in cues):
            return vtype, "caption_heuristic"
    return "unknown", "caption_heuristic"


def extract_figure_number(caption: Optional[str]) -> Optional[str]:
    if not caption:
        return None
    m = CAPTION_RE.match(caption.strip())
    if m:
        return re.sub(r"\s+", "", m.group(1))
    m2 = INLINE_FIG_MENTION_RE.search(caption)
    if m2:
        return re.sub(r"\s+", "", m2.group(1))
    return None


def _extract_caption_blocks(page: pymupdf.Page) -> List[Dict[str, Any]]:
    """Extract candidate caption text blocks (supporting multi-line captions) with bounding boxes."""
    blocks = page.get_text("blocks") or []
    captions: List[Dict[str, Any]] = []
    for b in blocks:
        # tuple: (x0, y0, x1, y1, text, block_no, block_type)
        if len(b) < 7 or b[6] != 0:
            continue
        raw_txt = re.sub(r"\s+", " ", str(b[4] or "")).strip()
        if not raw_txt:
            continue
        m = CAPTION_RE.match(raw_txt)
        if m:
            fig_num = re.sub(r"\s+", "", m.group(1))
            captions.append({
                "figure_number": fig_num,
                "caption_text": raw_txt[:400],
                "bbox": [round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[2]), 2), round(float(b[3]), 2)],
            })
    return captions


def _horizontal_overlap_ratio(a: List[float], b: List[float]) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    min_w = max(1.0, min(a[2] - a[0], b[2] - b[0]))
    return inter / min_w


def associate_captions_with_figures(
    figure_bboxes: List[Optional[List[float]]],
    caption_blocks: List[Dict[str, Any]],
    page_height: float,
) -> List[Dict[str, Any]]:
    """
    Spatially associate figure bounding boxes with detected caption blocks (below preferred,
    above supported), respecting multi-column horizontal alignment.
    Never invents captions or figure numbers.
    """
    used_caps = set()
    results: List[Dict[str, Any]] = []
    max_v_dist = max(90.0, page_height * 0.14)

    for fbox in figure_bboxes:
        if not fbox:
            results.append({
                "original_caption": None,
                "figure_number": None,
                "caption_bbox": None,
                "caption_association_method": "none",
                "caption_confidence": 0.0,
            })
            continue

        best_idx = None
        best_score = 1e9
        best_method = "none"
        best_conf = 0.0

        for idx, cap in enumerate(caption_blocks):
            if idx in used_caps:
                continue
            cbox = cap["bbox"]
            h_ov = _horizontal_overlap_ratio(fbox, cbox)
            # Reject captions sitting in a completely different column
            if h_ov < 0.2:
                continue
            # Distance below figure vs above figure
            dist_below = cbox[1] - fbox[3]
            dist_above = fbox[1] - cbox[3]
            if -8.0 <= dist_below <= max_v_dist:
                score = abs(dist_below)
                if score < best_score:
                    best_score = score
                    best_idx = idx
                    best_method = "below_spatial"
                    best_conf = round(max(0.45, min(0.95, 1.0 - (score / (max_v_dist * 1.4)))), 2)
            elif -8.0 <= dist_above <= max_v_dist * 0.85:
                score = abs(dist_above) + 8.0  # slight preference for below
                if score < best_score:
                    best_score = score
                    best_idx = idx
                    best_method = "above_spatial"
                    best_conf = round(max(0.40, min(0.90, 0.95 - (score / (max_v_dist * 1.4)))), 2)

        if best_idx is not None:
            used_caps.add(best_idx)
            chosen = caption_blocks[best_idx]
            results.append({
                "original_caption": chosen["caption_text"],
                "figure_number": chosen["figure_number"],
                "caption_bbox": chosen["bbox"],
                "caption_association_method": best_method,
                "caption_confidence": best_conf,
            })
        else:
            results.append({
                "original_caption": None,
                "figure_number": None,
                "caption_bbox": None,
                "caption_association_method": "none",
                "caption_confidence": 0.0,
            })

    return results


def _cluster_vector_drawings(
    page: pymupdf.Page,
    raster_bboxes: List[List[float]],
    caption_blocks: Optional[List[Dict[str, Any]]] = None,
) -> List[List[float]]:
    """
    Conservatively cluster PDF vector drawing instructions into academic figure regions.
    Skips tiny ornaments, single thin lines, header/footer rules, full-page frames, and
    boxes already covered by extracted raster images. Avoids merging two separate
    figures across an intervening caption block, and includes a caption-anchored fallback
    when side-by-side protocol/layer diagrams split too narrowly.
    """
    drawings = page.get_drawings() or []
    pw = float(page.rect.width or 1.0)
    ph = float(page.rect.height or 1.0)
    page_area = pw * ph

    rects: List[Tuple[pymupdf.Rect, int]] = []
    for d in drawings:
        r = d.get("rect")
        if r is None:
            continue
        rr = pymupdf.Rect(r)
        if rr.is_empty or rr.is_infinite:
            continue
        # Skip thin page-wide divider lines and full-page border boxes
        if rr.height < 3.0 and rr.width > pw * 0.4:
            continue
        if rr.width * rr.height > page_area * 0.80:
            continue
        # Skip header / footer bands
        if rr.y1 < ph * 0.05 or rr.y0 > ph * 0.95:
            continue
        sub_items = len(d.get("items") or [])
        rects.append((rr, max(1, sub_items)))

    cap_ys = [
        (float(c["bbox"][1]), float(c["bbox"][3]))
        for c in (caption_blocks or [])
        if c.get("bbox")
    ]

    def _separated_by_caption(a: pymupdf.Rect, b: pymupdf.Rect) -> bool:
        lo_y = min(a.y1, b.y1)
        hi_y = max(a.y0, b.y0)
        if lo_y > hi_y:
            return False
        for cy0, cy1 in cap_ys:
            if cy0 >= lo_y - 4.0 and cy1 <= hi_y + 4.0:
                return True
        return False

    # Union nearby drawing rects (padding=28pt keeps multi-column stacks like TCP/IP
    # and OSI reference models unified) while never merging across a figure caption.
    pad = 28.0
    clusters: List[Tuple[pymupdf.Rect, int]] = []
    for rr, item_cnt in rects:
        merged = False
        for i, (cr, cnt) in enumerate(clusters):
            if _separated_by_caption(cr, rr):
                continue
            expanded = pymupdf.Rect(cr.x0 - pad, cr.y0 - pad, cr.x1 + pad, cr.y1 + pad)
            if expanded.intersects(rr):
                clusters[i] = (cr | rr, cnt + item_cnt)
                merged = True
                break
        if not merged:
            clusters.append((rr, item_cnt))

    # Second merge pass for chained components
    changed = True
    while changed:
        changed = False
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                ci, ni = clusters[i]
                cj, nj = clusters[j]
                if _separated_by_caption(ci, cj):
                    continue
                exp_i = pymupdf.Rect(ci.x0 - pad, ci.y0 - pad, ci.x1 + pad, ci.y1 + pad)
                if exp_i.intersects(cj):
                    clusters[i] = (ci | cj, ni + nj)
                    clusters.pop(j)
                    changed = True
                    break
            if changed:
                break

    def _overlaps_existing(box: List[float], existing: List[List[float]], thresh: float = 0.45) -> bool:
        b_area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
        for rb in existing:
            ix = max(0.0, min(box[2], rb[2]) - max(box[0], rb[0]))
            iy = max(0.0, min(box[3], rb[3]) - max(box[1], rb[1]))
            if (ix * iy) > thresh * b_area:
                return True
        return False

    accepted: List[List[float]] = []
    for cr, cnt in clusters:
        w, h = cr.width, cr.height
        # Require at least 2 drawing primitives (rejects single box border or lone line)
        if cnt < 2:
            continue
        if w < MIN_VECTOR_REGION_W or h < MIN_VECTOR_REGION_H:
            continue
        if (w * h) > page_area * MAX_VECTOR_PAGE_COVERAGE:
            continue
        box = [round(max(0.0, cr.x0 - 8), 2), round(max(0.0, cr.y0 - 8), 2), round(min(pw, cr.x1 + 8), 2), round(min(ph, cr.y1 + 8), 2)]
        if not _overlaps_existing(box, raster_bboxes, thresh=0.5):
            accepted.append(box)

    # Caption-anchored fallback: if a Figure N caption has >=2 drawing primitives
    # above it (bounded below any previous caption) not yet captured, extract that box.
    all_taken = list(raster_bboxes) + list(accepted)
    for idx_c, cap in enumerate(caption_blocks or []):
        cbox = cap.get("bbox")
        if not cbox:
            continue
        cy0 = float(cbox[1])
        # Check if any existing figure sits just above this caption already
        already_has_fig = False
        for eb in all_taken:
            if eb[3] <= cy0 + 12.0 and (cy0 - eb[3]) <= max(90.0, ph * 0.14):
                already_has_fig = True
                break
        if already_has_fig:
            continue
        prev_cap_y1 = max(
            [float(c["bbox"][3]) for j, c in enumerate(caption_blocks or []) if j != idx_c and c.get("bbox") and float(c["bbox"][3]) < cy0 - 15.0],
            default=ph * 0.05,
        )
        zone_top = max(prev_cap_y1 + 6.0, cy0 - ph * 0.45)
        zone_rects = [
            (rr, cnt) for rr, cnt in rects
            if rr.y0 >= zone_top - 4.0 and rr.y1 <= cy0 + 4.0
        ]
        if sum(cnt for _, cnt in zone_rects) >= 2:
            union_r = zone_rects[0][0]
            for rr, _ in zone_rects[1:]:
                union_r = union_r | rr
            if union_r.width >= 45 and union_r.height >= 45 and (union_r.width * union_r.height) <= page_area * 0.78:
                fbox = [
                    round(max(0.0, union_r.x0 - 8), 2),
                    round(max(0.0, union_r.y0 - 8), 2),
                    round(min(pw, union_r.x1 + 8), 2),
                    round(min(ph, union_r.y1 + 8), 2),
                ]
                if not _overlaps_existing(fbox, all_taken, thresh=0.45):
                    accepted.append(fbox)
                    all_taken.append(fbox)

    # Expand each accepted vector box to include adjacent diagram labels (e.g. "Layer 7",
    # "OSI", "TCP/IP", "Not present in the model") without swallowing captions or body paragraphs.
    text_blocks = [
        b for b in (page.get_text("blocks") or [])
        if len(b) >= 7 and b[6] == 0 and str(b[4] or "").strip()
    ]
    cap_rects = [pymupdf.Rect(c["bbox"]) for c in (caption_blocks or []) if c.get("bbox")]
    expanded_accepted: List[List[float]] = []
    for box in accepted:
        r = pymupdf.Rect(box)
        label_pad_y = 22.0
        for b in text_blocks:
            br = pymupdf.Rect(b[0], b[1], b[2], b[3])
            txt_clean = re.sub(r"\s+", " ", str(b[4] or "")).strip()
            # Never swallow figure captions or long running prose paragraphs
            if any(br.intersects(cr) for cr in cap_rects):
                continue
            if len(txt_clean) > 80:
                continue
            # Side labels (same vertical band, within 80pt left/right)
            same_v = br.y1 >= r.y0 - 6.0 and br.y0 <= r.y1 + 6.0
            near_h = br.x1 >= r.x0 - 80.0 and br.x0 <= r.x1 + 80.0
            # Top short column headers like "OSI" / "TCP/IP" (within 22pt above box)
            just_above = (r.y0 - label_pad_y) <= br.y1 <= r.y0 + 4.0 and br.x1 >= r.x0 - 20.0 and br.x0 <= r.x1 + 20.0
            if (same_v and near_h) or just_above:
                r = r | br
        expanded_accepted.append([
            round(max(0.0, r.x0 - 8.0), 2),
            round(max(0.0, r.y0 - 8.0), 2),
            round(min(pw, r.x1 + 8.0), 2),
            round(min(ph, r.y1 + 8.0), 2),
        ])

    return expanded_accepted


def extract_figures_with_intelligence(
    file_path: Path,
    doc_id: str,
    pages_data: Optional[List[Dict[str, Any]]] = None,
    enable_vector_extraction: bool = True,
) -> Dict[str, Any]:
    """
    Extract embedded raster images AND conservative vector figure regions with
    spatial caption association, quality filtering, content hashing, and visual
    type classification. Returns {figures, filtered_out, stats}.
    """
    if not file_path.exists():
        return {"figures": [], "filtered_out": [], "stats": {"extracted": 0, "filtered": 0, "vector": 0, "raster": 0}}

    doc_img_dir = IMAGES_DIR / doc_id
    doc_img_dir.mkdir(parents=True, exist_ok=True)

    page_meta_map: Dict[int, Dict[str, Any]] = {}
    if pages_data:
        for p in pages_data:
            page_meta_map[int(p.get("page_number", 1))] = p

    candidates: List[Dict[str, Any]] = []
    filtered_out: List[Dict[str, Any]] = []
    xref_page_counts: Counter = Counter()

    pdf_doc = pymupdf.open(str(file_path))
    try:
        # First pass: count image xref repetition across pages (repeated logo/watermark detection)
        total_pages = len(pdf_doc)
        for p_idx in range(total_pages):
            seen_on_page = set()
            for info in pdf_doc[p_idx].get_images(full=True):
                xref = info[0]
                if xref not in seen_on_page:
                    seen_on_page.add(xref)
                    xref_page_counts[xref] += 1

        for page_idx in range(total_pages):
            page = pdf_doc[page_idx]
            page_num = page_idx + 1
            pw = float(page.rect.width or 1.0)
            ph = float(page.rect.height or 1.0)
            p_meta = page_meta_map.get(page_num, {})
            page_text = p_meta.get("text_content") or page.get_text() or ""
            printed_label = p_meta.get("printed_page_label")
            chap = p_meta.get("chapter_title")
            sec = p_meta.get("section_title")

            caption_blocks = _extract_caption_blocks(page)
            page_items: List[Dict[str, Any]] = []
            raster_bboxes: List[List[float]] = []

            # A. Embedded raster images
            for info in page.get_images(full=True):
                xref = info[0]
                # Repeated logo/watermark heuristic: appears on >=3 pages and >=60% of doc
                if total_pages >= 3 and xref_page_counts[xref] >= max(3, int(total_pages * 0.6)):
                    filtered_out.append({"page_number": page_num, "xref": xref, "reason": "repeated_logo_or_watermark"})
                    continue
                try:
                    base = pdf_doc.extract_image(xref)
                    if not base or not base.get("image"):
                        continue
                    img_bytes = base["image"]
                    img_ext = (base.get("ext") or "png").lower()
                    w = int(base.get("width") or 0)
                    h = int(base.get("height") or 0)

                    if w < MIN_IMAGE_WIDTH or h < MIN_IMAGE_HEIGHT:
                        filtered_out.append({"page_number": page_num, "xref": xref, "reason": "tiny_decorative_image"})
                        continue

                    pil_img = Image.open(io.BytesIO(img_bytes))
                    if _is_blank_image(pil_img):
                        filtered_out.append({"page_number": page_num, "xref": xref, "reason": "blank_image"})
                        continue
                    if len(img_bytes) < MIN_FILE_SIZE_BYTES:
                        filtered_out.append({"page_number": page_num, "xref": xref, "reason": "small_file_size"})
                        continue
                    if pil_img.mode in ("CMYK", "P", "RGBA") and img_ext in ("jpg", "jpeg"):
                        pil_img = pil_img.convert("RGB")
                        buf = io.BytesIO()
                        pil_img.save(buf, format="JPEG", quality=92)
                        img_bytes = buf.getvalue()
                    w, h = pil_img.size

                    rects = page.get_image_rects(xref)
                    fbox = None
                    if rects:
                        r0 = rects[0]
                        fbox = [round(float(r0.x0), 2), round(float(r0.y0), 2), round(float(r0.x1), 2), round(float(r0.y1), 2)]
                        raster_bboxes.append(fbox)

                    page_items.append({
                        "image_bytes": img_bytes,
                        "format": img_ext,
                        "width": w,
                        "height": h,
                        "bbox": fbox,
                        "extraction_method": "embedded_raster",
                        "image_type": "embedded",
                    })
                except Exception:
                    filtered_out.append({"page_number": page_num, "xref": xref, "reason": "corrupted_or_unreadable"})

            # B. Conservative vector-drawn figures (caption-aware so stacks stay intact & separate)
            if enable_vector_extraction:
                vec_boxes = _cluster_vector_drawings(page, raster_bboxes, caption_blocks=caption_blocks)
                for vbox in vec_boxes:
                    try:
                        clip = pymupdf.Rect(vbox[0], vbox[1], vbox[2], vbox[3])
                        pix = page.get_pixmap(dpi=150, clip=clip, alpha=False)
                        img_bytes = pix.tobytes("png")
                        pil_img = Image.open(io.BytesIO(img_bytes))
                        if _is_blank_image(pil_img):
                            filtered_out.append({"page_number": page_num, "reason": "blank_vector_region"})
                            continue
                        page_items.append({
                            "image_bytes": img_bytes,
                            "format": "png",
                            "width": int(pix.width),
                            "height": int(pix.height),
                            "bbox": vbox,
                            "extraction_method": "vector_region",
                            "image_type": "page_diagram",
                        })
                    except Exception:
                        filtered_out.append({"page_number": page_num, "reason": "vector_render_failed"})

            # Associate captions spatially across all figures on this page
            cap_assocs = associate_captions_with_figures(
                [it["bbox"] for it in page_items],
                caption_blocks,
                page_height=ph,
            )

            for idx, (it, ca) in enumerate(zip(page_items, cap_assocs), start=1):
                chash = _sha256_bytes(it["image_bytes"])
                fig_id = f"{doc_id[:8]}_p{page_num}_f{idx}_{chash[:8]}"
                fname = f"page_{page_num}_fig_{idx}.{it['format']}"
                dest = doc_img_dir / fname
                dest.write_bytes(it["image_bytes"])

                try:
                    rel_path = dest.relative_to(STORAGE_DIR).as_posix()
                except ValueError:
                    rel_path = f"images/{doc_id}/{fname}"

                orig_cap = ca["original_caption"]
                surrounding = re.sub(r"\s+", " ", page_text).strip()[:350]
                vtype, cls_method = classify_visual_type(orig_cap, surrounding)

                candidates.append({
                    "id": fig_id,
                    "document_id": doc_id,
                    "page_number": page_num,
                    "image_index": idx,
                    "image_type": it["image_type"],
                    "file_path": rel_path,
                    "image_url": f"/storage/{rel_path}",
                    "width": it["width"],
                    "height": it["height"],
                    "format": it["format"],
                    "size_bytes": len(it["image_bytes"]),
                    "caption": orig_cap,
                    "figure_number": ca["figure_number"],
                    "original_caption": orig_cap,
                    "printed_page_label": printed_label,
                    "chapter_title": chap,
                    "section_title": sec,
                    "visual_type": vtype,
                    "classification_method": cls_method,
                    "extraction_method": it["extraction_method"],
                    "bounding_box_json": json.dumps(it["bbox"]) if it["bbox"] else None,
                    "caption_bbox_json": json.dumps(ca["caption_bbox"]) if ca["caption_bbox"] else None,
                    "page_dimensions_json": json.dumps({"width": round(pw, 2), "height": round(ph, 2)}),
                    "content_hash": chash,
                    "surrounding_text": surrounding,
                    "caption_association_method": ca["caption_association_method"],
                    "caption_confidence": ca["caption_confidence"],
                    "processing_version": VISUAL_PROCESSING_VERSION,
                    "indexing_status": "pending",
                })
    finally:
        pdf_doc.close()

    # Exact duplicate tracking (keeps occurrences if distinct captions/pages exist; marks dup flag)
    seen_hashes: Dict[str, str] = {}
    dup_count = 0
    for fig in candidates:
        h = fig["content_hash"]
        if h in seen_hashes:
            fig["duplicate_of"] = seen_hashes[h]
            dup_count += 1
        else:
            seen_hashes[h] = fig["id"]
            fig["duplicate_of"] = None

    raster_cnt = sum(1 for f in candidates if f["extraction_method"] == "embedded_raster")
    vec_cnt = sum(1 for f in candidates if f["extraction_method"] == "vector_region")
    return {
        "figures": candidates,
        "filtered_out": filtered_out,
        "stats": {
            "extracted": len(candidates),
            "raster": raster_cnt,
            "vector": vec_cnt,
            "filtered": len(filtered_out),
            "exact_duplicates": dup_count,
            "with_captions": sum(1 for f in candidates if f["original_caption"]),
        },
    }


def associate_figures_with_chunks(
    figures: List[Dict[str, Any]],
    chunks: List[Dict[str, Any]],
) -> Dict[str, List[str]]:
    """
    Associate figures with relevant textbook chunks from the SAME document via:
    1. Explicit figure number mentions across any page (supports cross-page references).
    2. Same physical page overlap (secondary signal).
    """
    links: Dict[str, List[str]] = {}
    for fig in figures:
        fid = str(fig.get("id") or "")
        doc_id = fig.get("document_id")
        fnum = (fig.get("figure_number") or "").strip().lower()
        fpage = int(fig.get("page_number") or 0)
        matched_ids: List[str] = []
        seen = set()

        for c in chunks:
            if doc_id and c.get("document_id") != doc_id:
                continue
            cid = str(c.get("chunk_id") or c.get("id") or "")
            if not cid or cid in seen:
                continue
            txt = str(c.get("text") or c.get("text_content") or "")
            src_pages = c.get("source_pages") or [int(c.get("page_number") or 0)]

            # Priority 1: Explicit Figure N mention anywhere in document
            explicit_match = False
            if fnum:
                for m in INLINE_FIG_MENTION_RE.finditer(txt):
                    if re.sub(r"\s+", "", m.group(1)).lower() == fnum:
                        explicit_match = True
                        break
            if explicit_match or (fpage and fpage in src_pages):
                seen.add(cid)
                matched_ids.append(cid)

        links[fid] = matched_ids
    return links
