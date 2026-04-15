import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


# ----------------------------
# Helpers
# ----------------------------
def class_color(class_id: int) -> tuple[int, int, int]:
    """Deterministic per-class color (BGR)."""
    rng = np.random.default_rng(seed=class_id + 12345)
    b, g, r = rng.integers(50, 256, size=3).tolist()
    return int(b), int(g), int(r)


def draw_boxes(frame: np.ndarray, result, conf_thres: float, allowed_cls: set[int] | None = None) -> np.ndarray:
    """Draw boxes + labels. Optionally filter by allowed class ids."""
    boxes = result.boxes
    names = result.names

    if boxes is None or len(boxes) == 0:
        return frame

    for b in boxes:
        conf = float(b.conf[0])
        if conf < conf_thres:
            continue

        cls = int(b.cls[0])
        if allowed_cls is not None and cls not in allowed_cls:
            continue

        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        color = class_color(cls)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"{names[cls]} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

        y_text = y1 - 8
        if y_text - th - 6 < 0:
            y_text = y1 + th + 8

        cv2.rectangle(frame, (x1, y_text - th - 6), (x1 + tw + 8, y_text + 2), color, -1)
        cv2.putText(
            frame,
            label,
            (x1 + 4, y_text - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return frame


def add_panel_titles(frame: np.ndarray, left_title="Detections", right_title="Heatmap") -> np.ndarray:
    h, w = frame.shape[:2]
    mid = w // 2
    cv2.putText(frame, left_title, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, right_title, (mid + 15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def stack_side_by_side(left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
    """Ensure both are same height, then stack horizontally."""
    lh, lw = left_bgr.shape[:2]
    rh, rw = right_bgr.shape[:2]
    if rh != lh:
        scale = lh / float(rh)
        new_w = max(1, int(rw * scale))
        right_bgr = cv2.resize(right_bgr, (new_w, lh), interpolation=cv2.INTER_LINEAR)
    return np.hstack([left_bgr, right_bgr])


def is_webcam_source(source: str) -> bool:
    return source.isdigit()


# ----------------------------
# Heatmap core
# ----------------------------
def update_heatmap_bbox(heat: np.ndarray, boxes_xyxy: list[tuple[int, int, int, int]], decay: float, gain: float) -> np.ndarray:
    """
    Update heatmap by filling bbox regions (shape heat).
    heat: float32 (H,W)
    decay: 0..1 (applied each frame)
    gain: how much heat to add each frame per bbox region
    """
    if decay > 0.0:
        heat *= (1.0 - decay)

    h, w = heat.shape[:2]

    for (x1, y1, x2, y2) in boxes_xyxy:
        x1 = max(0, min(w - 1, int(x1)))
        x2 = max(0, min(w - 1, int(x2)))
        y1 = max(0, min(h - 1, int(y1)))
        y2 = max(0, min(h - 1, int(y2)))
        if x2 <= x1 or y2 <= y1:
            continue
        # filled bbox adds heat (shape)
        cv2.rectangle(heat, (x1, y1), (x2, y2), float(gain), thickness=-1)

    return heat


def heat_to_colormap_u8(heat: np.ndarray, blur: int, fixed_max: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert heat (float32) -> (colored BGR, heat_smoothed float32) using fixed scaling.
    Returns both colored and the (optionally blurred) heat used for masking.
    """
    hm = heat.copy()

    if blur and blur > 1:
        k = blur if blur % 2 == 1 else blur + 1
        hm = cv2.GaussianBlur(hm, (k, k), 0)

    maxv = float(fixed_max) if fixed_max and fixed_max > 0 else float(hm.max() + 1e-6)
    hm_clip = np.clip(hm, 0.0, maxv)
    hm_u8 = (hm_clip / maxv * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    return colored, hm


def overlay_masked(base: np.ndarray, overlay: np.ndarray, mask: np.ndarray, alpha: float) -> np.ndarray:
    """
    Alpha blend overlay onto base ONLY where mask is True.
    base, overlay: BGR uint8
    mask: bool HxW
    alpha: 0..1
    """
    if not np.any(mask):
        return base
    out = base
    out[mask] = (out[mask].astype(np.float32) * (1.0 - alpha) + overlay[mask].astype(np.float32) * alpha).astype(np.uint8)
    return out


# ----------------------------
# Main demo
# ----------------------------
def run_demo(
    model_path: str,
    source: str,
    conf: float,
    show: bool,
    save: bool,
    out_dir: str,
    heatmap: bool,
    classes: str,
    heat_decay: float,
    heat_blur: int,
    heat_fixed_max: float,
    heat_gain: float,
    heat_thresh: float,
    heat_alpha: float,
    imgsz: int,
):
    model = YOLO(model_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # image branch (simple, no side-by-side heatmap)
    lower = source.lower()
    is_image = any(lower.endswith(ext) for ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"])
    if is_image and os.path.exists(source):
        img = cv2.imread(source, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {source}")
        if len(img.shape) == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        predict_kwargs = dict(conf=conf, verbose=False)
        if imgsz and imgsz > 0:
            predict_kwargs["imgsz"] = imgsz
        result = model.predict(img, **predict_kwargs)[0]

        out = draw_boxes(img.copy(), result, conf_thres=conf)
        if save:
            out_img = str(out_path / f"{Path(source).stem}_out.jpg")
            cv2.imwrite(out_img, out)
            print(f"[saved] {out_img}")
        if show:
            cv2.imshow("YOLO Demo (press any key)", out)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    # video/webcam branch
    if not is_webcam_source(source) and "://" not in source and not os.path.exists(source):
        raise FileNotFoundError(f"Input source not found: {source}")

    # parse classes
    target_names = [c.strip() for c in classes.split(",") if c.strip()]
    target_ids: set[int] | None = None

    # per-class heatmaps
    heatmaps: dict[int, np.ndarray] = {}

    out_video = str(out_path / ("heatmap_side_by_side.mp4" if heatmap else "video_output.mp4"))
    writer = None

    predict_kwargs = dict(conf=conf, stream=True, verbose=False)
    if imgsz and imgsz > 0:
        predict_kwargs["imgsz"] = imgsz

    for result in model.predict(source, **predict_kwargs):
        frame = result.orig_img.copy()
        h, w = frame.shape[:2]

        # Build class name->id mapping once
        if heatmap and target_ids is None:
            name_to_id = {v: k for k, v in result.names.items()}
            target_ids = {name_to_id[n] for n in target_names if n in name_to_id}
            if not target_ids:
                print(f"[warn] No matching classes found for: {target_names}")
                print(f"[warn] Example classes: {list(result.names.values())[:20]} ...")

        # LEFT: detections on original frame
        left = draw_boxes(frame.copy(), result, conf_thres=conf)

        if heatmap and target_ids:
            # collect bboxes per class
            boxes_by_cls: dict[int, list[tuple[int, int, int, int]]] = {cid: [] for cid in target_ids}
            for b in result.boxes:
                cls = int(b.cls[0])
                if cls in target_ids:
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    boxes_by_cls[cls].append((x1, y1, x2, y2))

            # update each class heatmap independently
            for cls_id, xyxy_list in boxes_by_cls.items():
                if cls_id not in heatmaps:
                    heatmaps[cls_id] = np.zeros((h, w), dtype=np.float32)
                heatmaps[cls_id] = update_heatmap_bbox(
                    heatmaps[cls_id],
                    xyxy_list,
                    decay=heat_decay,
                    gain=heat_gain,
                )

            # RIGHT: start from black (no blue canvas)
            right = np.zeros_like(frame)

            # render order: big stuff first, small stuff last (so phones appear on top)
            # heuristic: sort by average bbox area in this frame (smaller last)
            cls_order = list(target_ids)

            def avg_area(cid: int) -> float:
                lst = boxes_by_cls.get(cid, [])
                if not lst:
                    return 0.0
                areas = [(max(0, x2 - x1) * max(0, y2 - y1)) for (x1, y1, x2, y2) in lst]
                return float(np.mean(areas)) if areas else 0.0

            cls_order.sort(key=avg_area, reverse=True)  # large first

            # Composite masked heat per class
            for cls_id in cls_order:
                hm = heatmaps.get(cls_id)
                if hm is None:
                    continue

                colored, hm_used = heat_to_colormap_u8(hm, blur=heat_blur, fixed_max=heat_fixed_max)

                # mask: show heat ONLY where object activity exists
                mask = hm_used >= float(heat_thresh)
                right = overlay_masked(right, colored, mask, alpha=float(heat_alpha))

            # Overlay boxes+labels on heat panel too (only target classes)
            right = draw_boxes(right, result, conf_thres=conf, allowed_cls=target_ids)

            combined = stack_side_by_side(left, right)
            combined = add_panel_titles(combined, "Detections", "Heatmap (masked shapes + labels)")
            display_frame = combined
        else:
            display_frame = left

        # write output
        if save:
            if writer is None:
                hh, ww = display_frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(out_video, fourcc, 30.0, (ww, hh))
            writer.write(display_frame)

        if show:
            cv2.imshow("YOLO Demo (press q to quit)", display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if writer is not None:
        writer.release()
        print(f"[saved] {out_video}")

    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo26n.pt", help="YOLO weights (e.g., yolo26s.pt)")
    parser.add_argument("--source", default="0", help="0 for webcam, or image/video path, or URL")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--show", action="store_true", help="Show a window with results")
    parser.add_argument("--save", action="store_true", help="Save outputs to out_dir")
    parser.add_argument("--out_dir", default="demo_outputs", help="Output directory")

    # Heatmap behavior
    parser.add_argument("--heatmap", action="store_true", help="Enable RIGHT-panel masked heatmap")
    parser.add_argument("--classes", default="person", help='Comma-separated classes (e.g., "person,cell phone")')

    # Visual tuning
    parser.add_argument("--heat_gain", type=float, default=25.0, help="Heat added per frame per bbox (higher = faster)")
    parser.add_argument("--heat_fixed_max", type=float, default=80.0, help="Color scale max per class (lower = hotter faster)")
    parser.add_argument("--heat_thresh", type=float, default=2.0, help="Only show heat where value >= threshold (hides background)")
    parser.add_argument("--heat_alpha", type=float, default=0.9, help="Opacity of heat overlay on right panel (0..1)")
    parser.add_argument("--heat_decay", type=float, default=0.01, help="Decay per frame (0=no fade, 0.01 mild fade)")
    parser.add_argument("--heat_blur", type=int, default=11, help="Gaussian blur kernel (odd). 0=off (crisp boxes)")

    parser.add_argument("--imgsz", type=int, default=960, help="Inference image size (e.g., 640/960/1280). 0=default")

    args = parser.parse_args()

    run_demo(
        model_path=args.model,
        source=args.source,
        conf=args.conf,
        show=args.show,
        save=args.save,
        out_dir=args.out_dir,
        heatmap=args.heatmap,
        classes=args.classes,
        heat_decay=args.heat_decay,
        heat_blur=args.heat_blur,
        heat_fixed_max=args.heat_fixed_max,
        heat_gain=args.heat_gain,
        heat_thresh=args.heat_thresh,
        heat_alpha=args.heat_alpha,
        imgsz=args.imgsz,
    )


if __name__ == "__main__":
    main()
