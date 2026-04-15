import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def class_color(class_id: int) -> tuple[int, int, int]:
    """Deterministic color per class id (BGR)."""
    rng = np.random.default_rng(seed=class_id + 12345)
    b, g, r = rng.integers(50, 256, size=3).tolist()
    return int(b), int(g), int(r)


def draw_boxes(frame, result, conf_thres: float = 0.25, allowed_cls: set[int] | None = None) -> np.ndarray:
    """Draw YOLO detections (colored boxes + label text)."""
    names = result.names
    boxes = result.boxes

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


def update_heatmap(
    heat: np.ndarray,
    boxes_xyxy,
    mode: str = "bbox",
    radius: int = 25,
    decay: float = 0.0,
    strength: float = 1.0,
) -> np.ndarray:
    """
    mode="bbox": adds heat over entire bounding box region
    mode="center": adds heat as circle at bbox center
    """
    if decay > 0:
        heat *= (1.0 - decay)

    h, w = heat.shape[:2]

    for x1, y1, x2, y2 in boxes_xyxy:
        x1 = max(0, min(w - 1, int(x1)))
        x2 = max(0, min(w - 1, int(x2)))
        y1 = max(0, min(h - 1, int(y1)))
        y2 = max(0, min(h - 1, int(y2)))
        if x2 <= x1 or y2 <= y1:
            continue

        if mode == "center":
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            cv2.circle(heat, (cx, cy), radius, float(strength), thickness=-1)
        else:
            cv2.rectangle(heat, (x1, y1), (x2, y2), float(strength), thickness=-1)

    return heat


def heatmap_to_color(heat: np.ndarray, blur: int = 0, fixed_max: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert heat -> colored heatmap.
    Returns: (colored_bgr, heat_used_for_masking)
    """
    hmap = heat.copy()

    if blur and blur > 1:
        k = blur if blur % 2 == 1 else blur + 1
        hmap = cv2.GaussianBlur(hmap, (k, k), 0)

    if fixed_max is not None and fixed_max > 0:
        hmap_clip = np.clip(hmap, 0, fixed_max)
        h_norm = (hmap_clip / fixed_max * 255.0).astype(np.uint8)
    else:
        h_norm = cv2.normalize(hmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # TURBO shows red/orange more clearly than JET
    colored = cv2.applyColorMap(h_norm, cv2.COLORMAP_TURBO)
    return colored, hmap


def overlay_masked(base: np.ndarray, overlay: np.ndarray, mask: np.ndarray, alpha: float) -> np.ndarray:
    """Blend overlay onto base only where mask is True."""
    if not np.any(mask):
        return base
    out = base
    out[mask] = (out[mask].astype(np.float32) * (1.0 - alpha) + overlay[mask].astype(np.float32) * alpha).astype(
        np.uint8
    )
    return out


def is_webcam_source(source: str) -> bool:
    return source.isdigit()


def run_demo(
    model_path: str,
    source: str,
    conf: float,
    show: bool,
    save: bool,
    out_dir: str,
    heatmap: bool = False,
    classes: str = "person",
    heat_mode: str = "bbox",
    heat_radius: int = 25,
    heat_decay: float = 0.01,
    heat_blur: int = 9,
    heat_fixed_max: float = 60.0,
    heat_gain: float = 35.0,
    heat_thresh: float = 1.0,
    heat_alpha: float = 0.90,
    imgsz: int = 960,
):
    model = YOLO(model_path)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # -------------------------
    # IMAGE BRANCH (unchanged)
    # -------------------------
    lower = source.lower()
    is_image = any(lower.endswith(ext) for ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"])

    if is_image and os.path.exists(source):
        frame = cv2.imread(source, cv2.IMREAD_UNCHANGED)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {source}")
        if len(frame.shape) == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        predict_kwargs = dict(conf=conf, verbose=False)
        if imgsz and imgsz > 0:
            predict_kwargs["imgsz"] = imgsz

        result = model.predict(frame, **predict_kwargs)[0]
        out = draw_boxes(frame.copy(), result, conf_thres=conf)

        if save:
            out_img = str(out_path / f"{Path(source).stem}_out.jpg")
            cv2.imwrite(out_img, out)
            print(f"[saved] {out_img}")

        if show:
            cv2.imshow("YOLO Image Demo", out)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    # -------------------------
    # VIDEO FILE BRANCH (keep old behavior)
    # -------------------------
    if not is_webcam_source(source):
        if "://" not in source and not os.path.exists(source):
            raise FileNotFoundError(f"Input source not found: {source}")

        # Keep your previous video behavior (stream predict)
        target_ids = None
        target_names = [c.strip() for c in classes.split(",") if c.strip()]
        heat = None

        predict_kwargs = dict(conf=conf, stream=True, verbose=False)
        if imgsz and imgsz > 0:
            predict_kwargs["imgsz"] = imgsz

        window_name = "Video Demo (press q to quit)"
        if show:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        for result in model.predict(source, **predict_kwargs):
            frame = result.orig_img.copy()

            if heatmap and heat is None:
                h, w = frame.shape[:2]
                heat = np.zeros((h, w), dtype=np.float32)

            if heatmap and target_ids is None:
                name_to_id = {v: k for k, v in result.names.items()}
                target_ids = {name_to_id[n] for n in target_names if n in name_to_id}

            if heatmap and heat is not None and target_ids:
                xyxy_list = []
                for b in result.boxes:
                    cls = int(b.cls[0])
                    if cls in target_ids and float(b.conf[0]) >= conf:
                        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                        xyxy_list.append((x1, y1, x2, y2))

                heat = update_heatmap(heat, xyxy_list, mode=heat_mode, radius=heat_radius, decay=heat_decay, strength=heat_gain)

                heat_color, heat_used = heatmap_to_color(heat, blur=heat_blur, fixed_max=heat_fixed_max)
                mask = heat_used >= float(heat_thresh)

                heat_view = np.zeros_like(frame)
                heat_view = overlay_masked(heat_view, heat_color, mask, alpha=float(heat_alpha))
                heat_view = draw_boxes(heat_view, result, conf_thres=conf)

                display_frame = heat_view
            else:
                display_frame = draw_boxes(frame.copy(), result, conf_thres=conf)

            if show:
                cv2.imshow(window_name, display_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        cv2.destroyAllWindows()
        return

    # -------------------------
    # WEBCAM BRANCH (PROF REQUEST: manual loop + single-image predict + SPACE toggle)
    # -------------------------
    cam_index = int(source)

    camera = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)  # CAP_DSHOW recommended on Windows
    if not camera.isOpened():
        print("ERROR: Cannot open the camera!")
        raise SystemExit(1)

    windowName = "Webcam (SPACE: toggle YOLO/Heatmap, Q/ESC: quit)"
    cv2.namedWindow(windowName, cv2.WINDOW_NORMAL)

    # Toggle: 0 = YOLO prediction, 1 = Heatmap view
    mode = 0

    target_names = [c.strip() for c in classes.split(",") if c.strip()]
    target_ids = None

    heat = None  # float32 heat buffer

    while True:
        ok, image = camera.read()
        if not ok:
            print("WARN: camera.read() failed")
            break

        if heat is None:
            h, w = image.shape[:2]
            heat = np.zeros((h, w), dtype=np.float32)

        # SINGLE IMAGE predict per frame (prof request)
        predict_kwargs = dict(conf=conf, verbose=False)
        if imgsz and imgsz > 0:
            predict_kwargs["imgsz"] = imgsz
        result = model.predict(image, **predict_kwargs)[0]

        # Resolve target class ids once
        if target_ids is None:
            name_to_id = {v: k for k, v in result.names.items()}
            target_ids = {name_to_id[n] for n in target_names if n in name_to_id}
            if not target_ids:
                print(f"[warn] No matching classes found for: {target_names}")
                print(f"[warn] Example classes: {list(result.names.values())[:15]} ...")

        # Build list of bboxes (only for target classes) for heat update
        xyxy_list = []
        if heatmap and target_ids:
            for b in result.boxes:
                cls = int(b.cls[0])
                if cls in target_ids and float(b.conf[0]) >= conf:
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    xyxy_list.append((x1, y1, x2, y2))

            heat = update_heatmap(
                heat,
                xyxy_list,
                mode=heat_mode,
                radius=heat_radius,
                decay=heat_decay,
                strength=heat_gain,
            )

        # Decide which view to show based on mode
        if mode == 0:
            # YOLO prediction view
            display = draw_boxes(image.copy(), result, conf_thres=conf)
        else:
            # Heatmap view (masked on black background)
            heat_color, heat_used = heatmap_to_color(heat, blur=heat_blur, fixed_max=heat_fixed_max)
            mask = heat_used >= float(heat_thresh)

            display = np.zeros_like(image)
            display = overlay_masked(display, heat_color, mask, alpha=float(heat_alpha))
            # optionally keep boxes/labels on heatmap:
            display = draw_boxes(display, result, conf_thres=conf)

        cv2.imshow(windowName, display)

        key = cv2.waitKey(30) & 0xFF

        if key in (ord("q"), 27):  # q or ESC
            break
        if key == 32:  # SPACE
            mode = 1 - mode

        # optional: save frames as images (no video encoding issues)
        if save:
            # Save the currently displayed frame to disk (frame-by-frame snapshots)
            out_file = out_path / f"webcam_{'yolo' if mode == 0 else 'heat'}_{cv2.getTickCount()}.jpg"
            cv2.imwrite(str(out_file), display)

    camera.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo26s.pt", help="Path to YOLO weights")
    parser.add_argument("--source", default="0", help="0 for webcam, or image/video path, or URL")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--show", action="store_true", help="Show a window with results")
    parser.add_argument("--save", action="store_true", help="Save outputs (webcam saves frames as JPGs)")
    parser.add_argument("--out_dir", default="demo_outputs", help="Output directory")

    # Heatmap options
    parser.add_argument("--heatmap", action="store_true", help="Enable heatmap mode (toggle with SPACE on webcam)")
    parser.add_argument("--classes", default="person,cell phone", help='Comma-separated classes, e.g. "person,cell phone"')
    parser.add_argument("--heat_mode", default="bbox", choices=["bbox", "center"], help="bbox=shape heatmap, center=dot heatmap")
    parser.add_argument("--heat_radius", type=int, default=25, help="Dot radius (center mode)")
    parser.add_argument("--heat_decay", type=float, default=0.02, help="Heat decay per frame")
    parser.add_argument("--heat_blur", type=int, default=9, help="Gaussian blur kernel (odd), 0=off")
    parser.add_argument("--heat_fixed_max", type=float, default=60.0, help="Scale max: lower => red sooner")
    parser.add_argument("--heat_gain", type=float, default=55.0, help="Heat added per frame per bbox")
    parser.add_argument("--heat_thresh", type=float, default=1.0, help="Show heat only where heat >= threshold")
    parser.add_argument("--heat_alpha", type=float, default=0.9, help="Heat overlay opacity")

    parser.add_argument("--imgsz", type=int, default=960, help="Inference image size")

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
        heat_mode=args.heat_mode,
        heat_radius=args.heat_radius,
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
