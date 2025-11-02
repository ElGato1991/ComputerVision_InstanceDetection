import argparse
import os
import sys
import time

import cv2 as cv
import numpy as np
import msvcrt  # Windows-only non-blocking keyboard input

try:
	from ultralytics import YOLO
except Exception as e:  # pragma: no cover
	print("Failed to import ultralytics. Make sure 'ultralytics' and its dependencies (PyTorch) are installed.")
	print("pip install ultralytics  # then install PyTorch per https://pytorch.org/get-started/locally/")
	raise

try:
	import pyvirtualcam
except Exception as e:  # pragma: no cover
	print("Failed to import pyvirtualcam. Install with: pip install pyvirtualcam")
	raise


def find_model_path(default_name: str = "yolov8n-seg.pt") -> str:
	"""Prefer a local model file in the repo; otherwise fall back to model name for auto-download."""
	here = os.path.dirname(os.path.abspath(__file__))
	local = os.path.join(here, default_name)
	return local if os.path.exists(local) else default_name


def parse_args():
	p = argparse.ArgumentParser(description="YOLOv8 Instance Segmentation to Virtual Camera")
	p.add_argument("--device", type=int, default=1, help="OpenCV camera index (default: 0)")
	p.add_argument("--fps", type=int, default=0, help="Force FPS for virtual cam (0 = use capture FPS)")
	p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
	p.add_argument("--imgsz", type=int, default=640, help="Inference image size")
	p.add_argument("--model", type=str, default=find_model_path(), help="YOLO model path or name")
	# Flip options: none (default), horizontal (h), vertical (v), both (hv)
	p.add_argument("--flip", type=str, choices=["none", "h", "v", "hv"], default="none",
				   help="Flip input frame before inference: h=horizontal, v=vertical, hv=both")
	# Class filtering to keep only surfaces
	p.add_argument("--surfaces-only", action="store_true",
				   help="Detect only typical 'surface' classes (COCO): dining table, bed, couch, bench. Override with --surface-classes.")
	p.add_argument("--surface-classes", type=str, default="",
				   help="Comma-separated class names or IDs to keep (e.g., 'dining table,bed,60'). If provided, overrides --surfaces-only defaults.")
	p.add_argument("--print-fps", action="store_true", help="Print virtual camera FPS")
	return p.parse_args()


def main():
	args = parse_args()

	# Open camera
	cap = cv.VideoCapture(args.device)
	if not cap.isOpened():
		raise RuntimeError(f"Could not open camera index {args.device}. Try a different --device value.")

	w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
	h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
	fps_cap = cap.get(cv.CAP_PROP_FPS) or 30
	fps = int(args.fps or fps_cap or 30)

	print(f"Camera opened: {w}x{h} @ ~{fps} FPS (flip: {args.flip})")

	# Load model (prefers local yolov8n-seg.pt if present)
	model_path = args.model
	print(f"Loading model: {model_path}")
	model = YOLO(model_path)

	# Build class filtering list if requested
	allowed_class_ids = None
	try:
		id_to_name = getattr(model, 'names', None)
		if isinstance(id_to_name, list):
			id_to_name = {i: n for i, n in enumerate(id_to_name)}
		if id_to_name is None:
			id_to_name = {}

		def parse_class_spec(text: str):
			if not text:
				return []
			name_to_id = {str(v).lower(): int(k) for k, v in id_to_name.items()}
			ids = []
			for raw in (t.strip() for t in text.split(',') if t.strip()):
				if raw.isdigit():
					ids.append(int(raw))
				else:
					k = raw.lower()
					if k in name_to_id:
						ids.append(name_to_id[k])
					else:
						print(f"Warning: class '{raw}' not found in model names; ignoring.")
			# unique, stable order
			return sorted(set(ids))

		# If explicit classes provided, use them; otherwise if --surfaces-only, use sensible defaults
		if args.surface_classes:
			allowed_class_ids = parse_class_spec(args.surface_classes)
		elif args.surfaces_only:
			default_surface_names = [
				"dining table",  # COCO
				"couch",         # COCO
				"bed",           # COCO
				"bench",         # COCO
			]
			allowed_class_ids = parse_class_spec(",".join(default_surface_names))

		if allowed_class_ids is not None and len(allowed_class_ids) == 0:
			print("Note: no valid classes resolved for filtering; proceeding without class filter.")
			allowed_class_ids = None

		if allowed_class_ids is not None:
			printable = [f"{cid}:{id_to_name.get(cid, str(cid))}" for cid in allowed_class_ids]
			print("Class filter active -> keeping:", ", ".join(printable))
	except Exception as _e:
		# Non-fatal; just skip filtering if anything unexpected happens
		print("Class filtering setup failed; proceeding without filter.")
		allowed_class_ids = None

	# Overlay toggles (keyboard controls)
	show_masks = True
	show_boxes = True
	show_labels = True
	show_conf = True

	# Blackout mode: when ON, background is black and only detections are visible
	blackout_mode = False

	# Matrix-style digits overlay (draw small green digits on dark regions of the live camera stream)
	digits_overlay = False
	digits_font = cv.FONT_HERSHEY_SIMPLEX
	digits_scale = 0.45
	digits_thickness = 1
	digits_color = (0, 255, 0)  # green
	# Pre-compute a compact cell size around the digit '8' (widest typical glyph)
	_tsize, _tbase = cv.getTextSize('8', digits_font, digits_scale, digits_thickness)
	digit_w, digit_h = _tsize[0], _tsize[1]
	cell_w = max(8, digit_w + 4)
	cell_h = max(10, digit_h + 6)
	darkness_thresh = 30  # pixels with mean gray below this are considered "black spots"

	# Flip mode state and helpers
	flip_mode = args.flip  # one of: 'none', 'h', 'v', 'hv'
	_flip_cycle = ["none", "h", "v", "hv"]

	def _flip_code(mode: str):
		# OpenCV flipCode: 1=horizontal, 0=vertical, -1=both
		return {"h": 1, "v": 0, "hv": -1}.get(mode, None)

	print("Hotkeys: [m] masks, [b] boxes, [B] blackout-bg, [l] labels, [c] confidences, [f] flip, [r] digits-on-dark, [q] quit")

	# Some ultralytics versions don't accept keyword switches in Results.plot; detect once.
	plot_supports_switches = None

	def _render_blackout(res, frame_bgr: np.ndarray) -> np.ndarray:
		"""
		Return a BGR image where the background is black and only detected instances are visible.
		Uses segmentation masks if available; otherwise falls back to bounding boxes.
		"""
		h, w = frame_bgr.shape[:2]
		out = np.zeros_like(frame_bgr)
		try:
			masks = getattr(res, 'masks', None)
			if masks is not None and getattr(masks, 'data', None) is not None:
				md = masks.data  # torch.Tensor [N, Hm, Wm]
				mnp = md.detach().cpu().numpy()
				# Build union mask in frame size
				union = np.zeros((h, w), dtype=np.uint8)
				for m in mnp:
					m_bin = (m > 0.5).astype(np.uint8)  # to {0,1}
					if m_bin.shape[0] != h or m_bin.shape[1] != w:
						m_bin = cv.resize(m_bin, (w, h), interpolation=cv.INTER_NEAREST)
					union |= m_bin
				# Copy original pixels where any mask is present
				out[union.astype(bool)] = frame_bgr[union.astype(bool)]
			else:
				# No masks: use boxes to copy rectangular regions
				boxes = getattr(res, 'boxes', None)
				if boxes is not None and getattr(boxes, 'xyxy', None) is not None:
					xyxy = boxes.xyxy.detach().cpu().numpy().astype(int)
					for (x1, y1, x2, y2) in xyxy:
						x1 = max(0, min(w - 1, x1)); x2 = max(0, min(w, x2))
						y1 = max(0, min(h - 1, y1)); y2 = max(0, min(h, y2))
						if x2 > x1 and y2 > y1:
							out[y1:y2, x1:x2] = frame_bgr[y1:y2, x1:x2]
			# Optionally overlay boxes/labels on top of the kept regions
			if show_boxes and getattr(res, 'boxes', None) is not None and getattr(res.boxes, 'xyxy', None) is not None:
				xyxy = res.boxes.xyxy.detach().cpu().numpy().astype(int)
				clss = res.boxes.cls.detach().cpu().numpy() if getattr(res.boxes, 'cls', None) is not None else None
				confs = res.boxes.conf.detach().cpu().numpy() if getattr(res.boxes, 'conf', None) is not None else None
				for i, (x1, y1, x2, y2) in enumerate(xyxy):
					cv.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
					if show_labels:
						label = None
						if clss is not None:
							cid = int(clss[i])
							name = id_to_name.get(cid, str(cid)) if id_to_name is not None else str(cid)
							label = name
						if show_conf and confs is not None:
							cval = float(confs[i])
							label = f"{label if label else ''} {cval:.2f}".strip()
						if label:
							cv.putText(out, label, (x1, max(0, y1 - 5)), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv.LINE_AA)
		except Exception:
			# Fallback: if anything goes wrong, just return a black image with default plotted boxes (masked by nothing)
			pass
		return out

	with pyvirtualcam.Camera(width=w, height=h, fps=fps, print_fps=args.print_fps) as cam:
		try:
			while True:
				ok, frame = cap.read()
				if not ok:
					print("Frame grab failed; exiting loop.")
					break

				# Optional flip BEFORE inference so overlays match the view
				fc = _flip_code(flip_mode)
				if fc is not None:
					frame = cv.flip(frame, fc)

				# Inference (BGR input is fine; Ultralytics handles it)
				# Use __call__ with kwargs to avoid verbose logging and set conf/imgsz.
				# Apply class filter if specified
				if allowed_class_ids is not None:
					results = model(frame, conf=args.conf, imgsz=args.imgsz, classes=allowed_class_ids, verbose=False)
				else:
					results = model(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)
				res = results[0]

				# Annotate frame
				if plot_supports_switches is None:
					# Probe whether switches are supported in this environment
					try:
						_ = res.plot(
							boxes=show_boxes,
							masks=show_masks,
							labels=show_labels,
							conf=show_conf,
						)
						plot_supports_switches = True
					except TypeError:
						plot_supports_switches = False

				if plot_supports_switches:
					annotated_bgr = res.plot(
						boxes=show_boxes,
						masks=show_masks,
						labels=show_labels,
						conf=show_conf,
					)
				else:
					# Fallback: default plotting (all overlays on)
					annotated_bgr = res.plot()

				# Choose final frame depending on blackout mode
				if blackout_mode:
					final_bgr = _render_blackout(res, frame)
				else:
					final_bgr = annotated_bgr

				# Optional: draw small green digits on dark regions of the live camera stream
				if digits_overlay:
					gray = cv.cvtColor(final_bgr, cv.COLOR_BGR2GRAY)
					# Iterate over a coarse grid to keep it lightweight
					for yy in range(0, h, cell_h + 2):
						for xx in range(0, w, cell_w + 2):
							roi = gray[yy:yy + cell_h, xx:xx + cell_w]
							if roi.size == 0:
								continue
							# If the region is dark, paint a small green digit
							if roi.mean() < darkness_thresh:
								ch = str(np.random.randint(0, 10))
								# Baseline-align inside the cell
								org = (xx, yy + digit_h)
								cv.putText(final_bgr, ch, org, digits_font, digits_scale, digits_color, digits_thickness, cv.LINE_AA)

				# Convert BGR (OpenCV) to RGB for virtual camera
				annotated_rgb = cv.cvtColor(final_bgr, cv.COLOR_BGR2RGB)

				cam.send(annotated_rgb)
				cam.sleep_until_next_frame()

				# Non-blocking keyboard input (Windows)
				if msvcrt.kbhit():
					ch = msvcrt.getch()
					if ch in (b'q', b'Q'):
						print("Quitting…")
						break
					elif ch in (b'm', b'M'):
						show_masks = not show_masks
						print(f"Masks: {'ON' if show_masks else 'OFF'}")
					elif ch == b'b':
						show_boxes = not show_boxes
						print(f"Boxes: {'ON' if show_boxes else 'OFF'}")
					elif ch == b'B':
						blackout_mode = not blackout_mode
						print(f"Blackout background: {'ON' if blackout_mode else 'OFF'}")
					elif ch in (b'l', b'L'):
						show_labels = not show_labels
						print(f"Labels: {'ON' if show_labels else 'OFF'}")
					elif ch in (b'c', b'C'):
						show_conf = not show_conf
						print(f"Confidence: {'ON' if show_conf else 'OFF'}")
					elif ch in (b'f', b'F'):
						# Cycle flip mode
						idx = (_flip_cycle.index(flip_mode) + 1) % len(_flip_cycle)
						flip_mode = _flip_cycle[idx]
						print(f"Flip mode: {flip_mode}")
					elif ch in (b'r', b'R'):
						digits_overlay = not digits_overlay
						print(f"Digits on dark regions: {'ON' if digits_overlay else 'OFF'}")
		finally:
			cap.release()


if __name__ == "__main__":
	try:
		main()
	except KeyboardInterrupt:
		pass
