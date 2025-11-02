import cv2
import numpy as np


def draw_digits_on_black_surfaces(
    frame: np.ndarray,
    threshold: int = 50,
    grid_step: int = 22,
    digit_scale: float = 0.5,
    digit_thickness: int = 1,
    min_component_area: int = 2500,
) -> np.ndarray:
    """
    Overlays small green digits on regions detected as black/dark surfaces.

    Args:
        frame: BGR image from camera.
        threshold: 0-255 grayscale threshold; lower -> darker regions only.
        grid_step: pixel spacing between digit placements.
        digit_scale: OpenCV font scale for digits.
        digit_thickness: Stroke thickness for digits.
        min_component_area: Filter tiny dark speckles by connected components.

    Returns:
        The frame with digits overlayed.
    """
    h, w = frame.shape[:2]

    # Smooth a bit to reduce speckle/noise before thresholding
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

    # Create mask for dark regions (black surfaces)
    # Pixels darker than threshold are set to 255 in mask
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)

    # Morphological operations to clean up the mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Remove very small connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned_mask = np.zeros_like(mask)
    for i in range(1, num_labels):  # 0 is background
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_component_area:
            cleaned_mask[labels == i] = 255

    # Overlay digits on the cleaned mask grid-wise
    font = cv2.FONT_HERSHEY_SIMPLEX
    digits = "0123456789"
    digit_idx = 0

    # Slight offset so digits are centered in grid cells
    x0 = grid_step // 2
    y0 = grid_step // 2

    for y in range(y0, h, grid_step):
        for x in range(x0, w, grid_step):
            if cleaned_mask[y, x] == 255:
                d = digits[digit_idx % len(digits)]
                digit_idx += 1
                # PutText uses baseline as the Y coordinate; adjust slightly upward
                cv2.putText(
                    frame,
                    d,
                    (x - 4, max(0, y + 4)),
                    font,
                    digit_scale,
                    (0, 255, 0),
                    digit_thickness,
                    cv2.LINE_AA,
                )

    return frame


def main():
    cam_index = 0  # change if you have multiple cameras
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Error: Could not open camera. Try a different cam_index.")
        return

    # Tunable parameters (press keys to adjust)
    threshold = 50
    grid_step = 22
    scale = 0.5
    thickness = 1

    print("Controls: q to quit | +/- threshold | [/] grid step | ,/. scale | ;/' thickness")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Warning: Failed to read frame from camera.")
            break

        output = frame.copy()
        output = draw_digits_on_black_surfaces(
            output,
            threshold=threshold,
            grid_step=grid_step,
            digit_scale=scale,
            digit_thickness=thickness,
        )

        cv2.putText(output, f"thr={threshold} step={grid_step} scale={scale:.2f} thick={thickness}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Camera - Green Digits on Black Surfaces", output)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key in (ord('+'), ord('=')):
            threshold = min(255, threshold + 2)
        elif key == ord('-'):
            threshold = max(0, threshold - 2)
        elif key == ord(']'):
            grid_step = min(80, grid_step + 1)
        elif key == ord('['):
            grid_step = max(6, grid_step - 1)
        elif key == ord('.'):
            scale = min(2.0, scale + 0.05)
        elif key == ord(','):
            scale = max(0.3, scale - 0.05)
        elif key == ord("'"):
            thickness = min(4, thickness + 1)
        elif key == ord(';'):
            thickness = max(1, thickness - 1)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
