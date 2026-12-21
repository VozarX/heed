"""First check of the Intel RealSense D435i: is it found, does it stream colour + depth over USB 3, what are its intrinsics.

Run it on Windows first (simplest: the camera is plugged into Windows; WSL needs usbipd to see USB devices):
    pip install pyrealsense2 numpy pillow
    python scripts/realsense_check.py --out camera_check --seconds 5

Writes to --out: color.png, depth.png (colour-mapped, near = bright), depth_m.npy (metres, aligned to the colour image),
intrinsics.json (fx, fy, cx, cy, depth scale) and prints the frame rate it achieved. No project code is needed.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="camera_check")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--only", choices=["color", "depth"], help="stream one sensor alone (to find which one fails)")
    ap.add_argument("--list", action="store_true", help="print the stream modes the camera offers on this connection and stop")
    a = ap.parse_args()
    import pyrealsense2 as rs
    from PIL import Image

    ctx = rs.context()
    devs = list(ctx.query_devices())
    if not devs:
        raise SystemExit("no RealSense camera found: check the cable (USB 3, blue port) and that no other program holds the camera")
    for d in devs:
        info = {k: d.get_info(getattr(rs.camera_info, k)) for k in ("name", "serial_number", "firmware_version", "usb_type_descriptor")
                if d.supports(getattr(rs.camera_info, k))}
        print("found:", info)
        if info.get("usb_type_descriptor", "3").startswith("2"):
            print("WARNING: connected as USB 2; depth at 640x480 30 fps needs USB 3 (use a blue port or a USB 3 cable)")
            if a.fps > 15:
                a.fps = 15
                print("USB 2: falling back to 15 fps (6 fps if that fails too)")

    if a.list:
        for sensor in devs[0].query_sensors():
            modes = sorted({(p.stream_name(), p.format().name, p.as_video_stream_profile().width(), p.as_video_stream_profile().height(), p.fps())
                            for p in sensor.get_stream_profiles() if p.is_video_stream_profile()})
            print(sensor.get_info(rs.camera_info.name), ":")
            for m in modes:
                if m[1] in ("rgb8", "z16"):
                    print("   ", m)
        return
    pipe, prof = rs.pipeline(), None
    for fps in dict.fromkeys([a.fps, 15, 6]):
        cfg = rs.config()
        if a.only != "depth":
            cfg.enable_stream(rs.stream.color, a.width, a.height, rs.format.rgb8, fps)
        if a.only != "color":
            cfg.enable_stream(rs.stream.depth, a.width, a.height, rs.format.z16, fps)
        try:
            prof = pipe.start(cfg)
            pipe.wait_for_frames(10000)
            print(f"streaming {a.width}x{a.height} at {fps} fps")
            break
        except RuntimeError as err:
            print(f"{fps} fps did not work ({err})")
            try:
                pipe.stop()
            except RuntimeError:
                pass
            prof = None
    if prof is None:
        raise SystemExit("no frames at any rate: try another port or cable, or open the Intel RealSense Viewer to check the camera")
    try:
        scale = prof.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color) if a.only is None else (lambda f: f)
        for _ in range(30):                       # let auto-exposure settle
            pipe.wait_for_frames(10000)
        n, t0, last = 0, time.time(), None
        while time.time() - t0 < a.seconds:
            fr = pipe.wait_for_frames(10000)
            last = align.process(fr) if a.only is None else fr
            n += 1
        fps = n / (time.time() - t0)
        cf, df = last.get_color_frame(), last.get_depth_frame()
        color = np.asanyarray(cf.get_data()).copy() if cf else np.zeros((a.height, a.width, 3), np.uint8)
        depth = np.asanyarray(df.get_data()).astype(np.float32) * scale if df else np.zeros((a.height, a.width), np.float32)
        intr = (cf or df).profile.as_video_stream_profile().intrinsics
    finally:
        pipe.stop()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(color).save(out / "color.png")
    np.save(out / "depth_m.npy", depth)
    valid = depth > 0
    vis = np.zeros(depth.shape, np.uint8)
    if valid.any():
        lo, hi = np.percentile(depth[valid], [2, 98])
        vis[valid] = (255 * (1 - np.clip((depth[valid] - lo) / max(hi - lo, 1e-6), 0, 1))).astype(np.uint8)
    Image.fromarray(vis).save(out / "depth.png")
    meta = dict(width=intr.width, height=intr.height, fx=intr.fx, fy=intr.fy, cx=intr.ppx, cy=intr.ppy,
                distortion=list(intr.coeffs), model=str(intr.model), depth_scale=scale, fps_measured=round(fps, 1))
    (out / "intrinsics.json").write_text(json.dumps(meta, indent=2))
    print(f"streamed {n} aligned frames in {a.seconds:.0f} s = {fps:.1f} fps")
    print(f"depth: {100 * valid.mean():.0f}% of pixels valid, median {np.median(depth[valid]) if valid.any() else 0:.3f} m")
    print("intrinsics:", {k: round(v, 1) for k, v in meta.items() if k in ("fx", "fy", "cx", "cy")})
    print("saved to", out.resolve())


if __name__ == "__main__":
    main()
