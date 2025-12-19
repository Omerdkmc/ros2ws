"""Create a GIF animation from flock position logs saved by `swarm_flock.py`.

Usage: edit the `DRONE_IDS` list below or run from command line:

	python flock_plotter.py --ids 3 4 6 --output flock.gif --fps 20 --tail 4.0

Features:
- Reads CSV files named `flock_cf{ID}_positions.csv` found in the same directory as this script
  (or in a specified data directory).
- Interpolates positions to a common timeline and creates a GIF with fading traces (tails).

CSV format expected (header): timestamp,x,y,vx,vy

This script avoids heavy external deps; it uses numpy and matplotlib (and pillow to write GIFs).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from typing import Dict, List, Tuple, Optional

import matplotlib
# Use non-interactive backend so this works on headless systems
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation
import numpy as np
try:
	# prefer modern imageio v2, fall back if not available
	import imageio.v2 as imageio
except Exception:
	import imageio


def read_csv_positions(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Read CSV with header [timestamp,x,y,vx,vy].

	Returns arrays (t, x, y) as numpy arrays sorted by t.
	"""
	ts: List[float] = []
	xs: List[float] = []
	ys: List[float] = []
	if not os.path.exists(path):
		raise FileNotFoundError(path)
	with open(path, "r") as fh:
		reader = csv.reader(fh)
		header = next(reader, None)
		for row in reader:
			if not row:
				continue
			try:
				t = float(row[0])
				x = float(row[1])
				y = float(row[2])
			except Exception:
				# skip malformed rows
				continue
			ts.append(t)
			xs.append(x)
			ys.append(y)
	if len(ts) == 0:
		return np.array([]), np.array([]), np.array([])
	arr = np.argsort(ts)
	return np.array(ts)[arr], np.array(xs)[arr], np.array(ys)[arr]


def build_timeline(data: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]], fps: int) -> np.ndarray:
	tmin = min(t[0] for t, x, y in data.values() if len(t) > 0)
	tmax = max(t[-1] for t, x, y in data.values() if len(t) > 0)
	dt = 1.0 / float(fps)
	# include last sample
	return np.arange(tmin, tmax + 1e-6, dt)


def interp_to_timeline(t_src: np.ndarray, x_src: np.ndarray, y_src: np.ndarray, t_target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
	if len(t_src) == 0:
		return np.full_like(t_target, np.nan, dtype=float), np.full_like(t_target, np.nan, dtype=float)
	# np.interp will fill out-of-bounds with edge values; we prefer NaN outside the recorded range
	x_interp = np.interp(t_target, t_src, x_src, left=np.nan, right=np.nan)
	y_interp = np.interp(t_target, t_src, y_src, left=np.nan, right=np.nan)
	# fix the left/right np.nan manually: np.interp doesn't accept nan fill directly for older numpy, so handle mask
	mask_left = t_target < t_src[0]
	mask_right = t_target > t_src[-1]
	x_interp[mask_left | mask_right] = np.nan
	y_interp[mask_left | mask_right] = np.nan
	return x_interp, y_interp


def make_segments(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
	# Given arrays of shape (N,), produce (N-1, 2, 2) segments for LineCollection
	points = np.stack([xs, ys], axis=1)
	segs = np.stack([points[:-1], points[1:]], axis=1)
	return segs


def rgba_colors(base_rgb: Tuple[float, float, float], n: int, alpha_min: float = 0.05, alpha_max: float = 0.95) -> np.ndarray:
	# produce an array shape (n, 4) with alpha ramp from alpha_min (oldest) to alpha_max (newest)
	if n <= 0:
		return np.zeros((0, 4), dtype=float)
	alphas = np.linspace(alpha_min, alpha_max, n)
	cols = np.tile(np.array(base_rgb + (1.0,)), (n, 1)).astype(float)
	cols[:, 3] = alphas
	return cols


def create_animation(data_interp: Dict[int, Tuple[np.ndarray, np.ndarray]],
					 timeline: np.ndarray,
					 ids: List[int],
					 output_path: str,
					 fps: int = 20,
					 tail_seconds: float = 3.0,
					 figsize: Tuple[float, float] = (6.4, 4.8),
					 dpi: int = 120,
					 cmap_name: str = "tab10",
			 downsample: int = 1,
			 max_frames: int = None,
			 playback_fps: float = None,
			 xlim: Optional[Tuple[float, float]] = None,
			 ylim: Optional[Tuple[float, float]] = None) -> None:
	# Determine bounding box
	# all_x = np.hstack([x[np.isfinite(x)] for x, y in data_interp.values() if x.size > 0]) if any(x.size > 0 for x, y in data_interp.values()) else np.array([0.0])
	# all_y = np.hstack([y[np.isfinite(y)] for x, y in data_interp.values() if y.size > 0]) if any(y.size > 0 for x, y in data_interp.values()) else np.array([0.0])
	# xmin, xmax = float(np.nanmin(all_x)), float(np.nanmax(all_x))
	# ymin, ymax = float(np.nanmin(all_y)), float(np.nanmax(all_y))
	xmin, xmax = -3.30, 3.50
	ymin, ymax = -3.67, 3.8

	# Override limits if explicitly provided by caller (or CLI)
	if xlim is not None:
		xmin, xmax = float(xlim[0]), float(xlim[1])
	if ylim is not None:
		ymin, ymax = float(ylim[0]), float(ylim[1])

	# # add margin
	# xpad = max(0.5, 0.05 * (xmax - xmin if xmax > xmin else 1.0))
	# ypad = max(0.5, 0.05 * (ymax - ymin if ymax > ymin else 1.0))
	# xmin -= xpad
	# xmax += xpad
	# ymin -= ypad
	# ymax += ypad

	fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
	# Enforce fixed axis limits so the view doesn't auto-rescale during rendering.
	ax.set_xlim(xmin, xmax)
	ax.set_ylim(ymin, ymax)
	# Disable autoscaling to keep limits fixed throughout the animation.
	ax.set_autoscale_on(False)
	ax.set_aspect('equal', 'box')
	ax.set_xlabel('X (m)')
	ax.set_ylabel('Y (m)')
	ax.set_title('Flock trajectories')

	# Styling per drone
	cmap = plt.get_cmap(cmap_name)
	colors = {drone_id: cmap(i % cmap.N)[:3] for i, drone_id in enumerate(ids)}

	# Per-drone artists
	linecols: Dict[int, LineCollection] = {}
	scatters = {}

	# Pre-create LineCollections and scatter placeholders
	for drone_id in ids:
		lc = LineCollection([], linewidths=2.5, zorder=1)
		ax.add_collection(lc)
		linecols[drone_id] = lc
		sc = ax.scatter([], [], s=60, zorder=2, label=f'CF{drone_id}', color=colors[drone_id])
		scatters[drone_id] = sc

	ax.legend(loc='upper right')

	n_tail_frames = max(1, int(round(tail_seconds * fps)))

	def update(frame_idx: int):
		t_cur = timeline[frame_idx]
		for drone_id in ids:
			x_full, y_full = data_interp[drone_id]
			# compute indices up to current frame
			idx = frame_idx
			start_idx = max(0, idx - n_tail_frames)
			xs = x_full[start_idx: idx + 1]
			ys = y_full[start_idx: idx + 1]
			# Replace nan with previous valid point where possible to avoid broken segments
			valid_mask = np.isfinite(xs) & np.isfinite(ys)
			if np.sum(valid_mask) < 2:
				# not enough points to draw a segment
				linecols[drone_id].set_segments([])
				scatters[drone_id].set_offsets(np.array([[np.nan, np.nan]]))
				continue
			# keep only contiguous valid subarray that ends at the latest valid point before/at idx
			last_valid = np.where(valid_mask)[0][-1]
			first_valid = np.where(valid_mask)[0][0]
			xs = xs[first_valid:last_valid + 1]
			ys = ys[first_valid:last_valid + 1]

			if xs.size < 2:
				linecols[drone_id].set_segments([])
				scatters[drone_id].set_offsets(np.array([[xs[-1], ys[-1]]]))
				continue

			segs = make_segments(xs, ys)
			colors_rgba = rgba_colors(colors[drone_id], len(segs), alpha_min=0.05, alpha_max=0.95)
			linecols[drone_id].set_segments(segs)
			linecols[drone_id].set_color(colors_rgba)
			scatters[drone_id].set_offsets(np.array([[xs[-1], ys[-1]]]))

		ax.set_title(f'Flock trajectories — t = {t_cur:.2f} s')
		return list(linecols.values()) + list(scatters.values())

	# Prepare list of frame indices to render. We support downsampling and an
	# optional max_frames cap to avoid creating too many frames (helps on low-RAM machines).
	if downsample <= 0:
		downsample = 1
	frame_indices = list(range(0, len(timeline), downsample))
	if max_frames is not None and max_frames > 0:
		frame_indices = frame_indices[: max_frames]

	# Effective fps: by default, if we skip frames (downsample>1) we lower the output
	# FPS so playback matches real time (fps/downsample). If the user provides
	# an explicit playback_fps, use that instead (this lets the user control
	# final playback speed directly).
	if playback_fps is not None:
		effective_fps = float(playback_fps)
	else:
		effective_fps = float(fps) / float(downsample)
	print(f"Streaming and saving animation to {output_path} ({len(frame_indices)} frames, input fps={fps}, downsample={downsample}, output fps={effective_fps:.2f})...")

	# Stream frames to disk using imageio to avoid holding all frames in memory.
	# Choose writer settings based on requested file extension.
	_, ext = os.path.splitext(output_path)
	ext = ext.lower()
	writer_kwargs = {"fps": effective_fps}
	if ext in ('.mp4', '.mov', '.mkv'):
		# prefer ffmpeg backend for video formats; imageio will use it if available
		writer_fmt = 'ffmpeg'
		# codec choice can be left to ffmpeg; libx264 is common for mp4
		writer_kwargs['codec'] = 'libx264'
	else:
		# default (e.g., .gif)
		writer_fmt = None

	try:
		if writer_fmt is None:
			writer = imageio.get_writer(output_path, mode='I', **writer_kwargs)
		else:
			writer = imageio.get_writer(output_path, format=writer_fmt, mode='I', **writer_kwargs)
	except Exception as e:
		raise RuntimeError(f"Could not create writer for {output_path}: {e}\nMake sure ffmpeg is installed for mp4 output (or choose .gif).")
	try:
		for count, frame_idx in enumerate(frame_indices, start=1):
			update(frame_idx)
			# draw and grab the pixel buffer from the Agg canvas
			fig.canvas.draw()
			w, h = fig.canvas.get_width_height()
			img = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8').reshape((h, w, 3))
			writer.append_data(img)
			if count % 50 == 0:
				print(f"  wrote {count}/{len(frame_indices)} frames...")
	finally:
		writer.close()
	print("Saved.")


def main_cli():
	here = os.path.dirname(os.path.abspath(__file__))
	default_data_dir = here

	parser = argparse.ArgumentParser(description='Create GIF from flock CSV logs')
	parser.add_argument('--ids', nargs='+', type=int, default=[1, 3, 4, 5, 6, 7], help='drone IDs to include (e.g. 3 4 6)')
	parser.add_argument('--data-dir', type=str, default=default_data_dir, help='directory containing flock_cf{ID}_positions.csv files')
	parser.add_argument('--output', type=str, default=os.path.join(here, 'flock_animation_180sec.mp4'), help='output GIF path')
	parser.add_argument('--fps', type=int, default=45, help='frames per second for the GIF')
	parser.add_argument('--tail', type=float, default=12.0, help='tail length in seconds (fading trace)')
	parser.add_argument('--downsample', type=int, default=5, help='render every Nth frame (use >1 to skip frames and reduce load)')
	parser.add_argument('--max-frames', type=int, default=None, help='maximum number of frames to render (after downsampling)')
	parser.add_argument('--dpi', type=int, default=120, help='figure DPI')
	parser.add_argument('--width', type=float, default=8.0, help='figure width in inches')
	parser.add_argument('--height', type=float, default=6.0, help='figure height in inches')
	parser.add_argument('--playback-fps', type=float, default=45, help='figure height in inches')
	args = parser.parse_args()

	ids = args.ids
	csv_prefix = 'flock_cf'
	csv_suffix = '_positions.csv'

	# Read data
	raw_data: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
	for drone_id in ids:
		path = os.path.join(args.data_dir, f"{csv_prefix}{drone_id}{csv_suffix}")
		try:
			t, x, y = read_csv_positions(path)
			if t.size == 0:
				print(f"Warning: no data in {path}")
		except FileNotFoundError:
			print(f"Warning: file not found for CF{drone_id}: {path}")
			t, x, y = np.array([]), np.array([]), np.array([])
		raw_data[drone_id] = (t, x, y)

	if all(t.size == 0 for t, x, y in raw_data.values()):
		raise SystemExit('No position data found for requested drone IDs.')

	timeline = build_timeline(raw_data, fps=args.fps)

	# Interpolate each drone to timeline
	data_interp: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
	for drone_id, (t, x, y) in raw_data.items():
		xi, yi = interp_to_timeline(t, x, y, timeline)
		data_interp[drone_id] = (xi, yi)

	create_animation(data_interp, timeline, ids, args.output, fps=args.fps, tail_seconds=args.tail,
					 figsize=(args.width, args.height), dpi=args.dpi,
					 downsample=args.downsample, max_frames=args.max_frames, playback_fps=args.playback_fps)


if __name__ == '__main__':
	main_cli()

