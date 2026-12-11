"""Maze2D-N (item M2.4). N point masses, 8x8 walled grid, actions {N,S,E,W,no-op}, impulse 0.2 cells,
restitution 0.4, velocity noise N(0,0.05I), collision ||s^i-s^j||<0.08 -> reward -1 and episode ends, goals in a
different room from all starts, N in {1,2,3,4,6,8}, horizon 50, 5k train / 1k val episodes per N.
E7 variant: action-noise std 0.5 in a marked half of the arena, 0 elsewhere.
"""
from __future__ import annotations

# BUILD: implement in the item named above. Keep the public names below.
