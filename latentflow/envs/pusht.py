"""PushT-2, mirror-symmetric PushT-2 and Pixel Push-T (items M2.4, M3.4). MuJoCo contact. PushT-2: state obs + N(0,0.01I),
two pushers, block mass 1.8, actions [-1,1]^2 per pusher, 5x5 grid for GFlowNet. Mirror variant for E9.
Pixel: single pusher, 64x64 RGB (D-4), action noise sigma in {0,.1,.2,.3,.5}, end-point-only demo sets
{1,5,10,20,50,100,500}. Success: block within 0.05 (normalised) of goal.
"""
from __future__ import annotations

# BUILD: implement in the item named above. Keep the public names below.
