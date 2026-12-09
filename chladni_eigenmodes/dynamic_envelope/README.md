# Dynamic envelope

This subproject integrates the specified first-order complex modal envelope
equation. It preserves history as the driving point moves, but does not show
the rapid carrier oscillation and does not perform RMS averaging.

```bash
python dynamic_envelope_movie.py ../output/generative_art_fem.h5 \
  --n-modes 30 --drive-mode 10 --trajectory ellipse \
  --center 1.4 0.25 --radii 0.05 0.03 --output output/dynamic_envelope_ellipse.mp4
```
