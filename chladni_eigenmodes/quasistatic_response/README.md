# Quasistatic response

This subproject evaluates the complex harmonic steady state independently at
each point of a moving trajectory. It has no memory of previous positions.

```bash
python quasistatic_movie.py ../output/generative_art_fem.h5 \
  --n-modes 30 --drive-mode 10 --trajectory ellipse \
  --center 1.4 0.25 --radii 0.05 0.03 --output output/quasistatic_response_ellipse.mp4
```
