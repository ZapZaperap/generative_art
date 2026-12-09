# Full modal dynamics

The entry point delegates to the existing `fem_transient_movie.py`, which
integrates the second-order damped modal oscillators and retains its
cycle-averaged RMS visualization.

```bash
python fem_transient_movie.py ../output/generative_art_fem.h5 \
  --n-modes 30 --drive-mode 5 --total-time 20 \
  --output output/full_modal_dynamics_transient_rms.mp4
```
