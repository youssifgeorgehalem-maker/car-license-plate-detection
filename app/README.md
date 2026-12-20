# Demo app

Gradio demo for the final pipeline (plus baselines/Pipelines A/B for comparison).

## Run locally

```bash
pip install -r requirements.txt -r app/requirements.txt
python app/app.py
```

Open http://127.0.0.1:7860, upload a car photo, and press **Detect plate**.
For Pipeline C the intermediate stages (smoothed / Sobel-x edges / Otsu
binary / after morphology) are shown under the annotated output, which is
also how failure cases are demonstrated live.

## No-Gradio fallback (command line)

```bash
python -m src.run_pipeline --image <image.png> --output out.png --stages-dir stages/
```

## Canvas / public deployment (to do before the discussion)

- Record a short screen capture of this demo (success image + one failure
  image) **or** deploy to a public Gradio Space, then upload the link/video
  to Canvas as instructed. Localhost URLs are not reachable by examiners.
