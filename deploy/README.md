# Public Gradio Space deployment

The deployment package contains only the Gradio app, `src/`, `configs/`, and
the pinned runtime dependencies. It does not include the dataset, reports, or
saved evaluation outputs.

From the repository root, build the upload folder:

```powershell
python deploy/build_hf_space.py
```

Then sign in to Hugging Face from the same machine. Paste the access token
only into the CLI prompt; do not put it in chat or a command line:

```powershell
hf auth login
hf auth whoami
```

Create a public Gradio Space with the chosen account and name, then upload
the folder printed by the builder:

```powershell
hf repos create ACCOUNT/car-license-plate-detection-cse281 --type space --sdk gradio --flavor cpu-basic --public
hf upload ACCOUNT/car-license-plate-detection-cse281 "C:\path\printed\by\builder" . --repo-type space
```

The Space may take a few minutes to install dependencies and start. Its public
URL is `https://ACCOUNT-car-license-plate-detection-cse281.hf.space`.
