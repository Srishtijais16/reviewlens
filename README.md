# ReviewLens

ReviewLens helps a reviewer decide whether a customer's photo shows the purchased product. Place a catalog reference and a review photo side by side, run local vision inference, inspect the evidence, and record a human decision. The demo works with your own photos or with real multi-angle examples from Columbia's COIL-20 research dataset.

![Review desk showing a real same-object pair sent to manual review](research/console-preview.png)

The roadster in this screenshot **is the same object in both photos**. Its DINOv2 cosine score (0.795) falls just below the calibrated threshold (0.803). This is a useful first demo: inspect the changed viewpoint, select **Confirmed match**, then open **History**. The saved case shows both the original model suggestion and the reviewer's decision. Example photographs courtesy of the Columbia University COIL-20 dataset.

## Start the workspace

Tested on Windows with Python 3.12 and CPU inference. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare.py
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8010
```

Open [the local review desk](http://127.0.0.1:8010). On macOS or Linux use `.venv/bin/python` in place of the Windows interpreter path. The setup downloads and verifies the model and COIL-20 archive once. After setup, inference and storage are local. No API key, GPU or frontend build is required.

### Try it with your own photos

1. Select **Choose catalog image** and **Choose review photo**. Supply two JPEG, PNG or WebP files (up to 8 MB and 12 megapixels each). Edit the label to identify the case.
2. Choose **Compare photos**. The backend computes the DINOv2 cosine score and a 64-bit difference-hash similarity. Scores are similarities, not probabilities. Only the embedding score controls the saved suggestion.
3. Choose **Confirmed match** or **Different product** after inspecting the images. History shows the latest 100 comparisons. SQLite retains small JPEG previews, scores, labels and decisions in `runtime/reviews.sqlite3`. Uploaded originals stay in request memory or the upload parser's temporary storage; they are not kept as case files.

## Experiment and paper

Read the [three-page project technical report](research/reviewlens-study.pdf), inspect [all confusion counts](research/results.json), or open **Research** in the interface. This is a reproducible project study on controlled object photographs. It is not a publication or an assessment of real customer-review accuracy.

| Held-out cross-view test | Correct accepts / 60 same-object pairs | False accepts / 540 different-object pairs |
| --- | ---: | ---: |
| DINOv2-small, quantized ONNX | 50 (83.3%) | 0 (0.0%) |
| 64-bit difference hash | 34 (56.7%) | 50 (9.3%) |

Threshold selection used objects 1–10, with a maximum calibration false accept rate of 1%. Testing used objects 11–20, six viewpoints and one catalog reference per object. A separate edited-copy test used crop, brightness and JPEG changes. DINOv2 accepted 10/10 edited matches and 0/90 impostors. The small object pool and repeated reference photos limit generalization. In particular, retail variants that differ only by size, colour or label still need independent testing.

## Code map and reproduction

| File | Purpose |
| --- | --- |
| [vision.py](vision.py) | Image normalization, ONNX inference, cosine similarity and difference hashing |
| [app.py](app.py) | FastAPI upload, evidence, decision, history and paper endpoints |
| [web](web/) | Responsive review console in HTML, CSS and JavaScript |
| [prepare.py](prepare.py) | Pinned model revision, dataset download and SHA-256 verification |
| [benchmark.py](benchmark.py) | Fixed object split, threshold selection and held-out evaluation |
| [verify.py](verify.py) | End-to-end HTTP check using an isolated temporary review database |
| [research/write_paper.py](research/write_paper.py) | Typesets the PDF and tables using the measured results |

With the project environment active, run `python verify.py` for the HTTP checks. Run `python benchmark.py` to regenerate the results, then restart the server to load the new thresholds. To rebuild the paper, install `reportlab==5.2.0` and run `python research/write_paper.py`.

## Provenance

The original MobileNetV2 image recommendation prototype, product metadata database and templates are preserved on `archive/original-main` at commit `24cc865`. ReviewLens on `main` is a subsequent verification demo and benchmark.

- **Model:** Meta's [DINOv2](https://arxiv.org/abs/2304.07193), distributed here through the [Xenova ONNX conversion](https://huggingface.co/Xenova/dinov2-small). Exact revision and hash are in the setup script.
- **Evaluation images:** S. A. Nene, S. K. Nayar and H. Murase, *Columbia Object Image Library (COIL-20)*, CUCS-005-96, 1996. The preparation script fetches the processed archive from the [official dataset page](https://www.cs.columbia.edu/CAVE/software/softlib/coil-20.php). Consult the source's usage terms for other uses.

## License

ReviewLens code is licensed under the [MIT License](LICENSE). The DINOv2 model and COIL-20 photographs retain their respective upstream terms.
