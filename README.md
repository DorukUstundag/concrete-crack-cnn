# Concrete crack detection with small CNNs

MATH 494 final project. PyTorch models that decide whether a photo of a concrete surface shows a crack.
Full write-up: [note.pdf](note.pdf).

**Result:** 99.53% accuracy on 6,000 held-out images (3 false alarms, 25 missed cracks) with three 3×3 convolution
layers, Leaky ReLU and random flips.

**Known weakness:** if dark concrete is missing from the training data, accuracy on it drops to 92.7–98.2%,
because dark areas are mistaken for cracks.

## Files

| Path | Content |
|---|---|
| `crack_cnn.py` | data preparation, models M1–M6, training, tests |
| `report.py` | selection rule; all tables, figures and network drawings |
| `weights/M5_leaky_42_aug.pt` | trained weights of the final model |
| `CNN_Computation_Plani.pdf` | the modelling plan the experiments follow (in Turkish) |
| `trial.py` | tries the trained model on one of the two example images |
| `results/` | split of every image, metrics of every run |
| `note.tex`, `report/` | source of the write-up |

## Run

1. Install Python 3.13 and the packages:
   `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132`
2. Download the [data set](https://doi.org/10.17632/5y9wdsg2zt.2) and unpack it so that
   `Concrete Crack Images for Classification/Negative` and `.../Positive` are next to the scripts.
3. Run:

```
python crack_cnn.py prepare                  # decode images, find duplicates, split
python crack_cnn.py check                    # self-check
python crack_cnn.py train M5:leaky:42:aug    # the final model, about a minute on a laptop RTX 5070
python crack_cnn.py test M5:leaky:42:aug
```

`train` skips runs that already have a file in `results/runs/`, so delete `results/runs/M5_leaky_42_aug.json` before
training the final model yourself. To run `test` without training, copy `weights/M5_leaky_42_aug.pt` to
`~/.cache/concrete-cnn/` after `prepare`.
Weights and the 2 GB pixel cache go to `~/.cache/concrete-cnn`.

## Use the trained model on one image

```python
import torch
from crack_cnn import build, to_input, _decode

net = build("M5", "leaky")
net.load_state_dict(torch.load("weights/M5_leaky_42_aug.pt", map_location="cpu"))
x = torch.tensor(_decode("photo.jpg")).permute(2, 0, 1)[None]    # resized to 128x128 RGB
print("P(crack) =", torch.sigmoid(net.eval()(to_input(x))).item())
```

The model was trained on close-up photos of plain concrete surfaces; expect worse results on other kinds of pictures.

## Data

Ç. F. Özgenel, *Concrete Crack Images for Classification*, Mendeley Data, V2, 2019,
[doi:10.17632/5y9wdsg2zt.2](https://doi.org/10.17632/5y9wdsg2zt.2). The full data set is not included here,
only the examples shown in the figures and the two images `positive_example.jpg` and `negative_example.jpg`.
