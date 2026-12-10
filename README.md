<!-- headline:start -->
**Verdict:** On public data, one person's picks did not beat a model of the crowd. A reward model trained only on one rater's picks predicted which of two images they prefer 73.6% of the time after 25 picks and 76.2% after 200 (chance 50%, 10 HPDv2 raters, held-out prompts). A crowd model trained on the other nine raters got 78.4% with none of that rater's picks, and fine-tuning it on 200 of their picks changed it by +0.02 points (95% CI -0.05 to +0.09). The model from a rater's picks alone matched the crowd model only when it had all ~11,495 of that rater's training picks: 78.6%, +0.14 points against the crowd (95% CI -0.08 to +0.35). A generic aesthetic score got 73.6%.
<!-- headline:end -->

# pairtaste

[![tests](https://github.com/real-adi1806/pairtaste/actions/workflows/tests.yml/badge.svg)](https://github.com/real-adi1806/pairtaste/actions/workflows/tests.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

**Teach a small reward model which of two images you prefer, then measure how many picks it
took.** You click your favourite of two images about 40 times in a plain local page. One command
then fits a model of those picks, plots how well it predicts picks it never saw, and ranks your
images by it. It is the reward-model half of RLHF, small enough to read in one sitting. The repo
also measures, on public data, whether one person's picks beat a model of the crowd.

![Accuracy at predicting one rater's picks against the number of their picks used for training](figures/curve.png)

## Install

```sh
git clone https://github.com/real-adi1806/pairtaste && cd pairtaste && uv sync
```

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12. Runs on a Mac GPU, a CUDA GPU or the CPU
(only the Mac GPU path has been run). The first `train` downloads the SigLIP weights.

## Teach it your taste

```sh
uv run pairtaste pick --images ~/Pictures/some-folder     # prints a local URL; open it yourself
uv run pairtaste train --images ~/Pictures/some-folder    # model, scores and two figures
```

`pick` serves one page on `127.0.0.1`, on the first free port from 9100, and never opens a
browser. Two images side by side, **Left (A)**, **Right (D)** or **Skip (S)**, 40 pairs unless
you pass `--pairs`. Every pick is
written to `picks.json` in that folder straight away (file names only, no paths), so you can stop
and come back. `--terminal` does the same in the terminal without a browser.

`train` embeds the folder once (SigLIP, cached), fits the model on all your picks, and writes to
`pairtaste-out/` in that folder:

- `curve.png`: accuracy on your own held-out picks as the number of training picks grows (20% held
  out, 50 random splits), against chance and the crowd model;
- `grid.png`: the same images ranked by the crowd model and by your model;
- `scores.csv` (every image, best first), `model.json` (768 weights) and `summary.json`.

Real output from a run on 20 synthetic noise images where the "person" always preferred the
brighter one (a rule with a known answer, not a real person's taste):

```
$ uv run pairtaste pick --images demo-images --terminal --pairs 30
20 images, 0 picks so far, aiming for 30
pick 1 of 30:  1) img15.png   2) img03.png
1, 2, s(kip) or q(uit): ...
done: 30 picks saved to picks.json
$ uv run pairtaste train --images demo-images
30 picks: your model predicts 94% of held-out picks (chance 50%, crowd model 59%)
fewer than 50 picks: these numbers move a lot from split to split
wrote model.json, scores.csv, curve.png and grid.png to demo-images/pairtaste-out
```

By default your model learns from your picks only. `--mode finetuned` starts from the crowd model
instead, but on the data below a fine-tune never moved measurably off the crowd model, so its
ranking would just be the crowd's; the curve shows both either way. Below 50 picks the held-out
numbers swing a lot from split to split, and `train` says so.

## Results

<!-- results:start -->
| Your picks | Your picks only | Crowd model + your picks | Fine-tuned minus crowd, percentage points (raters better) |
|---|---|---|---|
| 0 | 50.0% (chance) | 78.4% (77.7 to 79.1) | 0.00 (0.00 to 0.00; 0 of 10) |
| 10 | 69.8% (68.4 to 71.1) | 78.4% (77.7 to 79.1) | -0.01 (-0.03 to 0.00; 4 of 10) |
| 25 | 73.6% (72.7 to 74.3) | 78.4% (77.7 to 79.1) | 0.00 (-0.03 to +0.01; 5 of 10) |
| 50 | 74.9% (74.1 to 75.7) | 78.4% (77.7 to 79.1) | -0.01 (-0.04 to +0.01; 5 of 10) |
| 100 | 75.6% (74.8 to 76.4) | 78.4% (77.7 to 79.2) | 0.00 (-0.06 to +0.05; 6 of 10) |
| 200 | 76.2% (75.4 to 76.9) | 78.5% (77.7 to 79.2) | +0.02 (-0.05 to +0.09; 6 of 10) |
| 500 | 76.9% (76.1 to 77.5) | 78.5% (77.8 to 79.2) | +0.05 (-0.04 to +0.13; 7 of 10) |
| 1000 | 77.4% (76.6 to 78.1) | 78.5% (77.8 to 79.2) | +0.09 (-0.04 to +0.21; 7 of 10) |
| all (~11,495) | 78.6% (77.9 to 79.3) | 78.5% (77.7 to 79.3) | +0.07 (-0.25 to +0.38; 5 of 10) |
<!-- results:end -->

Accuracy is the share of a rater's held-out pairs where the model ranks their chosen image higher
(ties count half). Each cell is the mean over raters with a 95% bootstrap interval over raters.

The fine-tune hardly moves at any n. That fits the next check: a model trained on one rater
predicts that rater barely better than it predicts the other nine, so there is little in one
person's picks that the crowd model has not already learned.

<!-- baselines:start -->
| Zero picks from you | Accuracy | 95% CI over raters | SD between raters, points |
|---|---|---|---|
| Chance | 50.0% |  |  |
| Generic aesthetic score (LAION head on CLIP ViT-L/14) | 73.6% | 73.0 to 74.2 | 1.0 |
| Crowd model: same reward model, trained on the other raters | 78.4% | 77.7 to 79.1 | 1.2 |
| Oracle: the other raters' average ranking of the same test images | 83.2% | 82.5 to 83.9 | 1.2 |
<!-- baselines:end -->

<!-- details:start -->
- **Is it your taste or just taste?** A model trained on all of one rater's training picks scores 78.6% on that rater's held-out picks and 77.9% on the other raters' held-out picks: a gap of +0.66 points (95% CI -0.12 to +1.48). That gap is all the personal taste this model could find in the data.
- **Spread.** Bands and intervals are over the 10 raters (each rater's number is the mean of 5 splits x 4 random pick orders). The largest standard deviation between the 5 splits' means, for any row above, is 1.2 points.
- **Regularisation.** The L2 strength was fixed at 1.0 before the run. With 0.1 or 10 instead (one pick order per split), the crowd model scores 77.6% and 78.6%, your picks only at 200 picks 75.9% and 75.9%, and the fine-tune at 200 picks 77.1% and 78.6%.
- **Rank direction.** HPDv2 stores a rank per image. Reading rank 0 as best, the generic score agrees with raters 72.9% of the time; reading it as worst, 27.1%. So rank 0 is best.
- **Picker, end to end.** A simulated person who always prefers the brighter image made 40 picks through the picker's HTTP endpoints on 60 HPDv2 images (no browser), then `train` ran with SigLIP. Trained on 32 picks, the default model (your picks only) predicted 68% of the 8 held-out picks (SD 14 points over 50 splits), the fine-tuned crowd model 53%, the crowd model alone 51%. With 8 held-out picks these numbers are rough. Whole run: 9 s.
- **The grid** shows rater 8, the rater who agrees least with the others (80.7% on training prompts), on the held-out prompt where the generic and personal rankings differ most (Kendall tau 0.00, out of 82 candidate prompts). It is the case picked to make a difference visible, not a typical one. On this prompt the personal model agrees with the rater on 69% of pairs and the generic score on 75%.
<!-- details:end -->

![The same nine images for one held-out prompt, ranked by the generic score, by one rater's model, and by the rater](figures/grid.jpg)

*How to read it: the bottom row is one person's own ranking of nine images, best on the left. The top row is a generic "looks good" score's ranking; the middle row is a model trained on 200 of that person's picks. Here the generic score matched the person better (75% of pairs against 69%). It is one hand-picked example of the main finding, not a typical case.*

## How it works

```
your picks:  (image A beat image B), ...
     |
     v
SigLIP ViT-B/16 -> 768 numbers per image (x)
     |
     v
reward r(x) = w . x        P(A beats B) = sigmoid(r(A) - r(B))
     |
     v
fit w: minimise -log P(each pick) + l2 * |w - w_start|^2   (w_start = 0, or the crowd model)
```

1. Each image becomes a 768-number SigLIP embedding, computed once and cached.
2. A reward is a weighted sum of those numbers; the weights are your taste.
3. The Bradley-Terry model turns the gap between two rewards into the chance you pick one.
4. Training finds the weights that make your actual picks most likely, solved exactly by Newton's
   method (`pairtaste/bt.py`, about 100 lines).
5. The fine-tune is the same fit with the L2 pull centred on the crowd model instead of zero, so
   a few picks only nudge it. On HPDv2 even every training pick barely moved it (Results).

## The experiment

Data: the HPDv2 test split, where each of 10 raters ranked all 9 or 10 images of all 400 prompts,
which gives 15,300 picks per rater. A pick is always between two images made for the same prompt.

The split was written to `splits/hpdv2_test_split.json` before any model was trained: 5 split
seeds, each holding out the same 100 prompts for every rater. No model ever trains on a pick from
a held-out prompt, including other raters' picks. For every rater and split:

- **(a) chance**: 50%.
- **(b) generic**: the LAION improved aesthetic predictor on CLIP ViT-L/14 embeddings. No picks.
- **(c) crowd model**: the reward model above fit on the other nine raters' training picks.
- **(d) your picks only**: fit on the first n of this rater's training picks, drawn in a random
  order (4 orders per split), for n = 0, 10, 25, 50, 100, 200, 500, 1000 and all.
- **(e) crowd model + your picks**: (c) fine-tuned on the same n picks.

Run it yourself (157 MB of data plus the model weights on first run):

```sh
uv run pairtaste all          # download, embed, experiment, figures, README numbers
uv run --extra dev pytest     # the test suite
```

<!-- compute:start -->
Measured on the machine that made `results/results.json` (Darwin arm64, mps): clip-l14 embeddings 227 s, siglip embeddings 55 s, the experiment itself 157 s.
<!-- compute:end -->

Every number in the Results section is written by `uv run pairtaste report` from
`results/results.json`; a test fails if the README and the file disagree.

## Limits

- **One dataset, ten raters.** HPDv2's test split is the only public set I could open that has
  per-rater ids on many shared images. Ten people is enough to see a pattern, not to describe
  people in general. Pick-a-Pic, which has many more users, is untested: its official Hugging Face
  copies returned HTTP 401 when this was built, and the open anonymous copy of v1 states no
  licence.
- **These raters agree with each other**, which leaves little room for personal taste to show.
  People who disagree more, or a folder of images where taste differs more, could give a
  different answer. That was not tested.
- **Pairs here are always two images for the same prompt.** The picker pairs any two images in
  your folder, which is a different task. The picker run above shows the pipeline works end to
  end on a known synthetic rule, not that it captures a real person's taste.
- **Only linear reward models on frozen embeddings** were tried: no fine-tuning of the image
  encoder, no other embedding models in the experiment, no active choice of which pair to show
  next.
- **L2 strength was fixed in advance, not tuned per rater, but not blind to the data.** The value
  1.0 is the middle of three (0.1, 1, 10) that a scouting run tried on this same dataset before the
  split was fixed. The sensitivity check above shows the conclusion holds at all three.
- **Not tested: a real person on their own folder.** The question that matters for the picker is
  whether someone whose taste differs from the crowd's gets a model that beats the crowd on their
  own images. The pipeline is ready for that; the measurement has not been made.

## Data and model licences

| What | Used for | Licence (from its own page) |
|---|---|---|
| [HPDv2](https://huggingface.co/datasets/ymhao/HPDv2) test split (Wu et al. 2023) | rankings and images | Apache-2.0 (dataset card) |
| [timm/ViT-B-16-SigLIP](https://huggingface.co/timm/ViT-B-16-SigLIP) | embeddings for every reward model | apache-2.0 (model card tag) |
| [timm/vit_large_patch14_clip_224.openai](https://huggingface.co/timm/vit_large_patch14_clip_224.openai) | embeddings for the generic baseline | apache-2.0 (model card tag) |
| [improved-aesthetic-predictor](https://github.com/christophschuhmann/improved-aesthetic-predictor) | the generic baseline head | Apache-2.0 (repo licence) |
| [open_clip](https://github.com/mlfoundations/open_clip) | loading the image models | MIT licence text (repo LICENSE file) |

Nothing large is in this repo: the data (157 MB) and the weights download on first run into
`data/` and the Hugging Face cache. Two small things derived from HPDv2 are included:
`pairtaste/crowd_siglip.json` (the 768 weights of the crowd model, fit on all 10 raters by
`pairtaste crowd`) and `figures/grid.jpg` (27 thumbnails of 9 generated images from one test
prompt). The HPDv2 card gives no licence per image beyond the dataset's Apache-2.0. The grid
only uses prompts with nine images: the ten-image prompts read like COCO photo captions and some
of their images look like real photographs, whose own licences the card does not cover. The CLIP
model card notes OpenAI built CLIP for research, not general deployment; here it only scores
images for the baseline.

## Prior art

Personal reward models for images are an active research area; this repo is a small, runnable
measurement, not a new method. I found no open tool that does "pick 40 pairs, see your own
accuracy curve", but I did not search exhaustively.

- PAL: Sample-Efficient Personalized Reward Modeling for Pluralistic Alignment (ICLR 2025):
  [paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/2858f8c8683aaa8c12d487354cf328dc-Abstract-Conference.html)
- Personalized Preference Fine-tuning of Diffusion Models: [arXiv 2501.06655](https://arxiv.org/abs/2501.06655)
- Personalized Reward Modeling for Text-to-Image Generation: [arXiv 2511.19458](https://arxiv.org/abs/2511.19458)
- Personalizing Text-to-Image Generation to Individual Taste: [arXiv 2604.07427](https://arxiv.org/abs/2604.07427)
- Personalize at Test Time: Learning User Preferences for Image Generation: [arXiv 2610.09015](https://arxiv.org/abs/2610.09015)
- The crowd side: Pick-a-Pic ([arXiv 2305.01569](https://arxiv.org/abs/2305.01569)) and Human
  Preference Score v2 ([arXiv 2306.09341](https://arxiv.org/abs/2306.09341)), whose test split
  this repo uses.

## Development

```sh
uv sync --extra dev
uv run --extra dev pytest    # 52 tests, about 10 s, no data download and no model needed
```

CI runs the same tests on Linux without torch (the tests never load a model). `pairtaste all`
reruns the whole experiment and needs the 157 MB download.

## Credits

The experiment uses the HPDv2 test split: Wu et al., Human Preference Score v2,
[arXiv 2306.09341](https://arxiv.org/abs/2306.09341). Licences of the data and models are in the
table above. No separate citation entry exists for this repo.

## Licence

MIT, see [LICENSE](LICENSE).
