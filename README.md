# NeuroCatch

**Can an agent learn to predict its next observation from pixels and its own actions?**

NeuroCatch explores that question in nine small, reproducible experiments. Start with a browser-based catching task, then try spiking motor control, homeostasis, structural plasticity, short-term planning and visual prediction in a 2D arcade simulator.

[한국어 실험 보고서 · 방법, 결과 및 한계](EXPERIMENTS.ko.md) · [Raw prediction results](sense.csv)

![Experiment 08 showing the observed frame on the left and the prediction with errors highlighted on the right](preview.png)

In experiment 08, pink pixels mark a mismatch between the predicted and observed frames. The orange box locates the region with the largest error. The overlays are drawn after inference.

## Quick start

Download the repository and open **index.html** for the first experiment. It runs locally without a server. The browser interface is in Korean.

For the Python experiments, use Python 3.14 and a desktop environment. The following commands run the latest demo on Windows in PowerShell.

~~~powershell
git clone https://github.com/kkalrak/neurocatch.git
cd neurocatch
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\sense.cmd
~~~

On macOS or Linux, from the repository root, use the virtual environment directly.

~~~sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python sense.py --watch
~~~

Press **Esc** to exit. Experiment 08 starts with empty memory and saves its learned motion statistics to sense_memory.json after an episode or on exit. Move that file aside to start fresh. The benchmark uses a separate model.

## Experiments

Run each Python entry point with **--watch** for a live demo. Running it without that flag regenerates its benchmark files. The experiments are related prototypes with different inputs and objectives.

| # | Question | Entry point | Measurements |
|---|---|---|---|
| 01 | Can predictable feedback teach catching? | [index.html](index.html) | [Catch rate](results.csv) |
| 02 | Can spiking neurons learn movement? | [pilot.py](pilot.py) | [Transfer](spikes.csv), [control](pilot.csv) |
| 03 | What happens when controls reverse mid-game? | [adaptive.py](adaptive.py) | [Adaptation](adaptive.csv) |
| 04 | How do internal energy and damage change behavior? | [homeostasis.py](homeostasis.py) | [Regulation](body.csv) |
| 05 | Which connections can be pruned safely? | [plastic.py](plastic.py) | [Prediction](plastic.csv), [play](plastic_play.csv) |
| 06 | Does forecasting motion improve avoidance? | [dream.py](dream.py) | [Rollouts](dream.csv) |
| 07 | Can visual detections replace game coordinates? | [vision.py](vision.py) | [Detection](vision.csv) |
| 08 | Can the agent predict pixels without object labels? | [sense.py](sense.py) | [Frame errors](sense.csv) |
| 09 | Which object responds to my actions? | [agency.py](agency.py) | [Agency](agency.csv) |

## Which object do I control?

Run **agency.cmd** on Windows or **python agency.py --watch** with the environment active. Three visually identical objects move independently except for the one responding to the agent. The green outline shows the inferred target. The simulator reverses the controls, switches targets and finally disconnects the action signal. The top label shows the experimental condition for the viewer. The observer only receives visual detections and its command history.

[Experiment 09 source](agency.py) · [Results for 20 seeds](agency.csv)

## A result you can reproduce

Experiment 08 learns from 1,000 frames of random movement, then freezes the model and tests six held-out seeds for 300 frames each. The baseline copies the previous frame. Errors count pixels with any RGB mismatch.

| Predictor | Mean wrong pixels per frame, alternate palette |
|---|---:|
| Copy previous frame | 1,450.86 |
| Learned motion without the action signal | 452.94 |
| Learned motion conditioned on the action | 67.19 |

The mean per-seed error reduction against copying was **95.39%**. The simple simulator has a uniform background and mostly rigid motion. Changing the palette preserves the geometry. The model uses hand-designed segmentation, tracking and patch translation. This result measures one-step prediction in this environment. It does not establish general visual understanding or validate the free energy principle.

## Tests and reproduction

With the virtual environment active, run the commands below from the repository root. Tests use SDL dummy drivers. Node.js is only needed to regenerate experiment 01. Benchmark commands overwrite the corresponding tracked CSV files and some starter models.

~~~sh
python -m unittest discover
node bench.js
python spikes.py
python pilot.py
python adaptive.py
python homeostasis.py
python plastic.py
python dream.py
python vision.py
python sense.py
python agency.py
~~~

The repository includes the simulator, starter models and raw measurements. No external game installation, account or GPU is required. Results were collected on Windows with Python 3.14, pygame-ce 2.5.8 and NumPy 2.5.1. Rendering and numerical results can vary by platform.

## 한국어 실행 안내

첫 번째 실험은 내려받은 폴더에서 **index.html**을 열면 됩니다. Windows에서는 위의 PowerShell 명령으로 가상환경을 만든 뒤 **sense.cmd**를 실행하세요. 왼쪽은 실제 화면이고 오른쪽은 예측 화면입니다. 분홍색은 틀린 픽셀, 주황색 사각형은 오차가 가장 큰 영역입니다. 9단계는 **agency.cmd**를 실행하세요. 초록색 테두리는 모델이 조작 대상으로 추정한 물체입니다. 실험별 설계와 대조군은 [한국어 연구 기록](EXPERIMENTS.ko.md)에 정리했습니다.
