# Video-Language Understanding: A Survey from Model Architecture, Model Training, and Data Perspectives

<p>
  <a href="https://arxiv.org/abs/2406.05615"><img src="https://img.shields.io/badge/arXiv-2406.05615-b31b1b.svg" alt="arXiv"></a>
  <a href="https://aclanthology.org/2024.findings-acl"><img src="https://img.shields.io/badge/ACL-2024%20Findings-4b8bbe.svg" alt="ACL 2024 Findings"></a>
  <a href="#contributing"><img src="https://img.shields.io/badge/PRs-welcome-brightgreen.svg" alt="PRs welcome"></a>
  <a href="#"><img src="https://img.shields.io/github/stars/nguyentthong/video-language-understanding?style=social" alt="Stars"></a>
</p>

This repository accompanies our ACL 2024 (Findings) survey paper, [**Video-Language Understanding: A Survey from Model Architecture, Model Training, and Data Perspectives**](https://arxiv.org/abs/2406.05615). It curates **leaderboards**, **datasets**, and a **structured paper list** spanning the evolution of video-language understanding — from early RNN/CNN pipelines through transformer-based pre-training and into the current generation of large video–language models.

The list is actively maintained. Spotted an error or a missing paper? Please [open an issue](../../issues) or [submit a pull request](../../pulls) — see [Contributing](#contributing) below.

If our survey is useful for your research, please cite us:

```bibtex
@article{nguyen2024video,
  title   = {Video-Language Understanding: A Survey from Model Architecture, Model Training, and Data Perspectives},
  author  = {Nguyen, Thong and Bin, Yi and Xiao, Junbin and Qu, Leigang and Li, Yicong and
             Wu, Jay Zhangjie and Nguyen, Cong-Duy and Ng, See-Kiong and Tuan, Luu Anh},
  journal = {arXiv preprint arXiv:2406.05615},
  year    = {2024}
}
```

---

## 📑 Table of Contents

- [What's New (2025–2026 Highlights)](#-whats-new-20252026-highlights)
- [Leaderboards](#-leaderboards)
  - [Text-video retrieval](#text-video-retrieval)
  - [Video captioning](#video-captioning)
  - [Video question answering](#video-question-answering)
- [Datasets and Benchmarks](#-datasets-and-benchmarks)
- [Paper List](#-paper-list)
  - [Surveys](#surveys)
  - [Model architecture perspective](#model-architecture-perspective)
    - [Pre-transformer](#pre-transformer)
    - [Shared Transformer](#shared-transformer)
    - [Stack Transformer](#stack-transformer)
    - [Dual Transformer](#dual-transformer)
    - [LLM-augmented](#llm-augmented)
    - [Agentic and streaming Video-LLMs](#agentic-and-streaming-video-llms)
  - [Model training perspective](#model-training-perspective)
    - [Pre-training](#pre-training)
    - [Fine-tuning](#fine-tuning)
    - [Reinforcement learning and video reasoning](#reinforcement-learning-and-video-reasoning)
  - [Data perspective](#data-perspective)
    - [Manual collection](#manual-collection)
    - [Data augmentation](#data-augmentation)
    - [Manual annotation](#manual-annotation)
    - [Automatic generation](#automatic-generation)
- [Contributing](#-contributing)

---

## ✨ What's New (2025–2026 Highlights)

The video-language landscape has shifted decisively toward **large video–language models**, **long-form understanding**, and **reasoning**. Some of the most notable threads from 2025–2026:

- **Frontier Video-LLMs.** Proprietary frontier models (**Gemini 2.5 Pro / Gemini 3**, **GPT-4o**, **Claude 3.5 Sonnet**) now natively ingest hour- to multi-hour-long videos at million-token context lengths, while open-source **Qwen2.5-VL**, **InternVL3 / InternVL3.5**, **VideoLLaMA 3**, **LLaVA-Video**, **NVILA**, **Apollo**, and **Tarsier2** close much of the gap and are increasingly used as research baselines.
- **Long-form, hour-scale evaluation.** Benchmarks have moved past short clips to test models on hours of footage with referring QA, knowledge acquisition, and clue grounding (e.g., **Video-MME**, **MLVU**, **LongVideoBench**, **CG-Bench**, **Video-MMMU**, **TemporalBench**).
- **Reasoning and reinforcement learning.** Following DeepSeek-R1, a new wave of work — **Video-R1**, **VideoChat-R1**, **Video-Thinker**, **VideoP2R** — applies GRPO and rule-based rewards to imbue Video-LLMs with explicit chain-of-thought and temporal reasoning. New benchmarks (**Video-Holmes**, **VCR-Bench**, **CG-Bench-Reasoning**, **VR-Bench**) specifically target multi-step video reasoning.
- **Streaming and agentic video understanding.** **VideoLLM-online**, **Flash-VStream**, **Dispider**, and **StreamChat** move from offline clip-level reasoning to real-time, online video stream interaction, while **VideoAgent** (Stanford and PKU variants) explores tool-using LLM agents for hour-long content.

See the [LLM-augmented](#llm-augmented), [Agentic and streaming Video-LLMs](#agentic-and-streaming-video-llms), [Reinforcement learning and video reasoning](#reinforcement-learning-and-video-reasoning), and [Modern Video-LLM evaluation benchmarks](#modern-video-llm-evaluation-benchmarks) sections below for details and references.

---

## 🏆 Leaderboards

### Text-video retrieval

Results reported on the **MSRVTT** 1k-A test split (zero-shot or fine-tuned, following each paper's original protocol). Higher is better for all metrics.

| **Method** | **Architecture** | **Video Encoder** | **Text Encoder** | **R@1** | **R@5** | **R@10** |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| [VSE-LSTM (NeurIPS 2014)](https://arxiv.org/abs/1411.2539) | Pre-TF | ConvNet/OxfordNet | GloVe-LSTM | 3.8 | 12.7 | 17.1 |
| [C+LSTM+SA-FC7 (arXiv 2016)](https://arxiv.org/abs/1609.08124) | Pre-TF | VGG | GloVe-LSTM | 4.2 | 12.9 | 19.9 |
| [EITanque (arXiv 2016)](https://arxiv.org/abs/1612.06950) | Pre-TF | VGG | word2vec-LSTM | 4.7 | 16.6 | 24.1 |
| [SA-G+SA-FC7 (arXiv 2016)](https://arxiv.org/abs/1609.08124) | Pre-TF | VGG | GloVe | 3.1 | 9.0 | 13.4 |
| [CT-SAN (CVPR 2017)](https://arxiv.org/abs/1610.02947) | Pre-TF | ResNet | word2vec-LSTM | 4.4 | 16.6 | 22.3 |
| [JSFusion (ECCV 2018)](https://arxiv.org/abs/1808.02559) | Pre-TF | ResNet | GloVe-LSTM | 10.2 | 31.2 | 43.2 |
| [DeCEMBERT (NAACL 2021)](https://aclanthology.org/2021.naacl-main.193/) | Shared TF | ResNet | BERT | 17.5 | 44.3 | 58.6 |
| [VLM (ACL 2021)](https://arxiv.org/abs/2105.09996) | Shared TF | S3D | BERT | 28.1 | 55.5 | 67.4 |
| [All-in-one (CVPR 2023)](https://arxiv.org/abs/2203.07303) | Shared TF | Linear | BERT | 37.9 | 68.1 | 77.1 |
| [ActBERT (CVPR 2020)](https://arxiv.org/abs/2011.07231) | Stacked TF | Faster-RCNN | BERT | 16.3 | 42.8 | 56.9 |
| [HERO (EMNLP 2020)](https://arxiv.org/abs/2005.00200) | Stacked TF | ResNet + SlowFast | BERT | 16.8 | 43.4 | 57.7 |
| [MV-GPT (arXiv 2022)](https://arxiv.org/abs/2201.08264) | Stacked TF | ViViT | BERT | 37.3 | 65.5 | 75.1 |
| [VIOLET (CVPR 2023)](https://arxiv.org/abs/2209.01540) | Stacked TF | VS-TF | BERT | 37.2 | 64.8 | 75.8 |
| [VindLU (CVPR 2023)](https://arxiv.org/abs/2212.05051) | Stacked TF | ViT | BERT | 48.8 | 72.4 | 82.2 |
| [CLIP2TV (ICLR 2023)](https://arxiv.org/abs/2209.06430) | Dual TF | ViT | CLIP-text | 32.4 | 58.2 | 68.6 |
| [CLIP4Clip (arXiv 2021)](https://arxiv.org/abs/2104.08860) | Dual TF | ViT | CLIP-text | 44.5 | 71.4 | 81.6 |
| [CLIP-ViP (ICLR 2023)](https://arxiv.org/abs/2209.06430) | Dual TF | ViT | CLIP-text | 49.6 | 74.5 | 84.8 |
| [InternVideo2 (ECCV 2024)](https://arxiv.org/abs/2403.15377) | Dual TF | InternViT | CLIP-text | 55.9 | 78.3 | 85.1 |

### Video captioning

Results reported on **MSRVTT** test split.

| **Method** | **Architecture** | **Video Encoder** | **BLEU-4** | **METEOR** | **CIDEr** |
|:--|:--:|:--:|:--:|:--:|:--:|
| [TA (ICCV 2015)](https://arxiv.org/abs/1502.08029) | Pre-TF | 3D-CNN | 36.5 | 25.7 | – |
| [h-RNN (CVPR 2016)](https://arxiv.org/abs/1510.07712) | Pre-TF | VGG | 36.8 | 25.9 | – |
| [MFATT (arXiv 2016)](https://arxiv.org/abs/1612.00234) | Pre-TF | ResNet + C3D | 39.1 | 26.7 | – |
| [CAT-TM (arXiv 2016)](https://arxiv.org/abs/1612.00234) | Pre-TF | ResNet + C3D | 36.6 | 25.6 | – |
| [NFS-TM (arXiv 2016)](https://arxiv.org/abs/1612.00234) | Pre-TF | ResNet + C3D | 37.0 | 25.9 | – |
| [Fuse-TM (arXiv 2016)](https://arxiv.org/abs/1612.00234) | Pre-TF | ResNet + C3D | 37.5 | 25.9 | – |
| [MARN (CVPR 2019)](https://arxiv.org/abs/1905.03966) | Pre-TF | ResNet | – | – | 46.8 |
| [Res-ATT (WWW 2019)](https://link.springer.com/article/10.1007%2Fs11280-018-0531-z) | Pre-TF | ResNet | 37.0 | 26.9 | 40.7 |
| [DenseLSTM (ACMMM 2019)](https://dl.acm.org/doi/abs/10.1145/3343031.3350932) | Pre-TF | VGG | 38.1 | 27.2 | 42.8 |
| [DeCEMBERT (NAACL 2021)](https://aclanthology.org/2021.naacl-main.193/) | Stacked TF | ResNet | 45.2 | 29.7 | 52.3 |
| [UniVL (arXiv 2020)](https://arxiv.org/abs/2002.06353) | Stacked TF | S3D | 41.8 | 28.9 | 50.0 |
| [CLIP-DCD (PRCV 2022)](https://arxiv.org/abs/2111.15162) | Stacked TF | ViT | 48.2 | 30.9 | 64.8 |
| [MV-GPT (arXiv 2022)](https://arxiv.org/abs/2201.08264) | Stacked TF | ViViT | 48.9 | 38.7 | 60.0 |
| [VIOLET (CVPR 2023)](https://arxiv.org/abs/2209.01540) | Stacked TF | VS-TF | – | – | 58.0 |
| [LAVENDER (arXiv 2023)](https://arxiv.org/abs/2206.07160) | Stacked TF | VS-TF | – | – | 57.4 |
| [VLAB (arXiv 2023)](https://arxiv.org/abs/2305.13167) | Stacked TF | EVA-G | 54.6 | 33.4 | 74.9 |
| [mPLUG-2 (ICML 2023)](https://arxiv.org/abs/2302.00402) | Stacked TF | ViT | 57.8 | 34.9 | 80.3 |
| [Tarsier (arXiv 2024)](https://arxiv.org/abs/2407.00634) | LLM-Augmented | CLIP-ViT | – | – | 75.9 |

### Video question answering

Accuracy (%) on the **MSRVTT-QA** and **MSVD-QA** test splits.

| **Method** | **Architecture** | **Video Encoder** | **Text Encoder** | **MSRVTT-QA** | **MSVD-QA** |
|:--|:--:|:--:|:--:|:--:|:--:|
| [E-MN (ACMMM 2017)](https://dl.acm.org/doi/abs/10.1145/3123266.3123427) | Pre-TF | VGG + C3D | GloVe-LSTM | 30.4 | 26.7 |
| [QueST (AAAI 2020)](https://ojs.aaai.org/index.php/AAAI/article/view/6766) | Pre-TF | ResNet + C3D | GloVe-LSTM | 40.0 | – |
| [HME (CVPR 2019)](https://arxiv.org/abs/1904.04357) | Pre-TF | ResNet/VGG + C3D | GloVe-GRU | 34.6 | 36.1 |
| [HGA (AAAI 2020)](https://ojs.aaai.org/index.php/AAAI/article/view/6767) | Pre-TF | ResNet/VGG + C3D | GloVe-GRU | 33.0 | 33.7 |
| [ST-VQA (IJCV 2019)](https://link.springer.com/article/10.1007/s11263-019-01189-x) | Pre-TF | ResNet + C3D | GloVe-LSTM | 35.5 | 34.7 |
| [PGAT (ACMMM 2021)](https://dl.acm.org/doi/10.1145/3474085.3475193) | Pre-TF | Faster-RCNN | GloVe-LSTM | 38.1 | 39.0 |
| [HCRN (CVPR 2020)](https://arxiv.org/abs/2002.10698) | Pre-TF | ResNet | GloVe-LSTM | 38.6 | 41.2 |
| [All-in-one (CVPR 2023)](https://arxiv.org/abs/2203.07303) | Shared TF | Linear | BERT | 44.3 | 47.9 |
| [ClipBERT (CVPR 2021)](https://arxiv.org/abs/2102.06183) | Stacked TF | CLIP-text | BERT | 37.4 | – |
| [DeCEMBERT (NAACL 2021)](https://aclanthology.org/2021.naacl-main.193/) | Stacked TF | ResNet | BERT | 37.4 | – |
| [LAVENDER (arXiv 2022)](https://arxiv.org/abs/2206.07160) | Stacked TF | VS-TF | BERT | 45.0 | 56.6 |
| [VIOLET (CVPR 2023)](https://arxiv.org/abs/2209.01540) | Stacked TF | VS-TF | BERT | 44.5 | 54.7 |
| [VindLU (CVPR 2023)](https://arxiv.org/abs/2212.05051) | Stacked TF | ViT | BERT | 44.6 | – |
| [VGT (ECCV 2022)](https://arxiv.org/abs/2207.05342) | Dual TF | Faster-RCNN | BERT | 39.7 | – |
| [CoVGT (TPAMI 2023)](https://arxiv.org/abs/2302.13668) | Dual TF | Faster-RCNN | BERT | 40.0 | – |
| [Video-ChatGPT (arXiv 2023)](https://arxiv.org/abs/2306.05424) | LLM-Augmented | ViT | Vicuna | 49.3 | 64.9 |
| [Video-LLaMA (EMNLP 2023)](https://arxiv.org/abs/2306.02858) | LLM-Augmented | EVA-CLIP | LLaMA / Vicuna | 49.6 | 51.6 |
| [VideoChat2 (CVPR 2024)](https://arxiv.org/abs/2311.17005) | LLM-Augmented | UMT-L | Vicuna | 54.1 | 70.0 |
| [LLaMA-VID (ECCV 2024)](https://arxiv.org/abs/2311.17043) | LLM-Augmented | EVA-G | Vicuna | 58.9 | 70.0 |
| [VideoLLaMA 2 (arXiv 2024)](https://arxiv.org/abs/2406.07476) | LLM-Augmented | CLIP-L | Mistral | – | 71.7 |
| [LLaVA-Video (arXiv 2024)](https://arxiv.org/abs/2410.02713) | LLM-Augmented | SigLIP | Qwen2 | – | – |
| [Apollo-7B (CVPR 2025)](https://arxiv.org/abs/2412.10360) | LLM-Augmented | SigLIP + InternVideo2 | Qwen2 | – | – |
| [Qwen2-VL-7B (arXiv 2024)](https://arxiv.org/abs/2409.12191) | LLM-Augmented | Dynamic-ViT | Qwen2 | – | – |
| [VideoLLaMA 3 (arXiv 2025)](https://arxiv.org/abs/2501.13106) | LLM-Augmented | SigLIP-dyn | Qwen2.5 | – | – |
| [Qwen2.5-VL-72B (arXiv 2025)](https://arxiv.org/abs/2502.13923) | LLM-Augmented | Dynamic-ViT | Qwen2.5 | – | – |
| [Tarsier2-7B (arXiv 2025)](https://arxiv.org/abs/2501.07888) | LLM-Augmented | CLIP-ViT | Qwen2 | – | – |
| [Video-R1-7B (NeurIPS 2025)](https://arxiv.org/abs/2503.21776) | LLM-Augmented + RL | Qwen2.5-VL | Qwen2.5 | – | – |
| [VideoChat-R1 (NeurIPS 2025)](https://arxiv.org/abs/2504.06958) | LLM-Augmented + RL | Qwen2.5-VL | Qwen2.5 | – | – |

> 💡 The latest LLM-augmented systems (Qwen2.5-VL, LLaVA-Video, VideoLLaMA 2/3, Tarsier2) are increasingly evaluated on long-video benchmarks such as **Video-MME**, **MLVU**, **LongVideoBench**, and **MVBench** rather than MSRVTT-QA / MSVD-QA. See the table below and [Datasets and Benchmarks](#-datasets-and-benchmarks) for the modern evaluation suites.

### Long-video understanding (selected open Video-LLMs)

Accuracy (%) on the modern long-form video-LMM benchmarks. We report representative numbers from each paper; rigorous comparison should consult original protocols (frame count, resolution, prompt). "—" indicates the model did not officially report on that benchmark.

| **Method** | **Backbone LLM** | **Video-MME (wo subs)** | **MLVU** | **LongVideoBench** | **MVBench** |
|:--|:--:|:--:|:--:|:--:|:--:|
| [Video-LLaVA (EMNLP 2024)](https://arxiv.org/abs/2311.10122) | Vicuna-7B | 39.9 | 47.3 | 39.1 | 41.0 |
| [VideoChat2 (CVPR 2024)](https://arxiv.org/abs/2311.17005) | Vicuna-7B | 39.5 | 47.9 | 39.3 | 51.1 |
| [LLaVA-NeXT-Video (2024)](https://llava-vl.github.io/blog/2024-04-30-llava-next-video/) | Qwen2-7B | 46.5 | – | 43.5 | 46.5 |
| [LongVA-7B (arXiv 2024)](https://arxiv.org/abs/2406.16852) | Qwen2-7B | 52.6 | 56.3 | – | – |
| [VideoLLaMA 2-7B (arXiv 2024)](https://arxiv.org/abs/2406.07476) | Mistral-7B | 47.9 | 48.5 | – | 54.6 |
| [LLaVA-Video-7B (arXiv 2024)](https://arxiv.org/abs/2410.02713) | Qwen2-7B | 63.3 | 70.8 | 58.2 | 58.6 |
| [Apollo-3B (CVPR 2025)](https://arxiv.org/abs/2412.10360) | Qwen2-2.7B | 58.4 | 68.7 | 55.1 | – |
| [Apollo-7B (CVPR 2025)](https://arxiv.org/abs/2412.10360) | Qwen2-7B | 61.2 | 70.9 | 58.5 | – |
| [VideoLLaMA 3-7B (arXiv 2025)](https://arxiv.org/abs/2501.13106) | Qwen2.5-7B | 66.2 | 73.0 | 59.8 | 69.7 |
| [Tarsier2-7B (arXiv 2025)](https://arxiv.org/abs/2501.07888) | Qwen2-7B | 64.5 | – | – | 67.6 |
| [InternVL3-8B (2025)](https://internvl.github.io/blog/2025-08-26-InternVL-3.5/) | Qwen2.5-7B | 66.3 | 71.4 | 58.8 | 70.3 |
| [Qwen2.5-VL-7B (arXiv 2025)](https://arxiv.org/abs/2502.13923) | Qwen2.5-7B | 65.1 | 70.2 | 56.0 | 69.6 |
| [Qwen2.5-VL-72B (arXiv 2025)](https://arxiv.org/abs/2502.13923) | Qwen2.5-72B | 73.3 | 74.6 | 60.7 | 70.4 |
| [Video-R1-7B (NeurIPS 2025)](https://arxiv.org/abs/2503.21776) | Qwen2.5-VL-7B | 59.7 | – | – | 63.9 |
| [VideoChat-R1 (NeurIPS 2025)](https://arxiv.org/abs/2504.06958) | Qwen2.5-VL-7B | 66.0 | – | – | 70.6 |
| [Gemini 2.5 Pro (2025)](https://developers.googleblog.com/en/gemini-2-5-video-understanding/) | proprietary | 84.7 | – | 66.4 | – |

---

## 📚 Datasets and Benchmarks

**Task abbreviations:** `TVR` = text-video retrieval · `VC` = video captioning · `VideoQA` = video question answering · `VMR` = video moment retrieval · `AL` = action localization · `AR` = action recognition · `AS` = action segmentation · `VG` = video grounding · `PT` = pre-training.

### Classic video-language datasets

| **Dataset** | **Links** | **Video Source** | **Annotation** | **Tasks** | **#Videos/Scenes** |
|:--|:--|:--:|:--:|:--:|:--:|
| `MSVD` | [Paper](https://aclanthology.org/P11-1020/) · [Data](https://www.cs.utexas.edu/users/ml/clamp/videoDescription/) | YouTube | Manual | TVR, VC, VideoQA | 1.9K |
| `MSRVTT` | [Paper](https://ieeexplore.ieee.org/document/7780940) · [Data](https://github.com/WingsBrokenAngel/MSR-VTT-DataCleaning) | Web | Manual | TVR, VC, VideoQA | 7.2K |
| `ActivityNet` | [Paper](https://ieeexplore.ieee.org/document/7298698) · [Data](http://activity-net.org/) | YouTube | Manual | AL, TVR, VC, VMR | 5.8K |
| `DiDeMo` | [Paper](https://arxiv.org/abs/1708.01641) · [Data](https://github.com/lisaanne/localizingmoments) | YFCC100M | Manual | TVR | 11K |
| `LSMDC` | [Paper](https://arxiv.org/abs/1501.02530) · [Data](https://sites.google.com/site/describingmovies) | Movies | Manual | TVR | 72 movies |
| `VaTeX` | [Paper](https://arxiv.org/abs/1904.03493) · [Data](https://eric-xw.github.io/vatex-website/about.html) | Kinetics-600 | Manual | TVR, VC | 41K |
| `YouCook2` | [Paper](https://arxiv.org/abs/1805.02834) · [Data](http://youcook2.eecs.umich.edu/) | YouTube | Manual | TVR, VC | 2K |
| `Charades` | [Paper](https://arxiv.org/abs/1705.02101) · [Data](https://prior.allenai.org/projects/charades) | Crowd-collected | Manual | AR, VMR, VideoQA | 10K |
| `How2` | [Paper](https://arxiv.org/abs/1811.00347) · [Data](https://github.com/srvk/how2-dataset) | YouTube | Auto | VC | 13.2K |

### Question answering and reasoning

| **Dataset** | **Links** | **Source** | **Annotation** | **Tasks** | **#Videos/Scenes** |
|:--|:--|:--:|:--:|:--:|:--:|
| `TGIF-QA` | [Paper](https://arxiv.org/abs/1704.04497) · [Data](https://github.com/YunseokJANG/tgif-qa) | TGIFs | Manual | VideoQA | 71K |
| `TGIF-QA-R` | [Paper](https://dl.acm.org/doi/10.1145/3474085.3475193) · [Data](https://github.com/PengLiang-cn/PGAT) | TGIF-QA | Manual, Auto | VideoQA | 71K |
| `FIBER` | [Paper](https://arxiv.org/abs/2104.04182) · [Data](https://github.com/MichiganNLP/video-fill-in-the-blank) | VaTeX | Manual | VC, VideoQA | 28K |
| `WildQA` | [Paper](https://arxiv.org/abs/2209.06650) · [Data](https://github.com/MichiganNLP/In-the-wild-QA) | YouTube | Manual | VideoQA | 0.4K |
| `NExT-QA` | [Paper](https://arxiv.org/abs/2105.08276) · [Data](https://github.com/doc-doc/NExT-QA) | VidOR | Manual | VideoQA | 5.4K |
| `CausalVid-QA` | [Paper](https://arxiv.org/abs/2205.14895) · [Data](https://github.com/bcmi/Causal-VidQA) | Kinetics-700 | Manual | VideoQA | 26K |
| `How2QA` | [Paper](https://arxiv.org/abs/2005.00200) · [Data](https://github.com/linjieli222/HERO) | HowTo100M | Manual | VideoQA | 22K |
| `TVQA` | [Paper](https://arxiv.org/abs/1809.01696) · [Data](https://tvqa.cs.unc.edu/) | TV shows | Manual | VideoQA | 22K |
| `Ego-QA` | [Paper](https://aclanthology.org/2024.emnlp-main.400/) · [Data](https://huggingface.co/datasets/thongnguyen5999/egoqa) | Egocentric | Manual | VideoQA | 18.5K |
| `MAD-QA` | [Paper](https://aclanthology.org/2024.emnlp-main.400/) · [Data](https://huggingface.co/datasets/thongnguyen5999/madqa) | Movies | Manual | VideoQA | 19K |

### Localization, grounding, and highlights

| **Dataset** | **Links** | **Source** | **Annotation** | **Tasks** | **#Videos/Scenes** |
|:--|:--|:--:|:--:|:--:|:--:|
| `TVR` | [Paper](https://arxiv.org/abs/2001.09099) · [Data](https://github.com/jayleicn/TVRetrieval) | TVQA | Manual | VMR | 22K |
| `How2R` | [Paper](https://arxiv.org/abs/2005.00200) · [Data](https://github.com/linjieli222/HERO) | HowTo100M | Manual | VMR | 22K |
| `TACoS` | [Paper](https://aclanthology.org/Q13-1003/) · [Data](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/vision-and-language/tacos-multi-level-corpus) | MPII Composites | Manual | VMR | 0.1K |
| `YouTube Highlights` | [Paper](https://link.springer.com/chapter/10.1007/978-3-319-10590-1_51) · [Data](https://github.com/TencentARC/UMT) | YouTube | Manual | VMR | 0.6K |
| `QVHighlights` | [Paper](https://arxiv.org/abs/2107.09609) · [Data](https://github.com/jayleicn/moment_detr) | YouTube vlogs | Manual | VMR | 10K |
| `TVSum` | [Paper](https://openaccess.thecvf.com/content_cvpr_2015/html/Song_TVSum_Summarizing_Web_2015_CVPR_paper.html) · [Data](https://people.csail.mit.edu/yalesong/tvsum/) | YouTube | Manual | VMR | 50 |
| `ViTT` | [Paper](https://arxiv.org/abs/2011.11760) · [Data](https://github.com/google-research-datasets/Video-Timeline-Tags-ViTT) | YouTube-8M | Manual | VMR | 5.8K |
| `VidChapters-7M` | [Paper](https://arxiv.org/abs/2309.13952) · [Data](https://github.com/antoyang/VidChapters) | YT-Temporal-180M | Auto | VC, VMR | 817K |

### Action recognition

| **Dataset** | **Links** | **Source** | **Annotation** | **Tasks** | **#Videos/Scenes** |
|:--|:--|:--:|:--:|:--:|:--:|
| `HMDB-51` | [Paper](https://ieeexplore.ieee.org/document/6126543) · [Data](https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/) | Web | Manual | TVR, AR | 6.8K |
| `Kinetics-400` | [Paper](https://arxiv.org/abs/1705.06950) · [Data](https://github.com/cvdfoundation/kinetics-dataset) | YouTube | Manual | AR | 306K |
| `Kinetics-600` | [Paper](https://arxiv.org/abs/1808.01340) · [Data](https://github.com/cvdfoundation/kinetics-dataset) | Kinetics-400 | Manual | AR, VG | 480K |
| `Kinetics-700` | [Paper](https://arxiv.org/abs/1907.06987) · [Data](https://github.com/cvdfoundation/kinetics-dataset) | Kinetics-600 | Manual | AR | 650K |
| `Moments in Time` | [Paper](https://arxiv.org/abs/1801.03150) · [Data](http://moments.csail.mit.edu/) | Web | Manual | AR | 1M |
| `SSV1` | [Paper](https://arxiv.org/abs/1706.04261) · [Data](https://github.com/open-mmlab/mmaction2/blob/main/tools/data/sthv1/README.md) | Crowd | Manual | AR | 108K |
| `SSV2` | [Paper](https://arxiv.org/abs/1706.04261) · [Data](https://github.com/open-mmlab/mmaction2/blob/main/tools/data/sthv2/README.md) | Crowd | Manual | AR | 221K |
| `EK-100` | [Paper](https://arxiv.org/abs/2006.13256) · [Data](https://epic-kitchens.github.io/2023) | Egocentric | Manual | AR, AL | 7K |
| `COIN` | [Paper](https://arxiv.org/abs/1903.02874) · [Data](https://coin-dataset.github.io/) | YouTube | Manual | AS | 12K |
| `CrossTask` | [Paper](https://arxiv.org/abs/1903.08225) · [Data](https://github.com/DmZhukov/CrossTask) | YouTube | Manual | AR | 4.7K |

### Large-scale pre-training corpora

| **Dataset** | **Links** | **Source** | **Annotation** | **Tasks** | **#Videos/Scenes** |
|:--|:--|:--:|:--:|:--:|:--:|
| `HowTo100M` | [Paper](https://arxiv.org/abs/1906.03327) · [Data](https://www.di.ens.fr/willow/research/howto100m/) | YouTube | Auto | PT | 1.2M |
| `HD-VILA-100M` | [Paper](https://arxiv.org/abs/2111.10337) · [Data](https://github.com/microsoft/XPretrain/blob/main/hd-vila-100m/README.md) | YouTube | Auto | PT | 3.3M |
| `YT-Temporal-180M` | [Paper](https://arxiv.org/abs/2106.02636) · [Data](https://huggingface.co/datasets/HuggingFaceM4/yttemporal180m) | YouTube | Auto | PT | 6M |
| `VideoCC3M` | [Paper](https://arxiv.org/abs/2204.00679) · [Data](https://github.com/google-research-datasets/videoCC-data) | Web | Auto | PT | 6.3M |
| `WebVid-10M` | [Paper](https://arxiv.org/abs/2104.00650) · [Data](https://github.com/m-bain/webvid) | Web | Auto | PT | 10.7M |
| `Alivol-10M` | [Paper](https://arxiv.org/abs/2104.09411) | E-commerce | Auto | PT | 10M |
| `WTS70M` | [Paper](https://arxiv.org/abs/2007.14937) | YouTube | Auto | PT | 70M |
| `InternVid` | [Paper](https://arxiv.org/abs/2307.06942) · [Data](https://huggingface.co/datasets/OpenGVLab/InternVid) | YouTube | Auto | PT | 7.1M |
| `Panda-70M` | [Paper](https://arxiv.org/abs/2402.19479) · [Data](https://github.com/snap-research/Panda-70M) | HD-VILA-100M | Auto (multi-teacher) | PT | 70M |
| `ShareGPT4Video` | [Paper](https://arxiv.org/abs/2406.04325) · [Data](https://sharegpt4video.github.io/) | Mixed sources | Auto (GPT-4V) | PT, VC | 4.8M |

### Modern Video-LLM evaluation benchmarks

The shift toward general-purpose video-language models has produced a new wave of benchmarks emphasizing **long-form**, **temporally rich**, **knowledge-grounded**, and **reasoning-oriented** evaluation.

| **Benchmark** | **Links** | **Source** | **Tasks** | **Notes** |
|:--|:--|:--:|:--:|:--|
| `MVBench` | [Paper](https://arxiv.org/abs/2311.17005) · [Data](https://github.com/OpenGVLab/Ask-Anything) | Mixed | VideoQA | 20 temporal-reasoning tasks, 4K QAs (short clips) |
| `EgoSchema` | [Paper](https://arxiv.org/abs/2308.09126) · [Data](https://github.com/egoschema/EgoSchema) | Ego4D | VideoQA | 5K MCQs over 3-min egocentric videos |
| `Perception Test` | [Paper](https://arxiv.org/abs/2305.13786) · [Data](https://github.com/google-deepmind/perception_test) | Crowd | VideoQA, VMR, AR | Probes memory, abstraction, physics, semantics |
| `Video-MME` | [Paper](https://arxiv.org/abs/2405.21075) · [Data](https://video-mme.github.io/) | YouTube | VideoQA | 900 videos / 2.7K MCQs across short, medium, long |
| `MMBench-Video` | [Paper](https://arxiv.org/abs/2406.14515) · [Data](https://mmbench-video.github.io/) | YouTube | VideoQA | Long-form free-form QA, human-annotated taxonomy |
| `MLVU` | [Paper](https://arxiv.org/abs/2406.04264) · [Data](https://github.com/JUNJIE99/MLVU) | Mixed genres | VideoQA | 1.7K videos (3 min – 2 h), multi-task, multi-level |
| `LongVideoBench` | [Paper](https://arxiv.org/abs/2407.15754) · [Data](https://longvideobench.github.io/) | Web | VideoQA | Long-context interleaved video-language, referring QA |
| `VideoVista` | [Paper](https://arxiv.org/abs/2406.11303) · [Data](https://videovista.github.io/) | 894 videos | VideoQA | 25K QAs across diverse domains and reasoning types |
| `CinePile` | [Paper](https://arxiv.org/abs/2405.08813) · [Data](https://huggingface.co/datasets/tomg-group-umd/cinepile) | Movies | VideoQA | 9.4K videos, 303K QAs for cinematic understanding |
| `TempCompass` | [Paper](https://arxiv.org/abs/2403.00476) · [Data](https://github.com/llyx97/TempCompass) | Mixed | VideoQA | Focused on fine-grained temporal perception |
| `TemporalBench` | [Paper](https://arxiv.org/abs/2410.10818) · [Data](https://huggingface.co/datasets/microsoft/TemporalBench) | Mixed | VideoQA | Fine-grained temporal understanding, dense action annotations |
| `CG-Bench` | [Paper](https://arxiv.org/abs/2412.12075) · [Data](https://cg-bench.github.io/leaderboard/) | Long videos | VideoQA | 1.2K videos, 12K QAs with clue-grounded evaluation |
| `Video-MMMU` | [Paper](https://arxiv.org/abs/2501.13826) · [Data](https://videommmu.github.io/) | Lecture videos | VideoQA | 300 expert videos, knowledge-acquisition Δ metric |
| `ApolloBench` | [Paper](https://arxiv.org/abs/2412.10360) · [Data](https://github.com/Apollo-LMMs/Apollo) | Curated mixed | VideoQA | 41× faster than Video-MME, perception-focused |
| `OVBench` | [Paper](https://arxiv.org/abs/2501.00584) · [Data](https://videochat-online.github.io/) | Streaming | Online VideoQA | Online/streaming evaluation across temporal scales |
| `StreamBench` | [Paper](https://openreview.net/forum?id=JbPb6RieNC) | Streaming | Streaming dialogue | Real-time multi-turn streaming video reasoning |
| `Video-Holmes` | [Paper](https://arxiv.org/abs/2505.14422) | Movies/TV | Video reasoning | Multi-step deductive reasoning over clips |
| `VCR-Bench` | [Paper](https://arxiv.org/abs/2504.07956) | Mixed | Video CoT reasoning | Comprehensive video chain-of-thought benchmark |
| `VR-Bench` | [Paper](https://arxiv.org/abs/2506.10857) | Mixed | Video reasoning | Probes spatiotemporal reasoning with verifier |
| `MMDuet / MT-Video-Bench` | [Paper](https://arxiv.org/abs/2510.17722) | Mixed | Multi-turn VideoQA | Holistic eval of multi-turn video dialogue |
| `GameplayQA` | [Paper](https://arxiv.org/abs/2603.24329) · [Data](https://huggingface.co/datasets/wangyz1999/GameplayQA) | 3D games | VideoQA | 2.4K MCQs on gameplay from 9 games, some with synchronized multi-POV clips |

---

## 📖 Paper List

### Surveys

1. **Transformer-based video-language pre-training** `arXiv 2021` [[Paper]](https://arxiv.org/abs/2109.09920)
2. **Self-supervised learning for videos: A survey** `ACM Computing Surveys 2022` [[Paper]](https://arxiv.org/abs/2207.00419) [[Code]](https://github.com/Maddy12/SSL4VideoSurvey)
3. **Video question answering: Datasets, algorithms and challenges** `EMNLP 2022` [[Paper]](https://arxiv.org/abs/2203.01225) [[Code]](https://github.com/vru-next/videoqa)
4. **Deep learning for video-text retrieval: a review** `IJMIR 2023` [[Paper]](https://arxiv.org/abs/2302.12552)
5. **A review of deep learning for video captioning** `arXiv 2023` [[Paper]](https://arxiv.org/abs/2304.11431)
6. **Video question answering: a survey of models and datasets** `Mobile Networks and Applications 2021` [[Paper]](https://dl.acm.org/doi/abs/10.1007/s11036-020-01730-0)
7. **Video understanding with large language models: A survey** `TPAMI 2025` [[Paper]](https://arxiv.org/abs/2312.17432) [[Code]](https://github.com/yunlong10/Awesome-LLMs-for-Video-Understanding)
8. **A survey on multimodal large language models** `arXiv 2024` [[Paper]](https://arxiv.org/abs/2306.13549) [[Code]](https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models)
9. **A survey on visual understanding multimodal large language models** `OpenReview 2025` [[Paper]](https://openreview.net/forum?id=iGXyxgGTnR)
10. **VideoLLM benchmarks and evaluation: A survey** `arXiv 2025` [[Paper]](https://arxiv.org/abs/2505.03829)
11. **Vision language models: A survey of 26K papers (CVPR, ICLR, NeurIPS 2023–2025)** `arXiv 2025` [[Paper]](https://arxiv.org/abs/2510.09586)
12. **A survey of multimodal models on language and vision: A unified modeling perspective** `DMML 2025` [[Paper]](https://www.sciltp.com/journals/dmml/articles/2510001963)

### Model architecture perspective

#### Pre-transformer

1. Unifying visual-semantic embeddings with multimodal neural language models `NeurIPS 2014` [[Paper]](https://arxiv.org/abs/1411.2539)
2. Describing videos by exploiting temporal structure `ICCV 2015` [[Paper]](https://arxiv.org/abs/1502.08029) [[Code]](https://github.com/yaoli/arctic-capgen-vid)
3. Video paragraph captioning using hierarchical recurrent neural networks `CVPR 2016` [[Paper]](https://arxiv.org/abs/1510.07712)
4. Convolutional two-stream network fusion for video action recognition `CVPR 2016` [[Paper]](https://arxiv.org/abs/1604.06573) [[Code]](https://github.com/feichtenhofer/twostreamfusion)
5. Learning language-visual embedding for movie understanding with natural language `arXiv 2016` [[Paper]](https://arxiv.org/abs/1609.08124)
6. Temporal tessellation for video annotation and summarization `arXiv 2016` [[Paper]](https://arxiv.org/abs/1612.06950) [[Code]](https://github.com/dot27/temporal-tessellation)
7. Video captioning with multi-faceted attention `arXiv 2016` [[Paper]](https://arxiv.org/abs/1612.00234)
8. End-to-end concept word detection for video captioning, retrieval, and question answering `CVPR 2017` [[Paper]](https://arxiv.org/abs/1610.02947)
9. Video question answering via attribute-augmented attention network learning `SIGIR 2017` [[Paper]](https://arxiv.org/abs/1707.06355)
10. Hierarchical boundary-aware neural encoder for video captioning `CVPR 2017` [[Paper]](https://arxiv.org/abs/1611.09312)
11. Localizing moments in video with natural language `ICCV 2017` [[Paper]](https://arxiv.org/abs/1708.01641)
12. TALL: Temporal activity localization via language query `ICCV 2017` [[Paper]](https://arxiv.org/abs/1705.02101) [[Code]](https://github.com/jiyanggao/TALL)
13. Leveraging video descriptions to learn video question answering `AAAI 2017` [[Paper]](https://arxiv.org/abs/1611.04021)
14. Tensor-train recurrent neural networks for video classification `arXiv 2017` [[Paper]](https://arxiv.org/abs/1707.01786) [[Code]](https://github.com/Tuyki/TT_RNN)
15. Two-stream RNN/CNN for action recognition in 3D videos `IROS 2017` [[Paper]](https://arxiv.org/abs/1703.09783)
16. ConvNet architecture search for spatiotemporal feature learning `arXiv 2017` [[Paper]](https://arxiv.org/abs/1708.05038)
17. A joint sequence fusion model for video question answering and retrieval `ECCV 2018` [[Paper]](https://arxiv.org/abs/1808.02559)

#### Shared Transformer

1. Less is more: ClipBERT for video-and-language learning via sparse sampling `CVPR 2021` [[Paper]](https://arxiv.org/abs/2102.06183) [[Code]](https://github.com/jayleicn/ClipBERT)
2. VATT: Transformers for multimodal self-supervised learning from raw video, audio and text `NeurIPS 2021` [[Paper]](https://arxiv.org/abs/2104.11178) [[Code]](https://github.com/google-research/google-research/tree/master/vatt)
3. VIOLET: End-to-end video-language transformers with masked visual-token modeling `arXiv 2021` [[Paper]](https://arxiv.org/abs/2111.12681) [[Code]](https://github.com/tsujuifu/pytorch_violet)
4. LAVENDER: Unifying video-language understanding as masked language modeling `arXiv 2022` [[Paper]](https://arxiv.org/abs/2206.07160) [[Code]](https://github.com/microsoft/lavender)
5. All in one: Exploring unified video-language pre-training `CVPR 2023` [[Paper]](https://arxiv.org/abs/2203.07303) [[Code]](https://github.com/showlab/all-in-one)
6. An empirical study of end-to-end video-language transformers with masked visual modeling `CVPR 2023` [[Paper]](https://arxiv.org/abs/2209.01540) [[Code]](https://github.com/tsujuifu/pytorch_empirical-mvm)
7. VindLU: A recipe for effective video-and-language pre-training `CVPR 2023` [[Paper]](https://arxiv.org/abs/2212.05051) [[Code]](https://github.com/klauscc/vindlu)

#### Stack Transformer

1. HERO: Hierarchical encoder for video+language omni-representation pre-training `EMNLP 2020` [[Paper]](https://arxiv.org/abs/2005.00200) [[Code]](https://github.com/linjieli222/HERO)
2. UniVL: A unified video and language pre-training model for multimodal understanding and generation `arXiv 2020` [[Paper]](https://arxiv.org/abs/2002.06353) [[Code]](https://github.com/microsoft/UniVL)
3. End-to-end generative pre-training for multimodal video captioning (MV-GPT) `arXiv 2022` [[Paper]](https://arxiv.org/abs/2201.08264)
4. CLIP meets video captioning: Concept-aware representation learning does matter `PRCV 2022` [[Paper]](https://arxiv.org/abs/2111.15162) [[Code]](https://github.com/yangbang18/CLIP-Captioner)
5. mPLUG-2: A modularized multimodal foundation model across text, image and video `ICML 2023` [[Paper]](https://arxiv.org/abs/2302.00402) [[Code]](https://github.com/alibaba/AliceMind)
6. VLAB: Enhancing video-language pre-training by feature adapting and blending `arXiv 2023` [[Paper]](https://arxiv.org/abs/2305.13167)

#### Dual Transformer

1. Frozen in time: A joint video and image encoder for end-to-end retrieval `ICCV 2021` [[Paper]](https://arxiv.org/abs/2104.00650) [[Code]](https://github.com/m-bain/frozen-in-time)
2. CLIP4Clip: An empirical study of CLIP for end-to-end video clip retrieval and captioning `arXiv 2021` [[Paper]](https://arxiv.org/abs/2104.08860) [[Code]](https://github.com/ArrowLuo/CLIP4Clip)
3. VideoCLIP: Contrastive pre-training for zero-shot video-text understanding `EMNLP 2021` [[Paper]](https://arxiv.org/abs/2109.14084) [[Code]](https://github.com/facebookresearch/fairseq/blob/main/examples/MMPT/README.md)
4. ECLIPSE: Efficient long-range video retrieval using sight and sound `ECCV 2022` [[Paper]](https://arxiv.org/abs/2204.02874) [[Code]](https://github.com/GenjiB/ECLIPSE)
5. A CLIP-Hitchhiker's guide to long video retrieval `arXiv 2022` [[Paper]](https://arxiv.org/abs/2205.08508) [[Code]](https://github.com/m-bain/clip-hitchhiker)
6. Video graph transformer for video question answering (VGT) `ECCV 2022` [[Paper]](https://arxiv.org/abs/2207.05342) [[Code]](https://github.com/sail-sg/vgt)
7. CLIP-ViP: Adapting pre-trained image-text model to video-language representation alignment `ICLR 2023` [[Paper]](https://arxiv.org/abs/2209.06430) [[Code]](https://github.com/microsoft/xpretrain)
8. Contrastive video question answering via video graph transformer (CoVGT) `TPAMI 2023` [[Paper]](https://arxiv.org/abs/2302.13668) [[Code]](https://github.com/doc-doc/covgt)
9. InternVideo2: Scaling foundation models for multimodal video understanding `ECCV 2024` [[Paper]](https://arxiv.org/abs/2403.15377) [[Code]](https://github.com/OpenGVLab/InternVideo)

#### LLM-augmented

1. VideoChat: Chat-centric video understanding `arXiv 2023` [[Paper]](https://arxiv.org/abs/2305.06355) [[Code]](https://github.com/opengvlab/ask-anything)
2. VideoLLM: Modeling video sequence with large language models `arXiv 2023` [[Paper]](https://arxiv.org/abs/2305.13292) [[Code]](https://github.com/cg1177/videollm)
3. Video-ChatGPT: Towards detailed video understanding via large vision and language models `ACL 2024` [[Paper]](https://arxiv.org/abs/2306.05424) [[Code]](https://github.com/mbzuai-oryx/Video-ChatGPT)
4. Video-LLaMA: An instruction-tuned audio-visual language model for video understanding `EMNLP 2023` [[Paper]](https://arxiv.org/abs/2306.02858) [[Code]](https://github.com/damo-nlp-sg/video-llama)
5. Retrieving-to-answer: Zero-shot video question answering with frozen large language models `arXiv 2023` [[Paper]](https://arxiv.org/abs/2306.11732)
6. MVBench: A comprehensive multi-modal video understanding benchmark (VideoChat2) `CVPR 2024` [[Paper]](https://arxiv.org/abs/2311.17005) [[Code]](https://github.com/OpenGVLab/Ask-Anything)
7. Video-LLaVA: Learning united visual representation by alignment before projection `EMNLP 2024` [[Paper]](https://arxiv.org/abs/2311.10122) [[Code]](https://github.com/PKU-YuanGroup/Video-LLaVA)
8. LLaMA-VID: An image is worth 2 tokens in large language models `ECCV 2024` [[Paper]](https://arxiv.org/abs/2311.17043) [[Code]](https://github.com/dvlab-research/llama-vid)
9. MovieChat: From dense token to sparse memory for long video understanding `CVPR 2024` [[Paper]](https://arxiv.org/abs/2307.16449) [[Code]](https://github.com/rese1f/MovieChat)
10. LongVA: Long context transfer from language to vision `arXiv 2024` [[Paper]](https://arxiv.org/abs/2406.16852) [[Code]](https://github.com/EvolvingLMMs-Lab/LongVA)
11. VideoLLaMA 2: Advancing spatial-temporal modeling and audio understanding in Video-LLMs `arXiv 2024` [[Paper]](https://arxiv.org/abs/2406.07476) [[Code]](https://github.com/DAMO-NLP-SG/VideoLLaMA2)
12. Tarsier: Recipes for training and evaluating large video description models `arXiv 2024` [[Paper]](https://arxiv.org/abs/2407.00634) [[Code]](https://github.com/bytedance/tarsier)
13. LLaVA-Video: Video instruction tuning with synthetic data `arXiv 2024` [[Paper]](https://arxiv.org/abs/2410.02713) [[Code]](https://github.com/LLaVA-VL/LLaVA-NeXT)
14. LongVU: Spatiotemporal adaptive compression for long video-language understanding `arXiv 2024` [[Paper]](https://arxiv.org/abs/2410.17434) [[Code]](https://github.com/Vision-CAIR/LongVU)
15. Qwen2-VL: Enhancing vision-language model's perception of the world at any resolution `arXiv 2024` [[Paper]](https://arxiv.org/abs/2409.12191) [[Code]](https://github.com/QwenLM/Qwen2-VL)
16. NVILA: Efficient frontier visual-language models `arXiv 2024` [[Paper]](https://arxiv.org/abs/2412.04468) [[Code]](https://github.com/NVlabs/VILA)
17. Aria: An open multimodal native mixture-of-experts model `arXiv 2024` [[Paper]](https://arxiv.org/abs/2410.05993) [[Code]](https://github.com/rhymes-ai/Aria)
18. Apollo: An exploration of video understanding in large multimodal models `CVPR 2025` [[Paper]](https://arxiv.org/abs/2412.10360) [[Code]](https://github.com/Apollo-LMMs/Apollo)
19. VideoLLaMA 3: Frontier multimodal foundation models for image and video understanding `arXiv 2025` [[Paper]](https://arxiv.org/abs/2501.13106) [[Code]](https://github.com/DAMO-NLP-SG/VideoLLaMA3)
20. Tarsier2: Advancing large vision-language models from detailed video description to comprehensive video understanding `arXiv 2025` [[Paper]](https://arxiv.org/abs/2501.07888) [[Code]](https://github.com/bytedance/tarsier)
21. Qwen2.5-VL Technical Report `arXiv 2025` [[Paper]](https://arxiv.org/abs/2502.13923) [[Code]](https://github.com/QwenLM/Qwen2.5-VL)
22. BOLT: Boost large vision-language model without training for long-form video understanding `CVPR 2025` [[Paper]](https://arxiv.org/abs/2503.21483) [[Code]](https://github.com/sming256/BOLT)
23. InternVL3.5: Advancing open-source multimodal models with cascade RL and visual resolution routing `arXiv 2025` [[Paper]](https://arxiv.org/abs/2508.18265) [[Code]](https://github.com/OpenGVLab/InternVL)
24. Temporal-oriented recipe for transferring large vision-language model to video understanding `arXiv 2025` [[Paper]](https://arxiv.org/abs/2505.12605)
25. Video Panels for long video understanding `arXiv 2025` [[Paper]](https://arxiv.org/abs/2509.23724)
26. BLIP3-o: A family of fully open unified multimodal models `arXiv 2025` [[Paper]](https://arxiv.org/abs/2505.09568) [[Code]](https://github.com/salesforce/BLIP3o)
27. VideoP2R: Video understanding from perception to reasoning `arXiv 2025` [[Paper]](https://arxiv.org/abs/2511.11113)

#### Agentic and streaming Video-LLMs

1. VideoLLM-online: Online video large language model for streaming video `CVPR 2024` [[Paper]](https://arxiv.org/abs/2406.11816) [[Code]](https://github.com/showlab/videollm-online)
2. VideoAgent (Stanford): Long-form video understanding with large language model as agent `ECCV 2024` [[Paper]](https://arxiv.org/abs/2403.10517) [[Code]](https://github.com/wxh1996/VideoAgent)
3. VideoAgent (PKU): A memory-augmented multimodal agent for video understanding `ECCV 2024` [[Paper]](https://arxiv.org/abs/2403.11481) [[Code]](https://videoagent.github.io/)
4. Flash-VStream: Memory-based real-time understanding for long video streams `ICCV 2025` [[Paper]](https://arxiv.org/abs/2406.08085) [[Code]](https://github.com/IVGSZ/Flash-VStream)
5. Dispider: Enabling video LLMs with active real-time interaction via disentangled perception, decision, and reaction `arXiv 2025` [[Paper]](https://arxiv.org/abs/2501.03218) [[Code]](https://github.com/Mark12Ding/Dispider)
6. VideoChat-Online & OVBench: Online video understanding benchmark and model `arXiv 2025` [[Paper]](https://arxiv.org/abs/2501.00584) [[Code]](https://videochat-online.github.io/)
7. StreamChat: Streaming video understanding and multi-round interaction with memory-enhanced knowledge `ICLR 2025` [[Paper]](https://openreview.net/forum?id=JbPb6RieNC)
8. StreamAgent: Towards anticipatory agents for streaming video understanding `arXiv 2025` [[Paper]](https://arxiv.org/abs/2508.01875)
9. video-SALMONN S: Streaming audio-visual LLMs beyond length limits via memory `arXiv 2025` [[Paper]](https://arxiv.org/abs/2510.11129)
10. Video-Thinker: Sparking "thinking with videos" via reinforcement learning `arXiv 2025` [[Paper]](https://arxiv.org/abs/2510.23473)

### Model training perspective

#### Pre-training

1. VideoBERT: A joint model for video and language representation learning `ICCV 2019` [[Paper]](https://arxiv.org/abs/1904.01766) [[Code]](https://github.com/ammesatyajit/VideoBERT)
2. Learning video representations using contrastive bidirectional transformer `arXiv 2019` [[Paper]](https://arxiv.org/abs/1906.05743)
3. ActBERT: Learning global-local video-text representations `CVPR 2020` [[Paper]](https://arxiv.org/abs/2011.07231) [[Code]](https://github.com/PaddlePaddle/PaddleVideo/blob/develop/docs/en/model_zoo/multimodal/actbert.md)
4. CLIP2TV: Align, match and distill for video-text retrieval `arXiv 2021` [[Paper]](https://arxiv.org/abs/2111.05610)
5. Understanding Chinese video and language via contrastive multimodal pre-training `arXiv 2021` [[Paper]](https://arxiv.org/abs/2104.09411)
6. DeCEMBERT: Learning from noisy instructional videos via dense captions and entropy minimization `NAACL 2021` [[Paper]](https://aclanthology.org/2021.naacl-main.193/) [[Code]](https://github.com/zinengtang/decembert)
7. MERLOT: Multimodal neural script knowledge models `NeurIPS 2021` [[Paper]](https://arxiv.org/abs/2106.02636) [[Code]](https://github.com/rowanz/merlot)
8. Revealing single frame bias for video-and-language learning `arXiv 2022` [[Paper]](https://arxiv.org/abs/2206.03428) [[Code]](https://github.com/jayleicn/singularity)
9. VAST: A vision-audio-subtitle-text omni-modality foundation model and dataset `NeurIPS 2023` [[Paper]](https://arxiv.org/abs/2305.18500) [[Code]](https://github.com/TXH-mercury/VAST)
10. VideoPrism: A foundational visual encoder for video understanding `ICML 2024` [[Paper]](https://arxiv.org/abs/2402.13217)
11. LanguageBind: Extending video-language pretraining to N-modality by language-based semantic alignment `ICLR 2024` [[Paper]](https://arxiv.org/abs/2310.01852) [[Code]](https://github.com/PKU-YuanGroup/LanguageBind)

#### Fine-tuning

1. Multilevel language and vision integration for text-to-clip retrieval `AAAI 2019` [[Paper]](https://arxiv.org/abs/1804.05113) [[Code]](https://github.com/VisionLearningGroup/Text-to-Clip_Retrieval)
2. ST-Adapter: Parameter-efficient image-to-video transfer learning `NeurIPS 2022` [[Paper]](https://arxiv.org/abs/2206.13559) [[Code]](https://github.com/linziyi96/st-adapter)
3. Zero-shot video question answering via frozen bidirectional language models `NeurIPS 2022` [[Paper]](https://arxiv.org/abs/2206.08155) [[Code]](https://github.com/antoyang/FrozenBiLM)
4. Attentive moment retrieval in videos `SIGIR 2018` [[Paper]](https://dl.acm.org/doi/10.1145/3209978.3210003)
5. To find where you talk: Temporal sentence localization in video with attention based location regression `arXiv 2018` [[Paper]](https://arxiv.org/abs/1804.07014)
6. Cross-modal adapter for text-video retrieval `arXiv 2022` [[Paper]](https://arxiv.org/abs/2211.09623) [[Code]](https://github.com/leaplabthu/cross-modal-adapter)
7. AIM: Adapting image models for efficient video action recognition `ICLR 2023` [[Paper]](https://arxiv.org/abs/2302.03024) [[Code]](https://github.com/taoyang1122/adapt-image-models)
8. Prompting visual-language models for efficient video understanding `ECCV 2022` [[Paper]](https://arxiv.org/abs/2112.04478) [[Code]](https://github.com/ju-chen/Efficient-Prompt)
9. Multi-modal circulant fusion for video-to-language and backward `IJCAI 2018` [[Paper]](https://dl.acm.org/doi/10.5555/3304415.3304561)
10. Long-term temporal convolutions for action recognition `arXiv 2016` [[Paper]](https://arxiv.org/abs/1604.04494) [[Code]](https://github.com/gulvarol/ltc)
11. READ: Recurrent adapter with partial video-language alignment for parameter-efficient transfer learning in low-resource video-language modeling `AAAI 2024` [[Paper]](https://arxiv.org/abs/2312.06950) [[Code]](https://github.com/nguyentthong/READ)
12. Video instruction tuning with synthetic data (LLaVA-Video) `arXiv 2024` [[Paper]](https://arxiv.org/abs/2410.02713) [[Code]](https://github.com/LLaVA-VL/LLaVA-NeXT)

#### Reinforcement learning and video reasoning

A new paradigm following DeepSeek-R1: rule-based rewards and GRPO are used to elicit explicit chain-of-thought and temporal reasoning in Video-LLMs.

1. Visual-RFT: Visual reinforcement fine-tuning `arXiv 2025` [[Paper]](https://arxiv.org/abs/2503.01785) [[Code]](https://github.com/Liuziyu77/Visual-RFT)
2. Vision-R1: Incentivizing reasoning capability in multimodal large language models `arXiv 2025` [[Paper]](https://arxiv.org/abs/2503.06749) [[Code]](https://github.com/Osilly/Vision-R1)
3. Video-R1: Reinforcing video reasoning in MLLMs `NeurIPS 2025` [[Paper]](https://arxiv.org/abs/2503.21776) [[Code]](https://github.com/tulerfeng/Video-R1)
4. VideoChat-R1: Enhancing spatio-temporal perception via reinforcement fine-tuning `NeurIPS 2025` [[Paper]](https://arxiv.org/abs/2504.06958) [[Code]](https://github.com/OpenGVLab/VideoChat-R1)
5. TimeZero: Temporal video grounding with reasoning-guided LVLM `arXiv 2025` [[Paper]](https://arxiv.org/abs/2503.13377) [[Code]](https://github.com/www-Ye/TimeZero)
6. DeepVideo-R1: Video reinforcement fine-tuning via difficulty-aware regressive GRPO `arXiv 2025` [[Paper]](https://arxiv.org/abs/2506.07464)
7. Reinforcing video reasoning with focused thinking `arXiv 2025` [[Paper]](https://arxiv.org/abs/2505.24718)
8. Veason-R1: Reinforcing video reasoning segmentation to think before it segments `arXiv 2025` [[Paper]](https://arxiv.org/abs/2508.11538)
9. Video-Thinker: Sparking "thinking with videos" via reinforcement learning `arXiv 2025` [[Paper]](https://arxiv.org/abs/2510.23473)
10. video-SALMONN-o1: Reasoning-enhanced audio-visual large language model `ICML 2025` [[Paper]](https://arxiv.org/abs/2502.11775)
11. Reinforcing structured chain-of-thought for video understanding (SDRL) `arXiv 2026` [[Paper]](https://arxiv.org/abs/2603.25942)
12. Answer-consistent chain-of-thought reinforcement learning for multimodal LLMs (ACRE) `arXiv 2025` [[Paper]](https://arxiv.org/abs/2510.10104)
13. STEP: Enhancing Video-LLMs' compositional reasoning by spatio-temporal graph-guided self-training `CVPR 2025` [[Paper]](https://arxiv.org/abs/2412.00161)
14. Video-TwG: Think with grounding for long video understanding `arXiv 2026` [[Paper]](https://arxiv.org/abs/2603.14733)
15. VideoP2R: Video understanding from perception to reasoning `arXiv 2025` [[Paper]](https://arxiv.org/abs/2511.11113)

### Data perspective

#### Manual collection

1. Advancing high-resolution video-language representation with large-scale video transcriptions (HD-VILA) `CVPR 2022` [[Paper]](https://arxiv.org/abs/2111.10337) [[Code]](https://github.com/microsoft/xpretrain)
2. HowTo100M: Learning a text-video embedding by watching hundred million narrated video clips `ICCV 2019` [[Paper]](https://arxiv.org/abs/1906.03327) [[Code]](https://github.com/antoine77340/MIL-NCE_HowTo100M)
3. FIBER: Fill-in-the-blanks as a challenging video understanding evaluation framework `ACL 2022` [[Paper]](https://arxiv.org/abs/2104.04182) [[Code]](https://github.com/MichiganNLP/video-fill-in-the-blank)
4. NExT-QA: Next phase of question-answering to explaining temporal actions `CVPR 2021` [[Paper]](https://arxiv.org/abs/2105.08276) [[Code]](https://github.com/doc-doc/NExT-QA)
5. The "Something Something" video database for learning and evaluating visual common sense `arXiv 2017` [[Paper]](https://arxiv.org/abs/1706.04261) [[Code]](https://github.com/open-mmlab/mmaction2/blob/main/tools/data/sthv1/README.md)
6. Rescaling egocentric vision: Collection, pipeline and challenges for EPIC-Kitchens-100 `IJCV 2020` [[Paper]](https://arxiv.org/abs/2006.13256) [[Code]](https://github.com/epic-kitchens/epic-kitchens-100-annotations)
7. From representation to reasoning: Towards both evidence and commonsense reasoning for video question answering `CVPR 2022` [[Paper]](https://arxiv.org/abs/2205.14895) [[Code]](https://github.com/bcmi/causal-vidqa)
8. Grounding action descriptions in videos `TACL 2013` [[Paper]](https://aclanthology.org/Q13-1003/)
9. Multimodal pretraining for dense video captioning `AACL-IJCNLP 2020` [[Paper]](https://arxiv.org/abs/2011.11760) [[Code]](https://github.com/google-research-datasets/Video-Timeline-Tags-ViTT)
10. QVHighlights: Detecting moments and highlights in videos via natural language queries `NeurIPS 2021` [[Paper]](https://arxiv.org/abs/2107.09609) [[Code]](https://github.com/jayleicn/moment_detr)
11. VATEX: A large-scale, high-quality multilingual dataset for video-and-language research `ICCV 2019` [[Paper]](https://arxiv.org/abs/1904.03493) [[Code]](https://github.com/eric-xw/Video-guided-Machine-Translation)
12. EgoSchema: A diagnostic benchmark for very long-form video language understanding `NeurIPS 2023` [[Paper]](https://arxiv.org/abs/2308.09126) [[Code]](https://github.com/egoschema/EgoSchema)
13. Video-MME: The first-ever comprehensive evaluation benchmark of multi-modal LLMs in video analysis `arXiv 2024` [[Paper]](https://arxiv.org/abs/2405.21075) [[Code]](https://video-mme.github.io/)
14. MMBench-Video: A long-form multi-shot benchmark for holistic video understanding `arXiv 2024` [[Paper]](https://arxiv.org/abs/2406.14515) [[Code]](https://mmbench-video.github.io/)
15. TemporalBench: Benchmarking fine-grained temporal understanding for multimodal video models `arXiv 2024` [[Paper]](https://arxiv.org/abs/2410.10818) [[Code]](https://huggingface.co/datasets/microsoft/TemporalBench)
16. CG-Bench: Clue-grounded question answering benchmark for long video understanding `arXiv 2024` [[Paper]](https://arxiv.org/abs/2412.12075) [[Code]](https://cg-bench.github.io/leaderboard/)
17. Video-MMMU: Evaluating knowledge acquisition from multi-discipline professional videos `arXiv 2025` [[Paper]](https://arxiv.org/abs/2501.13826) [[Code]](https://videommmu.github.io/)
18. VCR-Bench: A comprehensive evaluation framework for video chain-of-thought reasoning `arXiv 2025` [[Paper]](https://arxiv.org/abs/2504.07956)
19. Video-Holmes: Multi-step deductive reasoning over videos `arXiv 2025` [[Paper]](https://arxiv.org/abs/2505.14422)
20. MT-Video-Bench: A holistic video understanding benchmark for multi-turn dialogues `arXiv 2025` [[Paper]](https://arxiv.org/abs/2510.17722)
21. MVX-Bench: Multi-video understanding benchmark `arXiv 2026` [[Paper]](https://arxiv.org/abs/2603.14733)

#### Data augmentation

1. SVFormer: Semi-supervised video transformer for action recognition `CVPR 2023` [[Paper]](https://arxiv.org/abs/2211.13222) [[Code]](https://github.com/chenhsing/svformer)
2. Semi-supervised video paragraph grounding with contrastive encoder `CVPR 2022` [[Paper]](https://ieeexplore.ieee.org/document/9879558)
3. Learning temporal action proposals with fewer labels `arXiv 2019` [[Paper]](https://arxiv.org/abs/1910.01286)
4. Self-supervised learning for semi-supervised temporal action proposal `CVPR 2021` [[Paper]](https://arxiv.org/abs/2104.03214) [[Code]](https://github.com/wangxiang1230/SSTAP)
5. Semi-supervised action recognition with temporal contrastive learning `CVPR 2021` [[Paper]](https://arxiv.org/abs/2102.02751) [[Code]](https://github.com/CVIR/TCL)

#### Manual annotation

1. Collecting highly parallel data for paraphrase evaluation (MSVD) `ACL 2011` [[Paper]](https://aclanthology.org/P11-1020/) [[Code]](https://www.cs.utexas.edu/users/ml/clamp/videoDescription/)
2. MSR-VTT: A large video description dataset for bridging video and language `CVPR 2016` [[Paper]](https://ieeexplore.ieee.org/document/7780940) [[Code]](https://github.com/WingsBrokenAngel/MSR-VTT-DataCleaning)
3. TGIF-QA: Toward spatio-temporal reasoning in visual question answering `CVPR 2017` [[Paper]](https://arxiv.org/abs/1704.04497) [[Code]](https://github.com/YunseokJANG/tgif-qa)
4. Towards automatic learning of procedures from web instructional videos (YouCook2) `arXiv 2018` [[Paper]](https://arxiv.org/abs/1805.02834) [[Code]](http://youcook2.eecs.umich.edu/)
5. HMDB: A large video database for human motion recognition `ICCV 2011` [[Paper]](https://ieeexplore.ieee.org/document/6126543) [[Code]](https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/)
6. The Kinetics human action video dataset `arXiv 2017` [[Paper]](https://arxiv.org/abs/1705.06950) [[Code]](https://github.com/cvdfoundation/kinetics-dataset)
7. TVSum: Summarizing web videos using titles `CVPR 2015` [[Paper]](https://ieeexplore.ieee.org/document/7299154) [[Code]](https://people.csail.mit.edu/yalesong/tvsum/)
8. TVR: A large-scale dataset for video-subtitle moment retrieval `ECCV 2020` [[Paper]](https://arxiv.org/abs/2001.09099) [[Code]](https://github.com/jayleicn/TVRetrieval)
9. COIN: A large-scale dataset for comprehensive instructional video analysis `CVPR 2019` [[Paper]](https://arxiv.org/abs/1903.02874) [[Code]](https://coin-dataset.github.io/)
10. Cross-task weakly supervised learning from instructional videos `CVPR 2019` [[Paper]](https://arxiv.org/abs/1903.08225) [[Code]](https://github.com/DmZhukov/CrossTask)
11. Moments in Time dataset: One million videos for event understanding `CVPR 2019` [[Paper]](https://arxiv.org/abs/1801.03150) [[Code]](https://github.com/zhoubolei/moments_models/tree/v2)
12. MLVU: Benchmarking multi-task long video understanding `CVPR 2025` [[Paper]](https://arxiv.org/abs/2406.04264) [[Code]](https://github.com/JUNJIE99/MLVU)
13. LongVideoBench: A benchmark for long-context interleaved video-language understanding `NeurIPS 2024` [[Paper]](https://arxiv.org/abs/2407.15754) [[Code]](https://longvideobench.github.io/)

#### Automatic generation

1. MAMA: Meta-optimized angular margin contrastive framework for video-language representation learning `ECCV 2024` [[Paper]](https://arxiv.org/abs/2407.03788) [[Code]](https://github.com/nguyentthong/MAMA)
2. Progressive graph attention network for video question answering `ACMMM 2021` [[Paper]](https://dl.acm.org/doi/10.1145/3474085.3475193) [[Code]](https://github.com/PengLiang-cn/PGAT)
3. The StreetLearn environment and dataset `arXiv 2019` [[Paper]](https://arxiv.org/abs/1903.01292) [[Code]](https://github.com/deepmind/streetlearn)
4. VidChapters-7M: Video chapters at scale `NeurIPS 2023` [[Paper]](https://arxiv.org/abs/2309.13952) [[Code]](https://github.com/antoyang/VidChapters)
5. Learning audio-video modalities from image captions (VideoCC3M) `ECCV 2022` [[Paper]](https://arxiv.org/abs/2204.00679)
6. InternVid: A large-scale video-text dataset for multimodal understanding and generation `ICLR 2024` [[Paper]](https://arxiv.org/abs/2307.06942) [[Code]](https://github.com/opengvlab/internvideo)
7. How2: A large-scale dataset for multimodal language understanding `NeurIPS 2018` [[Paper]](https://arxiv.org/abs/1811.00347) [[Code]](https://github.com/srvk/how2-dataset)
8. Learning video representations from textual web supervision (WTS70M) `arXiv 2020` [[Paper]](https://arxiv.org/abs/2007.14937)
9. Panda-70M: Captioning 70M videos with multiple cross-modality teachers `CVPR 2024` [[Paper]](https://arxiv.org/abs/2402.19479) [[Code]](https://github.com/snap-research/Panda-70M)
10. ShareGPT4Video: Improving video understanding and generation with better captions `NeurIPS 2024` [[Paper]](https://arxiv.org/abs/2406.04325) [[Code]](https://sharegpt4video.github.io/)
11. Video-R1-CoT-165k & Video-R1-260k: CoT and RL datasets for video reasoning `NeurIPS 2025` [[Paper]](https://arxiv.org/abs/2503.21776) [[Code]](https://github.com/tulerfeng/Video-R1)
12. Video-Thinker-10K: Autonomous tool-usage chain-of-thought dataset `arXiv 2025` [[Paper]](https://arxiv.org/abs/2510.23473)
13. VL3-Syn7M: High-quality re-captioned image-text data for video LMMs `arXiv 2025` [[Paper]](https://arxiv.org/abs/2501.13106) [[Code]](https://github.com/DAMO-NLP-SG/VideoLLaMA3)

---

## 🤝 Contributing

Contributions are very welcome! If you'd like to add a paper, dataset, or correct a leaderboard entry:

1. **For new papers:** open a PR adding the entry under the most appropriate section, following the existing formatting (`Title` `Venue Year` `[Paper]` `[Code]`).
2. **For leaderboard updates:** please cite the original paper and the specific evaluation split.
3. **For errors:** an issue with a brief description is enough — we'll patch it.

We aim to keep this list focused on video–language understanding (retrieval, captioning, QA, grounding, temporal localization, and instruction tuning). Pure video-generation, action recognition without language, or text-only NLP papers are typically out of scope.

---

## 📬 Contact

For questions about the survey itself, feel free to reach out to the authors via the corresponding emails listed in the [paper](https://arxiv.org/abs/2406.05615).

---

<p align="center"><sub>Last updated: May 2026 · Maintained by the authors of the ACL 2024 Findings survey · 2025–2026 papers added</sub></p>
