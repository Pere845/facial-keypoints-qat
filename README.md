# Facial keypoint detection with CNNs, compressed to INT8

A PyTorch CNN that locates 68 facial keypoints in a 96×96 image, trained with Quantization-Aware Training (QAT) so it can run on limited hardware.

**The INT8 model is 4× smaller and about 2.7× faster on CPU than the FP32 version. The QAT model's mean error is 1.07 px, against 0.89 px for the FP32 baseline.**

![Best and worst predictions of the QAT model](results/best_worst.png)

*Green: ground truth. Red: prediction. Top row: five best frames. Bottom row: five worst.*

## Results

| | FP32 baseline | QAT / INT8 |
|---|---|---|
| Mean keypoint error (validation, 10,000 frames) | 0.89 px | 1.07 px ¹ |
| Weights on disk | 40.5 MB | 10.2 MB |
| CPU time per image, 1 thread ² | 5.4 ms | 2.0 ms |

¹ Measured on the QAT model with simulated quantization, before conversion to INT8. The converted model's error has not been measured yet.
² Median of 200 runs on an Intel Xeon at 2.30 GHz with random input, PyTorch 2.16 and the `fbgemm` backend.

## How it works

- **Data:** [YouTube Faces with Facial Keypoints](https://www.kaggle.com/datasets/selfishgene/youtube-faces-with-facial-keypoints). 50,000 frames sampled from 260,399, resized to 96×96 and split 80/20.
- **Model:** four convolutional blocks and three fully connected layers, 10.1 M parameters, 136 outputs (x and y for each keypoint).
- **Quantization:** Conv+ReLU and Linear+ReLU layers are fused, the network trains for 20 epochs with simulated INT8 arithmetic, and it is then converted with `torch.ao.quantization`.

## Limitations

- The split is by frame, not by video. Frames from the same video can appear in both training and validation, so the error on new people is probably higher.
- The FP32 baseline was trained with a learning rate of 1e-3 and the QAT model with 1e-4, so the difference in error is not due to quantization alone.

## Run it

1. Download the dataset from Kaggle into `Data/faces_with_keypoints/`.
2. Install the dependencies with `pip install -r requirements.txt`.
3. Run `notebooks/1_preprocess.ipynb`. It needs about 6 GB of free disk space and memory.
4. Run `2_train_qat.ipynb`, then `3_evaluate_qat.ipynb`.

To reproduce the size and speed figures without the dataset, run `python benchmark_int8.py` from the repository root. It uses the INT8 weights in `models/`.

## Credits

Final project for the Deep Learning course at Universitat Pompeu Fabra, 2026, by Albert Cirera Lacasa, Pere Caballé Jiménez and Guillem González Casanova. I was responsible for the QAT experiment. The team also compared the baseline with NaimishNet and with data augmentation: see the [original repository](https://github.com/GuillemGonzalezCasanova/deep-final-alpha) and the [report](project_report.pdf).
