# Deep Learning

Homework for the **Deep Learning** course at Instituto Superior Técnico, 2024/2025.

Two assignments in **Python** (NumPy and **PyTorch**), each combining pen-and-paper derivations with implementation and experiments: from linear classifiers and neural networks written from scratch, to **convolutional networks** for image classification and a **sequence-to-sequence model with attention**.

## Course Objectives

- Understand the modern deep learning techniques that have reshaped fields from image analysis to natural language processing
- Develop, implement and test deep learning methods
- Be able to read the current research literature, to keep up with a fast-moving field

## Homework 1: Linear Models and Neural Networks

Classifying landscape images into 6 classes (buildings, forest, glacier, mountain, sea and street).

### Models from scratch (NumPy)

Every model and its training loop is implemented by hand, including the **forward pass, loss and backpropagation** of the multi-layer perceptron:

| Model | Test accuracy |
|---|---|
| Perceptron | 37.4% |
| Logistic regression | 46.0% |
| Logistic regression with L2 regularisation | 50.5% |
| Multi-layer perceptron (one hidden layer, ReLU) | 53.1% |

Tracking the size of the weights shows what L2 regularisation does: without it, the weight norm keeps growing past 20; with it, the norm levels off at around 4.5, and the model generalises better.

<p align="center">
  <img src="docs/hw1-weight-norm-no-l2.png" alt="Weight norm without regularisation" width="380">
  <img src="docs/hw1-weight-norm-l2.png" alt="Weight norm with L2 regularisation" width="380">
</p>
<p align="center"><em>Weight norm during training. Left: no regularisation. Right: with L2 regularisation.</em></p>

### Hyperparameter study (PyTorch)

The same task with logistic regression and a feedforward network in PyTorch, studying one hyperparameter at a time:

| Setting | Best value | Test accuracy | What we saw |
|---|---|---|---|
| Learning rate (logistic regression) | 0.001 | 52.5% | 0.00001 was too slow to converge; 0.1 overshot constantly |
| Batch size | 64 | 60.8% | Batches of 512 trained faster but stalled at 51.9% |
| Dropout | 0.25 | 60.8% | 0.01 regularised too little; 0.5 slowed learning |
| Momentum | 0.9 | 60.1% | Plain SGD reached only 48.9% |

<p align="center">
  <img src="docs/hw1-batch-64.png" alt="Validation accuracy with batch size 64" width="400">
  <img src="docs/hw1-batch-512.png" alt="Validation accuracy with batch size 512" width="400">
</p>
<p align="center"><em>Validation accuracy over 200 epochs. Left: batch size 64. Right: batch size 512.</em></p>

## Homework 2: CNNs and Sequence-to-Sequence Models

### Convolutional neural network (image classification)

A CNN for the same landscape images, trained with SGD (learning rate 0.01, chosen from 0.1, 0.01 and 0.001):

| Network | Parameters | Test accuracy |
|---|---|---|
| CNN with a flatten layer before the classifier | 5,340,742 | 68.0% |
| CNN with **batch normalisation** and **global average pooling** | 756,742 | 71.5% |

Batch normalisation made training faster and more stable, and replacing the flatten layer with global average pooling cut the number of parameters by about 7 times while improving accuracy.

<p align="center">
  <img src="docs/hw2-cnn.png" alt="CNN validation accuracy" width="400">
  <img src="docs/hw2-cnn-batchnorm.png" alt="CNN with batch normalisation validation accuracy" width="400">
</p>
<p align="center"><em>Validation accuracy over 40 epochs. Left: plain CNN. Right: with batch normalisation and global average pooling.</em></p>

### Encoder–decoder with attention (phoneme-to-grapheme)

A character-level model that turns a word's pronunciation (phonemes) into its spelling (graphemes), with a **bidirectional LSTM encoder** and an **autoregressive LSTM decoder**:

| Model | Character error rate | Word error rate |
|---|---|---|
| Encoder–decoder | 30.6% | 81.1% |
| With **Bahdanau attention** | 21.2% | 72.9% |
| With attention and **nucleus sampling** (p = 0.8) | 23.6% | 76.3% |

Attention lets the decoder look at the relevant part of the input at each step, which cut the character error rate by about a third. Nucleus sampling produces several plausible spellings for each word, for example "Bronx" as "Brongs", "Bronks" or "bronks".

<p align="center">
  <img src="docs/hw2-cer-vanilla.png" alt="Character error rate without attention" width="400">
  <img src="docs/hw2-cer-attention.png" alt="Character error rate with attention" width="400">
</p>
<p align="center"><em>Validation character error rate over 20 epochs. Left: without attention. Right: with Bahdanau attention.</em></p>

## Running

The datasets and some helper files were provided by the course and aren't included: the landscape images (`intel_landscapes.v2.npz`), and for the sequence model, the `data/` folder and `data.py`. Requires NumPy, PyTorch and Matplotlib.

```bash
cd Homework1
python hw1-q1.py mlp -data_path path/to/intel_landscapes.v2.npz
python hw1-q2.py mlp -batch_size 64 -dropout 0.25 -data_path path/to/intel_landscapes.v2.npz
```

Each run saves its training plots. The full results and discussion are in each homework's report.

## Repository Structure

```
Homework1/
├── hw1-q1.py               # Perceptron, logistic regression and MLP in NumPy
├── hw1-q2.py               # Logistic regression and feedforward network in PyTorch
├── utils.py                # Dataset loading (provided by the course)
└── DL_HW1_g73_report.pdf   # Report: derivations, results and analysis
Homework2/
├── hw2-q2/hw2-q2.py        # CNN, with and without batch normalisation
├── hw2-q3/hw2-q3.py        # Training and evaluation of the sequence-to-sequence model
├── hw2-q3/models.py        # Encoder, decoder and Bahdanau attention
└── DL_HW2_g73_report.pdf   # Report: derivations, results and analysis
```

## Authors

Group 73
- João Fidalgo
- Tomás Cruz
