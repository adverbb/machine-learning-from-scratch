# Digit network

Draw a digit and watch a small neural network read it.

**[Try it live](https://adverbb.github.io/machine-learning-from-scratch/digits/)**

![Drawing a digit and watching the network read it](images/demo.png)

## What you can do

- Draw a digit and see which neurons fire
- Test it on your own handwriting, 0 to 9
- Tap a neuron to see which digits it votes for
- Replay the training, from random guesses to 97.3%

## Details

- **Network:** 784 pixels → 32 hidden neurons (ReLU) → 10 outputs (softmax)
- **Training:** plain numpy in `train.py`, with backprop written by hand
- **Test accuracy:** 97.3% on the 10,000 MNIST test digits
- **Website:** plain HTML and JavaScript, nothing to install

![What each of the 32 neurons looks for](images/neurons.png)

## Run it
Open `index.html` in a browser.

To retrain: `pip install numpy`, then `python train.py`. It writes a new `weights.js`.

## Where it fails
It gets 271 of the 10,000 test digits wrong. The most common mistake is reading a 9 as a 4 (18 times). It also struggles with digits that are tilted a lot, drawn in pieces, or written in a style unlike MNIST's. It always picks a digit, even if you draw a face.

Built with help from Claude. Data: MNIST (LeCun, Cortes, Burges).
