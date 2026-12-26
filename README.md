# Machine learning from scratch

Seven short lessons on how machine learning works, starting from a straight line. Guess first, then test your guess on a live figure.

![The first lesson: fit a line by turning two knobs](images/home.png)

**[Open the lessons](https://adverbb.github.io/machine-learning-from-scratch/)** · **[Try the digit reader](https://adverbb.github.io/machine-learning-from-scratch/digits/)**

## Lessons

1. **Knobs:** a model is a function with settings you can turn
2. **Loss:** turn "wrong" into one number
3. **Downhill:** gradient descent, one step at a time
4. **Blame:** the chain rule and backpropagation
5. **Neurons:** how lines combine into shapes
6. **Memorizing:** why a perfect score can be a bad sign
7. **Code:** all of it in 16 lines of plain Python

### Gradient descent
Change the step size and watch it settle or fly off the chart.

![A ball bouncing down a loss curve](images/gradient-descent.png)

### Neurons
Train a small network in the browser. Each dashed line is one neuron.

![Three neurons fencing off the middle dots](images/neurons.png)

### Overfitting
A curve that hits every practice dot and misses the new ones.

![An overfitted curve](images/overfitting.png)

## Digit reader

Draw a number and watch a small neural network read it. It was trained in plain numpy and gets 97.3% of the MNIST test digits right. The code is in [`digits`](digits).

[![Drawing a digit and watching the network read it](digits/images/demo.png)](https://adverbb.github.io/machine-learning-from-scratch/digits/)

## Run it

Download the repo and open `index.html`. There's nothing to install.

## How it works

It's one HTML file in plain JavaScript, with no libraries. The training is real: the network in lesson five uses backpropagation and the Adam optimizer, both written out in the page's script. The student scores are made up.

Built with Claude.
