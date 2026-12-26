"""Train a tiny neural net on MNIST using only numpy, then export it for the website.

Run:  python train.py      (needs numpy; downloads MNIST the first time)
Makes: weights.js

Network: 784 pixels -> 32 hidden neurons (ReLU) -> 10 outputs (softmax)
"""
import base64, gzip, json, os, urllib.request
import numpy as np

URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"
HIDDEN, BATCH, STEPS, LR = 32, 64, 12000, 0.002
SNAPSHOTS = [0, 10, 25, 50, 100, 250, 600, 1500, 4000, 12000]  # stops on the slider


def load(name, header):
    os.makedirs("mnist", exist_ok=True)
    path = f"mnist/{name}.gz"
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL + name + ".gz", path)
    return np.frombuffer(gzip.open(path).read(), np.uint8, offset=header)


def forward(x, W1, b1, W2, b2):
    z = x @ W1 + b1                 # weighted sum going into each hidden neuron
    h = np.maximum(0, z)            # ReLU: negative becomes 0
    s = h @ W2 + b2                 # one score per digit
    e = np.exp(s - s.max(1, keepdims=True))
    return h, e / e.sum(1, keepdims=True)   # softmax: scores -> probabilities


def pack(a):
    """Squash an array to 8-bit whole numbers so the download stays small."""
    scale = float(np.abs(a).max()) / 127 or 1.0
    q = np.round(a / scale).astype(np.int8)
    return {"k": scale, "d": base64.b64encode(q.tobytes()).decode()}, q * scale


def main():
    X = load("train-images-idx3-ubyte", 16).reshape(-1, 28, 28).astype(np.float32) / 255
    Y = load("train-labels-idx1-ubyte", 8)
    Xt = load("t10k-images-idx3-ubyte", 16).reshape(-1, 784).astype(np.float32) / 255
    Yt = load("t10k-labels-idx1-ubyte", 8)

    rng = np.random.default_rng(0)
    P = [rng.normal(0, np.sqrt(2 / 784), (784, HIDDEN)), np.zeros(HIDDEN),
         rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, 10)), np.zeros(10)]
    P = [p.astype(np.float32) for p in P]
    m = [np.zeros_like(p) for p in P]   # Adam's memory: average gradient
    v = [np.zeros_like(p) for p in P]   # Adam's memory: average squared gradient
    out = []

    for step in range(STEPS + 1):
        if step in SNAPSHOTS:
            packed, small = zip(*[pack(p) for p in P])
            acc = float((forward(Xt, *small)[1].argmax(1) == Yt).mean())
            out.append({"step": step, "acc": acc, "p": packed})
            print(f"step {step:6d}   test accuracy {acc:.2%}")

        i = rng.integers(0, len(X), BATCH)
        dx, dy = rng.integers(-1, 2, 2)      # nudge images so position matters less
        x = np.roll(X[i], (dy, dx), (1, 2)).reshape(BATCH, 784)
        W1, b1, W2, b2 = P
        h, prob = forward(x, *P)

        # --- backprop: the chain rule, from the output back to the input ---
        d2 = prob.copy()
        d2[np.arange(BATCH), Y[i]] -= 1      # how wrong each output score is
        d2 /= BATCH
        d1 = (d2 @ W2.T) * (h > 0)           # blame passed back to hidden neurons
        grads = [x.T @ d1 + 1e-4 * W1, d1.sum(0), h.T @ d2 + 1e-4 * W2, d2.sum(0)]

        # --- Adam: step each weight against its gradient, slowing down over time ---
        lr = LR * (1 - step / (STEPS + 1))
        for j, g in enumerate(grads):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            mh, vh = m[j] / (1 - 0.9 ** (step + 1)), v[j] / (1 - 0.999 ** (step + 1))
            P[j] = P[j] - (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)

    # a few real test digits for the sample buttons: first of each class
    samples = [base64.b64encode((Xt[np.argmax(Yt == d)] * 255).astype(np.uint8).tobytes()).decode()
               for d in range(10)]
    with open("weights.js", "w") as f:
        f.write("const NET = " + json.dumps({"hidden": HIDDEN, "snaps": out, "samples": samples}) + ";\n")


if __name__ == "__main__":
    main()
