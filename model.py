"""
makemore in PyTorch: From Bigram Counts to an MLP Language Model

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_names
import os
import tempfile
import urllib.request

def load_names():
    url = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
    path = os.path.join(tempfile.gettempdir(), "makemore_names.txt")

    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)

    with open(path, "r", encoding="utf-8") as f:
        return f.read().lower().splitlines()

# Step 2 - build_vocab
def build_vocab(words):
    chars = sorted(set(''.join(words)))
    stoi = {c: i + 1 for i, c in enumerate(chars)}
    stoi['.'] = 0
    itos = {i: c for c, i in stoi.items()}
    return stoi, itos

# Step 3 - bigram_counts
import torch

def bigram_counts(words, stoi):
    V = len(stoi)
    N = torch.zeros((V, V), dtype=torch.int32)

    for w in words:
        chs = ['.'] + list(w) + ['.']
        for ch1, ch2 in zip(chs, chs[1:]):
            i = stoi[ch1]
            j = stoi[ch2]
            N[i, j] += 1

    return N

# Step 4 - bigram_probs
def bigram_probs(N, smoothing=1):
    P = (N + smoothing).float()
    P = P / P.sum(dim=1, keepdim=True)
    return P

# Step 5 - sample_bigram
import torch

def sample_bigram(P, itos, n, seed):
    g = torch.Generator().manual_seed(seed)
    names = []

    for _ in range(n):
        current = 0
        chars = []

        while True:
            p = P[current]

            current = torch.multinomial(
                p,
                num_samples=1,
                replacement=True,
                generator=g
            ).item()

            if current == 0:
                break

            chars.append(itos[current])

        names.append(''.join(chars))

    return names

# Step 6 - bigram_nll
import torch

def bigram_nll(P, words, stoi):
    nll = 0.0
    count = 0

    for w in words:
        chs = ['.'] + list(w) + ['.']

        for ch1, ch2 in zip(chs, chs[1:]):
            i = stoi[ch1]
            j = stoi[ch2]

            prob = P[i, j]
            nll += -torch.log(prob).item()
            count += 1

    return nll / count

# Step 7 - bigram_dataset
import torch

def bigram_dataset(words, stoi):
    xs, ys = [], []

    for word in words:
        chs = ['.'] + list(word) + ['.']
        for ch1, ch2 in zip(chs, chs[1:]):
           
            # 3. 用 stoi 查编号，分别加入输入和目标列表
            xs.append(stoi[ch1])
            ys.append(stoi[ch2])

    # 4. 所有名字处理完后，转成两个一维 torch.long 张量
    xs = torch.tensor(xs,dtype = torch.long)
    ys = torch.tensor(ys,dtype = torch.long)
    return xs, ys

# Step 8 - train_neural_bigram
import torch
import torch.nn.functional as F

def train_neural_bigram(xs, ys, vocab_size, steps, lr, reg, seed):

    # 1. 初始化权重矩阵
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(
        (vocab_size, vocab_size),
        generator=g,
        requires_grad=True
    )

    # 2. 保存每轮的 loss
    losses = []

    for i in range(steps):

        # 3. One-hot 编码
        xenc = F.one_hot(xs,num_classes=vocab_size).float()

        # 4. 计算 logits
        logits = xenc @ W

    
        probs = F.softmax(logits, dim = 1)

        # 6. 取出正确答案的概率
        target_probs = probs[torch.arange(len(xs)),ys]

        # 7. 计算平均负对数似然
        nll = - target_probs.log().mean()

        # 8. 加入正则化
        loss = nll + reg * (W ** 2).mean()

        # 9. 记录本轮 loss
        losses.append(loss.item())

        # 10. 清空梯度
        W.grad = None

        # 11. 反向传播
        loss.backward()

        # 12. 更新权重
        with torch.no_grad():
            W -= lr * W.grad

    return W, losses

# Step 9 - build_context_dataset (not yet solved)
# TODO: implement

# Step 10 - split_words (not yet solved)
# TODO: implement

# Step 11 - MLP (not yet solved)
# TODO: implement

# Step 12 - evaluate_loss (not yet solved)
# TODO: implement

# Step 13 - train_mlp (not yet solved)
# TODO: implement

# Step 14 - sample_mlp (not yet solved)
# TODO: implement

