import torch

w = torch.tensor(5.0, requires_grad=True)

lr = 0.01
b1, b2 = 0.9, 0.999
eps = 1e-8

m, v, t = 0, 0, 0

for i in range(100):
    loss = w ** 2
    loss.backward()
    t += 1

    m = b1 * m + (1 - b1) * w.grad
    v = b2 * v + (1 - b2) * w.grad ** 2

    m_hat = m / (1 - b1 ** t)
    v_hat = v / (1 - b2 ** t)

    with torch.no_grad():
        w -= lr * m_hat / (torch.sqrt(v_hat) + eps)

    w.grad.zero_()

print(w.item())