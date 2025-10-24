import torch
# Optional import for torch.nn — use a safe fallback so static analyzers or missing installs don't break execution.
try:
    import torch.nn as nn  # Not strictly needed for this basic example, but good practice for larger models
except Exception:
    nn = None

# --- 1. Setup Data ---
# Assuming some dummy data for a simple linear model: y = 2*x + 1
X = torch.tensor([[1.0], [2.0], [3.0], [4.0]])  # Feature/Input data
y_true = torch.tensor([[3.0], [5.0], [7.0], [9.0]])  # Target/True output

# --- 2. Hyperparameters ---
learning_rate = 0.01
epochs = 100

# --- 3. Re-initialize parameters ---
# It's cleaner to initialize W and b as follows:
W = torch.randn(1, 1, requires_grad=True)
b = torch.randn(1, 1, requires_grad=True)

# --- 4. Training Loop ---
for epoch in range(epochs):
    # Forward pass and loss
    y_hat = X @ W + b  # Matrix multiplication for prediction
    # The loss function is Mean Squared Error (MSE)
    loss = torch.mean((y_hat - y_true) ** 2)

    # Backward pass
    loss.backward()  # Computes the gradients

    # Update parameters without tracking gradients
    with torch.no_grad():
        W -= learning_rate * W.grad
        b -= learning_rate * b.grad  # Updated parameter assignment

    # Zero gradients to avoid accumulation
    W.grad.zero_()
    b.grad.zero_()

    # Optional: Print loss every few epochs to monitor training
    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

print('\nFinished Training!')
print(f'Final W: {W.item():.4f}, Final b: {b.item():.4f}')