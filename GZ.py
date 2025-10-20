import torch

# Q
random_tensor = torch.rand(7, 7)

# Q
random_tensor2 = torch.rand(1, 7)
result3 = torch.matmul(random_tensor, random_tensor2.T)

# Q
torch.manual_seed(0)
tensor1 = torch.rand(7, 7)
tensor2 = torch.rand(1, 7)
result4 = torch.matmul(tensor1, tensor2.T)

# Q
if torch.cuda.is_available():
    torch.cuda.manual_seed(1234)

# Q
torch.manual_seed(1234)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
tensor_a = torch.rand(2, 3, device=device)
tensor_b = torch.rand(2, 3, device=device)

# Q
result7 = torch.matmul(tensor_a, tensor_b.T)

# Q
max_val = result7.max().item()
min_val = result7.min().item()

# Q
max_idx = result7.argmax().item()
min_idx = result7.argmin().item()

# Q
torch.manual_seed(7)
tensor10 = torch.rand(1, 1, 1, 10)
tensor10_squeezed = tensor10.squeeze()
