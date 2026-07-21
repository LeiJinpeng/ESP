import subprocess
import torch


device = torch.device('cpu')

if torch.cuda.is_available():
    try:
        import pynvml
        pynvml.nvmlInit()
        free_memory = [pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(i)).free for i in range(pynvml.nvmlDeviceGetCount())]
        pynvml.nvmlShutdown()
        device = torch.device('cuda', max(range(len(free_memory)), key=lambda i: free_memory[i]))
    except Exception:
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, check=True).stdout
            free = tuple(map(int, out.split()))
            device = torch.device('cuda', max(range(len(free)), key=lambda i: free[i]))
        except Exception:
            device = torch.device('cuda')
