import time

def cpu_intensive_task():
    while True:
        [x**2 for x in range(10000)]  # Example of a CPU-intensive operation
        time.sleep(100)  # Short sleep to prevent 100% utilization

cpu_intensive_task()