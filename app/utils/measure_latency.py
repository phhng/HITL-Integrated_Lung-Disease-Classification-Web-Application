"""CPU latency and memory for a saved Keras model.
Usage:  pip install tensorflow psutil
        python measure_latency.py path/to/model_42.keras
Run it once per model (MS-Lite, baseline), with other programs closed.
"""
import os, sys, time, platform
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, psutil
import tensorflow as tf

proc = psutil.Process()
MB = 1024 ** 2
def peak_mb():
    if os.name == "nt":
        return proc.memory_info().peak_wset / MB
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / MB if sys.platform == "darwin" else peak / 1024

after_import = proc.memory_info().rss / MB
model = tf.keras.models.load_model(sys.argv[1], compile=False)
shapes = model.input_shape if isinstance(model.input_shape, list) else [model.input_shape]
x = [np.random.rand(1, *s[1:]).astype("float32") * 255 for s in shapes]
x = x[0] if len(x) == 1 else x

for _ in range(10):
    model(x, training=False)
times = []
for _ in range(200):
    t = time.perf_counter()
    model(x, training=False).numpy()
    times.append((time.perf_counter() - t) * 1000)

print("CPU:", platform.processor() or platform.machine(),
      "| cores:", psutil.cpu_count(logical=False),
      "| RAM: %.0f GB" % (psutil.virtual_memory().total / 1024**3))
print("TensorFlow", tf.__version__)
print("Latency per image (ms): median %.1f, mean %.1f, std %.1f" %
      (np.median(times), np.mean(times), np.std(times, ddof=1)))
print("Peak process memory (MB): %.0f" % peak_mb())
print("Of which TensorFlow import alone (MB): %.0f" % after_import)