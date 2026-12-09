# Edge-LLM-TFLite

A TensorFlow Lite experiment that trains a small Transformer classifier on synthetic token sequences, exports a TensorFlow SavedModel, and attempts integer post-training quantization.

## Run the workflow

From the repository root, use a Python environment supported by TensorFlow.

~~~sh
python -m pip install -r requirements.txt
python train.py
python convert.py
python infer.py
~~~

1. [Training](train.py) generates random token sequences and class labels, trains the classifier, and writes a SavedModel with a fixed-length input signature.
2. [Conversion](convert.py) uses synthetic samples to calibrate the model and requests INT8 built-in operators. If conversion succeeds, it writes a `.tflite` file and reports its size.
3. [Inference](infer.py) runs the TFLite interpreter and prints the predicted class, its model score, and the time spent in one interpreter invocation.

[config.ini](config.ini) defines the sequence length, vocabulary size, model and training settings, and output paths. Rerun training and conversion after changing the model dimensions.

## Repeat inference with the same input

`python infer.py` generates a random input. To reuse the same input, pass exactly `max_sequence_length` token IDs in the range from `0` to `vocab_size - 1`. For the default configuration, this example supplies 32 IDs.

~~~sh
python infer.py --tokens 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
~~~

## Test the inference CLI

~~~sh
python -B -m unittest discover -s tests -v
~~~

These tests cover help, token validation, and input handoff to a mocked interpreter. Running them requires only the Python standard library.

## Limitations

- Synthetic labels make this a conversion experiment. The model score has no interpretation as language quality or confidence on real data.
- The model consumes numeric token IDs and predicts a single class.
- Conversion depends on operator support in the installed TensorFlow version. Device compatibility and latency require measurements on the target hardware.
