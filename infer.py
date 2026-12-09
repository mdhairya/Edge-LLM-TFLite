import argparse
import configparser
import time


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the TensorFlow Lite token classifier.")
    parser.add_argument(
        "--tokens",
        nargs="+",
        type=int,
        metavar="ID",
        help="Provide a sequence of token IDs. Defaults to a random sample.",
    )
    args = parser.parse_args(argv)

    config = configparser.ConfigParser()
    if not config.read("config.ini"):
        parser.error("config.ini was not found. Run this command from the repository root.")

    tflite_model_path = config['EXPORT']['tflite_model_path']
    maxlen = int(config['MODEL']['max_sequence_length'])
    vocab_size = int(config['MODEL']['vocab_size'])

    if args.tokens is not None:
        if len(args.tokens) != maxlen:
            parser.error(f"--tokens requires exactly {maxlen} token IDs (received {len(args.tokens)}).")
        if any(token < 0 or token >= vocab_size for token in args.tokens):
            parser.error(f"--tokens IDs must be between 0 and {vocab_size - 1}.")

    import numpy as np
    import tensorflow as tf

    print(f"Loading TFLite model from {tflite_model_path}...")
    
    # Load the TFLite model and allocate tensors.
    interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
    interpreter.allocate_tensors()

    # Get input and output tensors.
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print("\n--- TFLite Model Details ---")
    print(f"Input details: {input_details[0]['shape']}, type: {input_details[0]['dtype']}")
    print(f"Output details: {output_details[0]['shape']}, type: {output_details[0]['dtype']}")

    if args.tokens is None:
        input_data = np.random.randint(0, vocab_size, size=(1, maxlen), dtype=np.int32)
    else:
        input_data = np.asarray([args.tokens], dtype=np.int32)

    # Set the tensor
    interpreter.set_tensor(input_details[0]['index'], input_data)

    print("\nInvoking Inference on edge simulator...")
    start_time = time.perf_counter()
    
    # Run inference
    interpreter.invoke()
    
    end_time = time.perf_counter()

    # Extract the output
    output_data = interpreter.get_tensor(output_details[0]['index'])
    predicted_class = np.argmax(output_data, axis=-1)[0]
    score = np.max(output_data, axis=-1)[0]

    print(f"Inference Time: {(end_time - start_time) * 1000:.2f} ms")
    print(f"Predicted class ID: {predicted_class} (model score: {score:.4f})")

if __name__ == "__main__":
    main()
