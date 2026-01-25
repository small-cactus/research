import arc2_precision_analysis as apa

try:
    gen = apa._arc2_benchmark_generator(vocab_size=100, count=1)
    print("Generator found.")
    for i in range(10):
        try:
            tokens, type_name = next(gen)
            print(f"Task {i}: {type_name}")
        except StopIteration:
            break
except AttributeError:
    print("Could not find _arc2_benchmark_generator in module.")
